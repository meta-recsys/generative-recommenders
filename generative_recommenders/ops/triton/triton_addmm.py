# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pyre-unsafe

#!/usr/bin/env python3

import functools
import inspect
import logging
import math
from typing import List, Optional, Set, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
from generative_recommenders.ops.utils import is_sm100_plus, maybe_register_custom_op

try:
    # @manual=//triton:triton
    from triton.language.extra.subtile_ops import _split_n_2D
except ImportError:
    _split_n_2D = None

try:
    # @manual=//triton:triton
    import triton.language.extra.tlx as tlx  # type: ignore

    HAS_TLX = True
except ImportError:
    tlx = None
    HAS_TLX = False

try:
    # @manual=//triton:triton
    from triton.tlx.ops import (
        addmm as tlx_ops_addmm,
        InvalidInput as TLXInvalidInput,
        UnsupportedOp as TLXUnsupportedOp,
    )
except ImportError:
    tlx_ops_addmm = None
    TLXInvalidInput = ValueError
    TLXUnsupportedOp = RuntimeError

from generative_recommenders.common import triton_autotune

try:
    # @manual=//triton:triton
    from triton.tools.tensor_descriptor import TensorDescriptor

    TMA_AVAILABLE = True
except ImportError:
    TMA_AVAILABLE = False
    pass


logger: logging.Logger = logging.getLogger(__name__)

ENABLE_FULL_TURNING_SPACE = False


def _tl_dot_supports_two_ctas() -> bool:
    try:
        return "two_ctas" in inspect.signature(tl.dot).parameters
    except (TypeError, ValueError):
        return False


def _use_meta_ws() -> bool:
    """Check if Meta's warp specialization is available, enabled, and on SM100+."""
    return (
        is_sm100_plus()
        and hasattr(triton, "knobs")
        and hasattr(triton.knobs, "nvidia")
        and getattr(triton.knobs.nvidia, "use_meta_ws", False)
    )


def _check_tma_alignment(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, min_alignment: int = 16
) -> bool:
    """Check if tensors meet TMA alignment requirements.

    TMA (Tensor Memory Accelerator) on H100 requires:
    1. Base addresses to be 64-byte aligned
    2. Dimensions to be multiples of 64 for optimal performance
    3. Contiguous inner dimensions (stride=1)

    Args:
        x: Input tensor [M, K]
        w: Weight tensor [K, N]
        y: Bias tensor [N] or [M, N]
        min_alignment: Minimum alignment requirement (default: 64)

    Returns:
        True if all tensors meet TMA alignment requirements
    """
    _, K = x.shape
    KB, N = w.shape
    assert K == KB, f"incompatible dimensions {K}, {KB}"

    is_y_1d = y.dim() == 1
    NY = y.shape[0] if is_y_1d else y.shape[1]
    assert N == NY, f"incompatible dimensions {N}, {NY}"

    return (K % min_alignment == 0) and (N % min_alignment == 0)


def _prune_persistent_autows_configs(configs, named_args, **kwargs):  # noqa
    if not _use_meta_ws():
        return configs
    BROADCAST_Y = kwargs.get("BROADCAST_Y", False)
    pruned = []
    for c in configs:
        BLOCK_M = c.kwargs.get("BLOCK_M", 0)
        BLOCK_N = c.kwargs.get("BLOCK_N", 0)
        EPILOGUE_SUBTILE = c.kwargs.get("EPILOGUE_SUBTILE", 1)
        DP = c.kwargs.get("DATA_PARTITION_FACTOR", 1)
        TWO_CTAS = c.kwargs.get("TWO_CTAS", False)
        # Current 2-CTA lowering only supports 128-row MMA tiles. DP=2 splits
        # a 256-row output tile into two independent 128-row MMA partitions.
        if TWO_CTAS and BLOCK_M // DP != 128:
            continue
        # 2-CTA splits W/B across the N dimension. With the current 128-byte
        # swizzle layout, each CTA needs at least 64 fp16 elements along the
        # contiguous dimension, so the unsplit BLOCK_N must be at least 128.
        if TWO_CTAS and BLOCK_N < 128:
            continue
        # DATA_PARTITION_FACTOR=2 is only supported with BLOCK_M=256
        if DP == 2 and BLOCK_M != 256:
            continue
        if (BLOCK_N // EPILOGUE_SUBTILE) < 32:
            continue
        if BROADCAST_Y and (BLOCK_N // EPILOGUE_SUBTILE) < 64:
            continue
        pruned.append(c)
    return pruned


def _prune_configs_for_tlx_persistent_addmm(configs, named_args, **kwargs):  # noqa
    M = named_args.get("M", 0)
    N = named_args.get("N", 0)
    BROADCAST_Y = kwargs.get("BROADCAST_Y", False)

    pruned = []
    for c in configs:
        BLOCK_M = c.kwargs.get("BLOCK_M", 0)
        BLOCK_N = c.kwargs.get("BLOCK_N", 0)
        EPILOGUE_SUBTILE = c.kwargs.get("EPILOGUE_SUBTILE", 1)
        NUM_MMA_GROUPS = c.kwargs.get("NUM_MMA_GROUPS", 1)
        BLOCK_M_SPLIT = BLOCK_M // NUM_MMA_GROUPS
        NUM_SMEM_BUFFERS = c.kwargs.get("NUM_SMEM_BUFFERS", 1)

        # Hardware constraint: Always make MMA tile 128.
        if BLOCK_M_SPLIT != 128:
            continue

        # BLOCK_N >= 64 required for PAIR_CTA
        if BLOCK_N < 64:
            continue

        # Subslice loads cannot be smaller than 32
        if (BLOCK_N // EPILOGUE_SUBTILE) < 32:
            continue

        # TMA loads must be at least 128 bytes. With BROADCAST_Y
        # this may not be met.
        if BROADCAST_Y and (BLOCK_N // EPILOGUE_SUBTILE) < 64:
            continue

        # Prune the support SMEM_BUFFER configurations.
        if BROADCAST_Y:
            if NUM_MMA_GROUPS == 1 and NUM_SMEM_BUFFERS != 5:
                continue
            elif NUM_MMA_GROUPS == 2 and NUM_SMEM_BUFFERS != 4:
                continue
        else:
            if NUM_MMA_GROUPS == 1 and NUM_SMEM_BUFFERS != 4:
                continue
            elif NUM_MMA_GROUPS == 2 and NUM_SMEM_BUFFERS != 3:
                continue

        # PAIR_CTA requires even number of M tiles and even total tiles
        num_tiles_m = math.ceil(M / BLOCK_M) if BLOCK_M > 0 else 0
        num_tiles_n = math.ceil(N / BLOCK_N) if BLOCK_N > 0 else 0
        total_tiles = num_tiles_m * num_tiles_n

        # PAIR_CTA incompatible with MMA M=64
        pair_cta_compatible = (
            (num_tiles_m % 2 == 0)
            and (total_tiles % 2 == 0)
            and BLOCK_M == 128
            and NUM_MMA_GROUPS == 1
        )

        c.kwargs["PAIR_CTA"] = pair_cta_compatible
        # Set ctas_per_cga for CUDA-native cluster launch semantics (TLX way)
        c.ctas_per_cga = (2, 1, 1) if pair_cta_compatible else None

        pruned.append(c)
    return pruned


def get_mm_configs(pre_hook=None) -> List[triton.Config]:
    if torch.version.hip:
        if ENABLE_FULL_TURNING_SPACE:
            block_m_range = [32, 64, 128, 256]
            block_n_range = [32, 64, 128, 256]
            block_k_range = [32, 64]
            group_m_range = [4, 8]
            matrix_instr_nonkdim_range = [16]
            waves_per_eu_range = [0]
            kpack_range = [1, 2]
            num_warps_range = [4, 8]
            num_stage_range = [2] if triton.__version__ >= "3.2.0" else [1]
        else:
            block_m_range = [256]
            block_n_range = [256]
            block_k_range = [32]
            group_m_range = [8]
            matrix_instr_nonkdim_range = [16]
            waves_per_eu_range = [0]
            kpack_range = [2]
            num_warps_range = [8]
            num_stage_range = [2] if triton.__version__ >= "3.2.0" else [1]

        return [
            triton.Config(
                {
                    "BLOCK_M": block_m,
                    "BLOCK_N": block_n,
                    "BLOCK_K": block_k,
                    "GROUP_M": group_m,
                    "matrix_instr_nonkdim": matrix_instr_nonkdim,
                    "waves_per_eu": waves_per_eu,
                    "kpack": kpack,
                },
                num_stages=num_stages,
                num_warps=num_warps,
                pre_hook=pre_hook,
            )
            for block_m in block_m_range
            for block_n in block_n_range
            for block_k in block_k_range
            for group_m in group_m_range
            for matrix_instr_nonkdim in matrix_instr_nonkdim_range
            for waves_per_eu in waves_per_eu_range
            for kpack in kpack_range
            for num_stages in num_stage_range
            for num_warps in num_warps_range
        ]
    else:
        block_m_range = [32, 64, 128, 256]
        block_n_range = [32, 64, 128, 256]
        block_k_range = [32, 64]
        group_m_range = [4, 8]
        # WARP_SPECIALIZE only works with num_warps >=4
        num_warps_range = [4, 8] if is_sm100_plus() else [2, 4, 8]
        num_stage_range = [2, 3, 4, 5]
        if ENABLE_FULL_TURNING_SPACE:
            return [
                triton.Config(
                    {
                        "BLOCK_M": block_m,
                        "BLOCK_N": block_n,
                        "BLOCK_K": block_k,
                        "GROUP_M": group_m,
                    },
                    num_stages=num_stages,
                    num_warps=num_warps,
                    pre_hook=pre_hook,
                )
                for block_m in block_m_range
                for block_n in block_n_range
                for block_k in block_k_range
                for group_m in group_m_range
                for num_stages in num_stage_range
                for num_warps in num_warps_range
            ]
        else:
            configs = [
                triton.Config(
                    {
                        "BLOCK_M": 32,
                        "BLOCK_N": 64,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=5,
                    num_warps=2,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 128,
                        "BLOCK_N": 256,
                        "BLOCK_K": 64,
                        "GROUP_M": 8,
                    },
                    num_stages=3,
                    num_warps=8,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 64,
                        "BLOCK_N": 256,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=4,
                    num_warps=4,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 128,
                        "BLOCK_N": 128,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=4,
                    num_warps=4,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 128,
                        "BLOCK_N": 64,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=4,
                    num_warps=4,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 64,
                        "BLOCK_N": 128,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=4,
                    num_warps=4,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 128,
                        "BLOCK_N": 32,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=4,
                    num_warps=4,
                    pre_hook=pre_hook,
                ),
                triton.Config(
                    {
                        "BLOCK_M": 64,
                        "BLOCK_N": 32,
                        "BLOCK_K": 32,
                        "GROUP_M": 8,
                    },
                    num_stages=5,
                    num_warps=2,
                    pre_hook=pre_hook,
                ),
            ]
            if is_sm100_plus():
                configs += [
                    triton.Config(
                        {
                            "BLOCK_M": 128,
                            "BLOCK_N": 256,
                            "BLOCK_K": 64,
                            "GROUP_M": 8,
                        },
                        num_stages=3,
                        num_warps=4,
                        pre_hook=pre_hook,
                    ),
                ]
                return [c for c in configs if c.num_warps >= 4]

            return configs


def _get_addmm_tma_ws_persistent_configs(pre_hook=None) -> List[triton.Config]:
    """Get configs for _addmm_fwd_tma_ws_persistent (sm100+ TLX kernel).

    This kernel has unique requirements (warp specialization, PAIR_CTA,
    EPILOGUE_SUBTILE) that don't apply to the other addmm kernels.
    """
    if ENABLE_FULL_TURNING_SPACE:
        block_m_range = [64, 128, 256]
        block_n_range = [64, 128, 256]
        block_k_range = [64, 128, 256]
        group_m_range = [8]
        num_warps_range = [4]
        num_stage_range = [1]
        epilogue_subtile_range = [1, 2, 4]
        num_mma_groups_range = [1, 2]
        return [
            triton.Config(
                {
                    "BLOCK_M": block_m,
                    "BLOCK_N": block_n,
                    "BLOCK_K": block_k,
                    "GROUP_M": group_m,
                    "EPILOGUE_SUBTILE": epilogue_subtile,
                    "NUM_MMA_GROUPS": num_mma_groups,
                    "NUM_TMEM_BUFFERS": 1 if num_mma_groups == 2 else 2,
                    "NUM_SMEM_BUFFERS": num_smem_buffers,
                },
                num_stages=num_stages,
                num_warps=num_warps,
                pre_hook=pre_hook,
            )
            for block_m in block_m_range
            for block_n in block_n_range
            for block_k in block_k_range
            for group_m in group_m_range
            for num_stages in num_stage_range
            for num_warps in num_warps_range
            for epilogue_subtile in epilogue_subtile_range
            for num_mma_groups in num_mma_groups_range
            for num_smem_buffers in [3, 4, 5]
        ]
    else:
        configs = []
        for block_m, block_n, block_k in [
            (128, 256, 64),
            (128, 128, 64),
            (64, 128, 64),
            (64, 256, 64),
            (128, 64, 128),
        ]:
            # Note: num_smem_buffers is pruned to 1 in
            # the pruning function.
            for num_smem_buffers in [3, 4, 5]:
                configs.append(
                    triton.Config(
                        {
                            "BLOCK_M": block_m,
                            "BLOCK_N": block_n,
                            "BLOCK_K": block_k,
                            "GROUP_M": 8,
                            "EPILOGUE_SUBTILE": 1,
                            "NUM_MMA_GROUPS": 1,
                            "NUM_TMEM_BUFFERS": 2,
                            "NUM_SMEM_BUFFERS": num_smem_buffers,
                        },
                        num_stages=1,
                        num_warps=4,
                        pre_hook=pre_hook,
                    ),
                )
        return configs


def get_triton_persistent_configs(pre_hook=None) -> List[triton.Config]:
    if not _use_meta_ws():
        configs = get_mm_configs(pre_hook=pre_hook)
        for c in configs:
            c.kwargs["DATA_PARTITION_FACTOR"] = 1
            c.kwargs["EPILOGUE_SUBTILE"] = 1
            c.kwargs["SEPARATE_EPILOGUE_STORE"] = True
            c.kwargs["TWO_CTAS"] = False
        return configs
    two_ctas_values = [False, True] if _tl_dot_supports_two_ctas() else [False]
    configs = [
        triton.Config(  # pyre-ignore[28]
            {
                "BLOCK_M": block_m,
                "BLOCK_N": block_n,
                "BLOCK_K": block_k,
                "GROUP_M": 8,
                "EPILOGUE_SUBTILE": subtile,
                "DATA_PARTITION_FACTOR": DP,
                "SEPARATE_EPILOGUE_STORE": separate_epilogue_store,
                "TWO_CTAS": two_ctas,
            },
            num_stages=num_stages,
            num_warps=4,
            pre_hook=pre_hook,
            # pyrefly: ignore [unexpected-keyword]
            early_tma_store_lowering=1,
            ctas_per_cga=(2, 1, 1) if two_ctas else None,
        )
        for block_m in [64, 128, 256]
        for block_n in [64, 128, 256]
        for block_k in [64, 128, 256]
        for num_stages in [2, 3, 4]
        for subtile in [1, 2, 4, 8]
        for DP in [1, 2]
        for two_ctas in two_ctas_values
        for separate_epilogue_store in [False, True]
    ]
    return configs


@triton_autotune(
    configs=get_mm_configs(),
    key=["N", "K"],
)
@triton.jit
def _addmm_fwd(
    x_ptr,
    w_ptr,
    y_ptr,
    z_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wk,
    stride_wn,
    stride_ym,
    stride_yn,
    stride_zm,
    stride_zn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BROADCAST_Y: tl.constexpr,
    ADD_IN_BIAS_DTYPE: tl.constexpr,
):
    pid_0, pid_1 = tl.program_id(axis=0), tl.program_id(axis=1)
    pid = pid_0 * tl.num_programs(axis=1) + pid_1
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (pid_m * BLOCK_M + offs_m)[:, None] < M
    mask_n = (pid_n * BLOCK_N + offs_n)[None, :] < N
    x_ptr += pid_m.to(tl.int64) * BLOCK_M * stride_xm
    x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
    w_ptr += pid_n.to(tl.int64) * BLOCK_N * stride_wn
    w_ptrs = w_ptr + (offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        mask_k = offs_k[None, :] < K - k * BLOCK_K
        x = tl.load(x_ptrs, mask=mask_k & mask_m, other=0.0)
        mask_k = offs_k[:, None] < K - k * BLOCK_K
        w = tl.load(w_ptrs, mask=mask_k & mask_n, other=0.0)
        accumulator += tl.dot(x, w, allow_tf32=ALLOW_TF32)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    z_mask = mask_m & mask_n
    if BROADCAST_Y:
        # y is a vector, broadcast to add to z
        y_ptr += pid_n.to(tl.int64) * BLOCK_N * stride_yn
        y_ptrs = y_ptr + stride_yn * offs_n[None, :]
        y = tl.load(y_ptrs, mask=mask_n)
    else:
        y_ptr += pid_m.to(tl.int64) * BLOCK_M * stride_ym
        y_ptr += pid_n.to(tl.int64) * BLOCK_N * stride_yn
        y_ptrs = y_ptr + stride_ym * offs_m[:, None] + stride_yn * offs_n[None, :]
        y = tl.load(y_ptrs, mask=z_mask)
    if ADD_IN_BIAS_DTYPE:
        z = (accumulator.to(z_ptr.dtype.element_ty) + y).to(z_ptr.dtype.element_ty)
    else:
        z = (accumulator + y.to(tl.float32)).to(z_ptr.dtype.element_ty)
    z_ptr += pid_m.to(tl.int64) * BLOCK_M * stride_zm
    z_ptr += pid_n.to(tl.int64) * BLOCK_N * stride_zn
    z_ptrs = z_ptr + stride_zm * offs_m[:, None] + stride_zn * offs_n[None, :]
    tl.store(z_ptrs, z, mask=z_mask)


def _addmm_tma_set_block_size_hook(nargs):
    BLOCK_M = nargs["BLOCK_M"]
    BLOCK_N = nargs["BLOCK_N"]
    BLOCK_K = nargs["BLOCK_K"]
    NUM_MMA_GROUPS = nargs.get("NUM_MMA_GROUPS", 1)
    BLOCK_M_SPLIT = BLOCK_M // NUM_MMA_GROUPS
    PAIR_CTA = nargs.get("PAIR_CTA", False)
    nargs["x_desc"].block_shape = [BLOCK_M_SPLIT, BLOCK_K]
    # In PAIR_CTA mode, each CTA loads BLOCK_N // 2 of W
    if PAIR_CTA:
        nargs["w_desc"].block_shape = [BLOCK_K, BLOCK_N // 2]
    else:
        nargs["w_desc"].block_shape = [BLOCK_K, BLOCK_N]
    EPILOGUE_SUBTILE = nargs.get("EPILOGUE_SUBTILE", 1)
    nargs["z_desc"].block_shape = [BLOCK_M_SPLIT, BLOCK_N // EPILOGUE_SUBTILE]
    if nargs["BROADCAST_Y"]:
        nargs["y_desc"].block_shape = [1, BLOCK_N // EPILOGUE_SUBTILE]
    else:
        nargs["y_desc"].block_shape = [BLOCK_M_SPLIT, BLOCK_N // EPILOGUE_SUBTILE]


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _addmm_persistent_tile_body(
    x_desc,
    w_desc,
    y_desc,
    z_desc,
    tile_id,
    num_pid_in_group,
    num_pid_m,
    k_tiles,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BROADCAST_Y: tl.constexpr,
    NUM_SMS: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    INNER_WARP_SPECIALIZE: tl.constexpr,
    TWO_CTAS: tl.constexpr,
    ADD_IN_BIAS_DTYPE: tl.constexpr,
):
    pid_m, pid_n = _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_M, NUM_SMS)
    offs_xm = pid_m * BLOCK_M
    offs_wn = pid_n * BLOCK_N
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, k_tiles, warp_specialize=INNER_WARP_SPECIALIZE):
        offs_k = k * BLOCK_K
        x = x_desc.load([offs_xm, offs_k])
        w = w_desc.load([offs_k, offs_wn])
        if TWO_CTAS:
            # pyre-ignore[28]: two_ctas is only available in beta Triton.
            accumulator = tl.dot(
                x,
                w,
                accumulator,
                allow_tf32=ALLOW_TF32,
                # pyrefly: ignore [unexpected-keyword]
                two_ctas=True,
            )
        else:
            accumulator = tl.dot(
                x,
                w,
                accumulator,
                allow_tf32=ALLOW_TF32,
            )

    # Epilogue subtiling breaks the store into multiple pieces to reduce
    # shared memory consumption and allow higher stage counts.
    tl.static_assert(
        EPILOGUE_SUBTILE <= 8,
        "EPILOGUE_SUBTILE > 8 is not supported",
    )
    acc_subtiles = _split_n_2D(accumulator, EPILOGUE_SUBTILE)  # pyre-ignore[16]
    slice_size: tl.constexpr = BLOCK_N // EPILOGUE_SUBTILE
    for i in tl.static_range(EPILOGUE_SUBTILE):
        if BROADCAST_Y:
            y_i = y_desc.load([0, offs_wn + i * slice_size])
        else:
            y_i = y_desc.load([offs_xm, offs_wn + i * slice_size])
        if ADD_IN_BIAS_DTYPE:
            z_i = (acc_subtiles[i].to(z_desc.dtype) + y_i).to(z_desc.dtype)
        else:
            z_i = (acc_subtiles[i] + y_i.to(tl.float32)).to(z_desc.dtype)
        z_desc.store([offs_xm, offs_wn + i * slice_size], z_i)


@triton_autotune(
    configs=get_triton_persistent_configs(pre_hook=_addmm_tma_set_block_size_hook),
    key=["M", "N", "K", "WARP_SPECIALIZE"],
    prune_configs_by={"early_config_prune": _prune_persistent_autows_configs},
)
@triton.jit
def _addmm_fwd_tma_persistent(
    x_desc,
    w_desc,
    y_desc,
    z_desc,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BROADCAST_Y: tl.constexpr,
    WARP_SPECIALIZE: tl.constexpr,
    NUM_SMS: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    DATA_PARTITION_FACTOR: tl.constexpr,
    USE_META_WS: tl.constexpr,
    TWO_CTAS: tl.constexpr,
    SEPARATE_EPILOGUE_STORE: tl.constexpr,
    ADD_IN_BIAS_DTYPE: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    if TWO_CTAS:
        num_pid_m = (num_pid_m + 1) // 2 * 2
    num_pid_n = tl.cdiv(N, BLOCK_N)
    k_tiles = tl.cdiv(K, BLOCK_K)
    num_tiles = num_pid_m * num_pid_n

    num_pid_in_group = GROUP_M * num_pid_n

    if USE_META_WS:
        # Some arguments are only available in FBexperimental.
        # pyre-ignore[28]: smem_alloc_algo is FBexperimental
        for tile_id in tl.range(
            start_pid,
            num_tiles,
            NUM_SMS,
            flatten=False,
            warp_specialize=WARP_SPECIALIZE,
            data_partition_factor=DATA_PARTITION_FACTOR,
            # pyrefly: ignore [unexpected-keyword]
            separate_epilogue_store=SEPARATE_EPILOGUE_STORE,
            # pyrefly: ignore [unexpected-keyword]
            smem_alloc_algo=1,
        ):
            _addmm_persistent_tile_body(
                x_desc,
                w_desc,
                y_desc,
                z_desc,
                tile_id,
                num_pid_in_group,
                num_pid_m,
                k_tiles,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                GROUP_M=GROUP_M,
                ALLOW_TF32=ALLOW_TF32,
                BROADCAST_Y=BROADCAST_Y,
                NUM_SMS=NUM_SMS,
                EPILOGUE_SUBTILE=EPILOGUE_SUBTILE,
                INNER_WARP_SPECIALIZE=tl.constexpr(False),
                TWO_CTAS=TWO_CTAS,
                ADD_IN_BIAS_DTYPE=ADD_IN_BIAS_DTYPE,
            )
    else:
        # Pure OAI Triton version.
        for tile_id in tl.range(
            start_pid, num_tiles, NUM_SMS, flatten=True, warp_specialize=WARP_SPECIALIZE
        ):
            _addmm_persistent_tile_body(
                x_desc,
                w_desc,
                y_desc,
                z_desc,
                tile_id,
                num_pid_in_group,
                num_pid_m,
                k_tiles,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                BLOCK_K=BLOCK_K,
                GROUP_M=GROUP_M,
                ALLOW_TF32=ALLOW_TF32,
                BROADCAST_Y=BROADCAST_Y,
                NUM_SMS=NUM_SMS,
                EPILOGUE_SUBTILE=EPILOGUE_SUBTILE,
                INNER_WARP_SPECIALIZE=WARP_SPECIALIZE,
                TWO_CTAS=TWO_CTAS,
                ADD_IN_BIAS_DTYPE=ADD_IN_BIAS_DTYPE,
            )


@triton_autotune(
    configs=get_mm_configs(pre_hook=_addmm_tma_set_block_size_hook),
    key=["N", "K"],
)
@triton.jit
def _addmm_fwd_tma_ws(
    x_desc,
    w_desc,
    y_desc,
    z_desc,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BROADCAST_Y: tl.constexpr,
    NUM_SMEM_BUFFERS: tl.constexpr,
):
    # pyrefly: ignore [missing-attribute]
    x_buffers = tlx.local_alloc((BLOCK_M, BLOCK_K), x_desc.dtype, NUM_SMEM_BUFFERS)
    # pyrefly: ignore [missing-attribute]
    w_buffers = tlx.local_alloc((BLOCK_K, BLOCK_N), w_desc.dtype, NUM_SMEM_BUFFERS)
    # pyrefly: ignore [missing-attribute]
    acc_tmem_buffer = tlx.local_alloc(
        # pyrefly: ignore [missing-attribute]
        (BLOCK_M, BLOCK_N),
        tl.float32,
        tl.constexpr(1),
        # pyrefly: ignore [missing-attribute]
        tlx.storage_kind.tmem,
    )

    if BROADCAST_Y:
        # pyrefly: ignore [missing-attribute]
        y_buffer = tlx.local_alloc((1, BLOCK_N), y_desc.dtype, tl.constexpr(1))
    else:
        # pyrefly: ignore [missing-attribute]
        y_buffer = tlx.local_alloc((BLOCK_M, BLOCK_N), y_desc.dtype, tl.constexpr(1))
    # pyrefly: ignore [missing-attribute]
    z_buffer = tlx.local_alloc((BLOCK_M, BLOCK_N), z_desc.dtype, tl.constexpr(1))

    # pyrefly: ignore [missing-attribute]
    smem_full_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=1)
    # pyrefly: ignore [missing-attribute]
    smem_empty_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=1)
    # pyrefly: ignore [missing-attribute]
    y_load_barrier = tlx.alloc_barriers(num_barriers=1, arrive_count=1)

    # pyrefly: ignore [missing-attribute]
    with tlx.async_tasks():
        # Producer task: TMA loads
        # pyrefly: ignore [missing-attribute]
        with tlx.async_task("default"):
            pid_0, pid_1 = tl.program_id(axis=0), tl.program_id(axis=1)
            pid = pid_0 * tl.num_programs(axis=1) + pid_1
            num_pid_m = tl.cdiv(M, BLOCK_M)
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (pid % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m

            offs_xm = pid_m * BLOCK_M
            offs_wn = pid_n * BLOCK_N
            k_tiles = tl.cdiv(K, BLOCK_K)

            load_phase = 0
            for k in range(0, k_tiles):
                buf = k % int(NUM_SMEM_BUFFERS)

                # Wait for buffer to be free
                if k >= NUM_SMEM_BUFFERS:
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(smem_empty_bars[buf], load_phase ^ 1)

                offs_k = k * BLOCK_K
                # pyrefly: ignore [missing-attribute]
                tlx.barrier_expect_bytes(
                    smem_full_bars[buf],
                    2 * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N),
                )
                # pyrefly: ignore [missing-attribute]
                tlx.async_descriptor_load(
                    x_desc, x_buffers[buf], [offs_xm, offs_k], smem_full_bars[buf]
                )
                # pyrefly: ignore [missing-attribute]
                tlx.async_descriptor_load(
                    w_desc, w_buffers[buf], [offs_k, offs_wn], smem_full_bars[buf]
                )

                load_phase = load_phase ^ (buf == NUM_SMEM_BUFFERS - 1)

        # Consumer task: async_dot MMA
        # pyrefly: ignore [missing-attribute]
        with tlx.async_task(num_warps=4, num_regs=232):
            pid_0, pid_1 = tl.program_id(axis=0), tl.program_id(axis=1)
            pid = pid_0 * tl.num_programs(axis=1) + pid_1
            num_pid_m = tl.cdiv(M, BLOCK_M)
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            group_id = pid // num_pid_in_group
            first_pid_m = group_id * GROUP_M
            group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
            pid_m = first_pid_m + (pid % group_size_m)
            pid_n = (pid % num_pid_in_group) // group_size_m

            offs_xm = pid_m * BLOCK_M
            offs_wn = pid_n * BLOCK_N
            k_tiles = tl.cdiv(K, BLOCK_K)

            # Start async load of y early
            # pyrefly: ignore [missing-attribute]
            y_buf_view = tlx.local_view(y_buffer, 0)
            # pyrefly: ignore [missing-attribute]
            y_load_bar = tlx.local_view(y_load_barrier, 0)
            if BROADCAST_Y:
                # pyrefly: ignore [missing-attribute]
                tlx.barrier_expect_bytes(y_load_bar, 1 * BLOCK_N * 2)
                # pyrefly: ignore [missing-attribute]
                tlx.async_descriptor_load(y_desc, y_buf_view, [0, offs_wn], y_load_bar)
            else:
                # pyrefly: ignore [missing-attribute]
                tlx.barrier_expect_bytes(y_load_bar, BLOCK_M * BLOCK_N * 2)
                # pyrefly: ignore [missing-attribute]
                tlx.async_descriptor_load(
                    y_desc, y_buf_view, [offs_xm, offs_wn], y_load_bar
                )

            dot_phase = 0
            for k in range(0, k_tiles):
                buf = k % int(NUM_SMEM_BUFFERS)
                # pyrefly: ignore [missing-attribute]
                tlx.barrier_wait(smem_full_bars[buf], dot_phase)

                # pyrefly: ignore [missing-attribute]
                tlx.async_dot(
                    x_buffers[buf],
                    w_buffers[buf],
                    acc_tmem_buffer[0],
                    use_acc=k > 0,
                    mBarriers=[smem_empty_bars[buf]],
                    out_dtype=tl.float32,
                )

                dot_phase = dot_phase ^ (buf == NUM_SMEM_BUFFERS - 1)

            last_buf = (k_tiles - 1) % NUM_SMEM_BUFFERS
            last_dot_phase = dot_phase ^ (last_buf == NUM_SMEM_BUFFERS - 1)
            # pyrefly: ignore [missing-attribute]
            tlx.barrier_wait(smem_empty_bars[last_buf], last_dot_phase)

            # pyrefly: ignore [missing-attribute]
            tmem_result = tlx.local_load(acc_tmem_buffer[0])

            # pyrefly: ignore [missing-attribute]
            tlx.barrier_wait(y_load_bar, 0)
            # pyrefly: ignore [missing-attribute]
            y = tlx.local_load(y_buf_view)

            z = (tmem_result + y.to(tl.float32)).to(z_desc.dtype)
            # pyrefly: ignore [missing-attribute]
            z_buf_view = tlx.local_view(z_buffer, 0)
            # pyrefly: ignore [missing-attribute]
            tlx.local_store(z_buf_view, z)
            # pyrefly: ignore [missing-attribute]
            tlx.async_descriptor_store(z_desc, z_buf_view, [offs_xm, offs_wn])
            # pyrefly: ignore [missing-attribute]
            tlx.async_descriptor_store_wait(0)


@triton_autotune(
    configs=_get_addmm_tma_ws_persistent_configs(
        pre_hook=_addmm_tma_set_block_size_hook
    ),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_configs_for_tlx_persistent_addmm},
)
@triton.jit
def _addmm_fwd_tma_ws_persistent(  # noqa: C901
    x_desc,
    w_desc,
    y_desc,
    z_desc,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BROADCAST_Y: tl.constexpr,
    NUM_SMEM_BUFFERS: tl.constexpr,
    NUM_TMEM_BUFFERS: tl.constexpr,
    NUM_SMS: tl.constexpr,
    EPILOGUE_SUBTILE: tl.constexpr,
    PAIR_CTA: tl.constexpr,
    NUM_MMA_GROUPS: tl.constexpr,
):
    BLOCK_M_SPLIT: tl.constexpr = BLOCK_M // NUM_MMA_GROUPS

    # Allocate buffers once for all tiles
    # pyrefly: ignore [missing-attribute]
    x_buffers = tlx.local_alloc(
        (BLOCK_M_SPLIT, BLOCK_K), x_desc.dtype, NUM_SMEM_BUFFERS * NUM_MMA_GROUPS
    )
    # In pair CTA mode, each CTA only needs to load half of W
    if PAIR_CTA:
        # pyrefly: ignore [missing-attribute]
        w_buffers = tlx.local_alloc(
            (BLOCK_K, BLOCK_N // 2), w_desc.dtype, NUM_SMEM_BUFFERS
        )
    else:
        # pyrefly: ignore [missing-attribute]
        w_buffers = tlx.local_alloc((BLOCK_K, BLOCK_N), w_desc.dtype, NUM_SMEM_BUFFERS)
    # pyrefly: ignore [missing-attribute]
    tmem_buffers = tlx.local_alloc(
        (BLOCK_M_SPLIT, BLOCK_N),
        tl.float32,
        NUM_TMEM_BUFFERS * NUM_MMA_GROUPS,
        # pyrefly: ignore [missing-attribute]
        tlx.storage_kind.tmem,
    )
    slice_size: tl.constexpr = BLOCK_N // EPILOGUE_SUBTILE

    # pyrefly: ignore [bad-assignment]
    Y_Z_SHARED: tl.constexpr = NUM_MMA_GROUPS == 2 and not BROADCAST_Y
    if Y_Z_SHARED:
        NUM_Z_BUFFERS: tl.constexpr = EPILOGUE_SUBTILE * NUM_MMA_GROUPS
    else:
        NUM_Z_BUFFERS: tl.constexpr = NUM_MMA_GROUPS

    if Y_Z_SHARED:
        # pyrefly: ignore [missing-attribute]
        bias_storage_alias = tlx.storage_alias_spec(storage=tlx.storage_kind.smem)
        # pyrefly: ignore [missing-attribute]
        y_buffers = tlx.local_alloc(
            (BLOCK_M_SPLIT, slice_size),
            y_desc.dtype,
            NUM_Z_BUFFERS,
            reuse=bias_storage_alias,
        )
        # pyrefly: ignore [missing-attribute]
        z_buffers = tlx.local_alloc(
            (BLOCK_M_SPLIT, slice_size),
            z_desc.dtype,
            NUM_Z_BUFFERS,
            reuse=bias_storage_alias,
        )
        # Define y and z to share a single buffer
        bias_storage_alias.set_buffer_overlap(
            # pyrefly: ignore [missing-attribute]
            tlx.reuse_group(
                y_buffers,
                z_buffers,
                # pyrefly: ignore [missing-attribute]
                group_type=tlx.reuse_group_type.shared,
            )
        )
    else:
        if BROADCAST_Y:
            # pyrefly: ignore [missing-attribute]
            y_buffers = tlx.local_alloc(
                (1, slice_size), y_desc.dtype, EPILOGUE_SUBTILE * NUM_MMA_GROUPS
            )
        else:
            # pyrefly: ignore [missing-attribute]
            y_buffers = tlx.local_alloc(
                (BLOCK_M_SPLIT, slice_size),
                y_desc.dtype,
                EPILOGUE_SUBTILE * NUM_MMA_GROUPS,
            )
        # pyrefly: ignore [missing-attribute]
        z_buffers = tlx.local_alloc(
            (BLOCK_M_SPLIT, slice_size), z_desc.dtype, NUM_Z_BUFFERS
        )

    # pyrefly: ignore [missing-attribute]
    cluster_cta_rank = tlx.cluster_cta_rank()
    pred_cta0 = cluster_cta_rank == 0
    if PAIR_CTA:
        # pyrefly: ignore [missing-attribute]
        cta_bars = tlx.alloc_barriers(
            num_barriers=NUM_SMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=2
        )

    # Barriers for producer <-> MMA (separate X and W barriers)
    # pyrefly: ignore [missing-attribute]
    x_smem_full_bars = tlx.alloc_barriers(
        num_barriers=NUM_SMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1
    )
    # pyrefly: ignore [missing-attribute]
    x_smem_empty_bars = tlx.alloc_barriers(
        num_barriers=NUM_SMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1
    )
    # pyrefly: ignore [missing-attribute]
    w_smem_full_bars = tlx.alloc_barriers(num_barriers=NUM_SMEM_BUFFERS, arrive_count=1)
    # Barriers for MMA <-> Epilogue
    # pyrefly: ignore [missing-attribute]
    tmem_full_bars = tlx.alloc_barriers(
        num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1
    )
    # pyrefly: ignore [missing-attribute]
    tmem_empty_bars = tlx.alloc_barriers(
        num_barriers=NUM_TMEM_BUFFERS * NUM_MMA_GROUPS, arrive_count=1
    )
    # Barriers for producer <-> Epilogue
    # y_load_bar: producer signals when y data is ready
    # y_empty_bar: epilogue signals when done using y buffer
    # pyrefly: ignore [missing-attribute]
    y_load_bars = tlx.alloc_barriers(
        num_barriers=EPILOGUE_SUBTILE * NUM_MMA_GROUPS, arrive_count=1
    )
    # pyrefly: ignore [missing-attribute]
    y_empty_bars = tlx.alloc_barriers(
        num_barriers=EPILOGUE_SUBTILE * NUM_MMA_GROUPS, arrive_count=1
    )
    # pyrefly: ignore [missing-attribute]
    z_load_bars = tlx.alloc_barriers(num_barriers=NUM_Z_BUFFERS, arrive_count=1)
    # pyrefly: ignore [missing-attribute]
    z_empty_bars = tlx.alloc_barriers(num_barriers=NUM_Z_BUFFERS, arrive_count=1)

    # pyrefly: ignore [missing-attribute]
    with tlx.async_tasks():
        # Epilogue consumer: waits for Y from producer, adds bias, stores to SMEM.
        # pyrefly: ignore [missing-attribute]
        with tlx.async_task("default"):
            start_pid = tl.program_id(axis=0)
            num_pid_m = tl.cdiv(M, BLOCK_M)
            if PAIR_CTA:
                # Round up to even for proper CTA pairing
                num_pid_m = (num_pid_m + 1) // 2 * 2
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_tiles = num_pid_m * num_pid_n

            tmem_read_phase = 0
            cur_tmem_buf = 0
            y_load_phase = 0
            z_load_phase = 0

            z_idx = 0
            for _ in range(start_pid, num_tiles, NUM_SMS):
                for slice_id in tl.static_range(EPILOGUE_SUBTILE):
                    for group_id in tl.static_range(NUM_MMA_GROUPS):
                        buf_idx = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf
                        acc_tmem = tmem_buffers[buf_idx]
                        if slice_id == 0:
                            # Wait for MMA to finish computing this group
                            # pyrefly: ignore [missing-attribute]
                            tlx.barrier_wait(tmem_full_bars[buf_idx], tmem_read_phase)

                        # Load result from TMEM and add bias
                        # pyrefly: ignore [missing-attribute]
                        acc_subslice = tlx.subslice(
                            acc_tmem, slice_id * slice_size, slice_size
                        )
                        # pyrefly: ignore [missing-attribute]
                        result = tlx.local_load(acc_subslice)
                        if slice_id == EPILOGUE_SUBTILE - 1:
                            # Signal MMA that this TMEM buffer is now free
                            # pyrefly: ignore [missing-attribute]
                            tlx.barrier_arrive(tmem_empty_bars[buf_idx], 1)

                        y_idx = slice_id * NUM_MMA_GROUPS + group_id
                        # pyrefly: ignore [missing-attribute]
                        y_buf_view = tlx.local_view(y_buffers, y_idx)
                        # pyrefly: ignore [missing-attribute]
                        y_full = tlx.local_view(y_load_bars, y_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_wait(y_full, y_load_phase)
                        # pyrefly: ignore [missing-attribute]
                        y = tlx.local_load(y_buf_view)
                        # If Y and Z are not shared signal we can load the next bias.
                        if not Y_Z_SHARED:
                            # pyrefly: ignore [missing-attribute]
                            y_empty = tlx.local_view(y_empty_bars, y_idx)
                            # pyrefly: ignore [missing-attribute]
                            tlx.barrier_arrive(y_empty, 1)
                        z = (result + y.to(tl.float32)).to(z_desc.dtype)
                        # pyrefly: ignore [missing-attribute]
                        z_buf_view = tlx.local_view(z_buffers, z_idx)
                        # If Y and Z are not shared wait for Z to be empty.
                        # If there are shared this already guaranteed.
                        if not Y_Z_SHARED:
                            # pyrefly: ignore [missing-attribute]
                            z_empty = tlx.local_view(z_empty_bars, z_idx)
                            # pyrefly: ignore [missing-attribute]
                            tlx.barrier_wait(z_empty, z_load_phase ^ 1)
                        # pyrefly: ignore [missing-attribute]
                        tlx.local_store(z_buf_view, z)
                        # pyrefly: ignore [missing-attribute]
                        z_full = tlx.local_view(z_load_bars, z_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_arrive(z_full, 1)
                        z_load_phase = z_load_phase ^ (z_idx == (NUM_Z_BUFFERS - 1))
                        # pyre-ignore[58]
                        z_idx = (z_idx + 1) % NUM_Z_BUFFERS

                tmem_read_phase = tmem_read_phase ^ (
                    cur_tmem_buf == int(NUM_TMEM_BUFFERS) - 1
                )
                y_load_phase = y_load_phase ^ 1

                cur_tmem_buf = (cur_tmem_buf + 1) % int(NUM_TMEM_BUFFERS)

        # MMA consumer: performs matrix multiplication
        # pyrefly: ignore [missing-attribute]
        with tlx.async_task(num_warps=1, num_regs=24):
            start_pid = tl.program_id(axis=0)
            num_pid_m = tl.cdiv(M, BLOCK_M)
            if PAIR_CTA:
                # Round up to even for proper CTA pairing
                num_pid_m = (num_pid_m + 1) // 2 * 2
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            num_tiles = num_pid_m * num_pid_n
            k_tiles = tl.cdiv(K, BLOCK_K)

            dot_phase = 0
            tmem_write_phase = 1
            cur_tmem_buf = 0
            processed_k_iters = 0

            for tile_id in range(start_pid, num_tiles, NUM_SMS):
                pid_m, pid_n = _compute_pid(
                    tile_id, num_pid_in_group, num_pid_m, GROUP_M, NUM_SMS
                )

                # First K iteration (peeled): use_acc=False
                buf = processed_k_iters % int(NUM_SMEM_BUFFERS)
                # pyrefly: ignore [missing-attribute]
                tlx.barrier_wait(w_smem_full_bars[buf], dot_phase)

                for group_id in tl.static_range(NUM_MMA_GROUPS):
                    a_buf = group_id * NUM_SMEM_BUFFERS + buf
                    acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf

                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(x_smem_full_bars[a_buf], dot_phase)

                    # Wait for epilogue to finish with this TMEM buffer
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(tmem_empty_bars[acc_buf], tmem_write_phase)

                    if PAIR_CTA:
                        # pyre-ignore[61]
                        tlx.barrier_arrive(cta_bars[a_buf], 1, remote_cta_rank=0)
                        # pyre-ignore[61]
                        tlx.barrier_wait(
                            # pyre-ignore[61]
                            cta_bars[a_buf],
                            phase=dot_phase,
                            pred=pred_cta0,
                        )

                    # pyrefly: ignore [missing-attribute]
                    tlx.async_dot(
                        x_buffers[a_buf],
                        w_buffers[buf],
                        tmem_buffers[acc_buf],
                        use_acc=False,
                        mBarriers=[x_smem_empty_bars[a_buf]],
                        two_ctas=PAIR_CTA,
                        out_dtype=tl.float32,
                    )

                dot_phase = dot_phase ^ (buf == int(NUM_SMEM_BUFFERS) - 1)

                # Remaining K iterations: use_acc=True
                for k in range(1, k_tiles):
                    buf = (processed_k_iters + k) % int(NUM_SMEM_BUFFERS)
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(w_smem_full_bars[buf], dot_phase)

                    for group_id in tl.static_range(NUM_MMA_GROUPS):
                        a_buf = group_id * NUM_SMEM_BUFFERS + buf
                        acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf

                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_wait(x_smem_full_bars[a_buf], dot_phase)

                        if PAIR_CTA:
                            # pyre-ignore[61]
                            tlx.barrier_arrive(cta_bars[a_buf], 1, remote_cta_rank=0)
                            # pyre-ignore[61]
                            tlx.barrier_wait(
                                # pyre-ignore[61]
                                cta_bars[a_buf],
                                phase=dot_phase,
                                # pyre-ignore[61]
                                pred=pred_cta0,
                            )

                        # pyrefly: ignore [missing-attribute]
                        tlx.async_dot(
                            x_buffers[a_buf],
                            w_buffers[buf],
                            tmem_buffers[acc_buf],
                            use_acc=True,
                            mBarriers=[x_smem_empty_bars[a_buf]],
                            two_ctas=PAIR_CTA,
                            out_dtype=tl.float32,
                        )

                    dot_phase = dot_phase ^ (buf == int(NUM_SMEM_BUFFERS) - 1)

                # Wait for last MMA to complete and signal epilogue
                last_buf = (processed_k_iters + k_tiles - 1) % int(NUM_SMEM_BUFFERS)
                last_dot_phase = dot_phase ^ (last_buf == int(NUM_SMEM_BUFFERS) - 1)
                for group_id in tl.static_range(NUM_MMA_GROUPS):
                    a_buf = group_id * NUM_SMEM_BUFFERS + last_buf
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(x_smem_empty_bars[a_buf], last_dot_phase)
                    acc_buf = group_id * NUM_TMEM_BUFFERS + cur_tmem_buf
                    # Signal epilogue that result is ready
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_arrive(tmem_full_bars[acc_buf], 1)

                tmem_write_phase = tmem_write_phase ^ (
                    cur_tmem_buf == int(NUM_TMEM_BUFFERS) - 1
                )
                cur_tmem_buf = (cur_tmem_buf + 1) % int(NUM_TMEM_BUFFERS)
                processed_k_iters += k_tiles

        # Producer: TMA loads for X, W, and Y
        # pyrefly: ignore [missing-attribute]
        with tlx.async_task(num_warps=1, num_regs=24):
            start_pid = tl.program_id(axis=0)
            num_pid_m = tl.cdiv(M, BLOCK_M)
            if PAIR_CTA:
                # Round up to even for proper CTA pairing
                num_pid_m = (num_pid_m + 1) // 2 * 2
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            num_tiles = num_pid_m * num_pid_n
            k_tiles = tl.cdiv(K, BLOCK_K)

            load_phase = 0
            y_load_phase = 0
            processed_k_iters = 0

            for tile_id in range(start_pid, num_tiles, NUM_SMS):
                pid_m, pid_n = _compute_pid(
                    tile_id, num_pid_in_group, num_pid_m, GROUP_M, NUM_SMS
                )
                offs_xm = pid_m * BLOCK_M
                # Full tile offset for y loading (both CTAs use same y)
                offs_wn_full = pid_n * BLOCK_N
                # Split W into two parts so each CTA has different offset
                if PAIR_CTA:
                    # pyre-ignore[61]
                    offs_wn = pid_n * BLOCK_N + cluster_cta_rank * (BLOCK_N // 2)
                else:
                    offs_wn = pid_n * BLOCK_N

                for k in range(0, k_tiles):
                    buf = (processed_k_iters + k) % int(NUM_SMEM_BUFFERS)
                    offs_k = k * BLOCK_K

                    # Load X for group 0
                    a_buf = buf  # 0 * NUM_SMEM_BUFFERS + buf
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(x_smem_empty_bars[a_buf], load_phase ^ 1)
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_expect_bytes(
                        x_smem_full_bars[a_buf],
                        2 * BLOCK_M_SPLIT * BLOCK_K,
                    )
                    # pyrefly: ignore [missing-attribute]
                    tlx.async_descriptor_load(
                        x_desc,
                        x_buffers[a_buf],
                        [offs_xm, offs_k],
                        x_smem_full_bars[a_buf],
                    )

                    # Load W (wait for last group's x_empty to know W is free)
                    last_a_buf = (NUM_MMA_GROUPS - 1) * NUM_SMEM_BUFFERS + buf
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(x_smem_empty_bars[last_a_buf], load_phase ^ 1)
                    if PAIR_CTA:
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_expect_bytes(
                            w_smem_full_bars[buf],
                            2 * BLOCK_K * (BLOCK_N // 2),
                        )
                    else:
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_expect_bytes(
                            w_smem_full_bars[buf],
                            2 * BLOCK_K * BLOCK_N,
                        )
                    # pyrefly: ignore [missing-attribute]
                    tlx.async_descriptor_load(
                        w_desc,
                        w_buffers[buf],
                        [offs_k, offs_wn],
                        w_smem_full_bars[buf],
                    )

                    # Load X for remaining groups
                    for group_id in tl.static_range(1, NUM_MMA_GROUPS):
                        a_buf = group_id * NUM_SMEM_BUFFERS + buf
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_wait(x_smem_empty_bars[a_buf], load_phase ^ 1)
                        offs_xm2 = offs_xm + group_id * BLOCK_M_SPLIT
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_expect_bytes(
                            x_smem_full_bars[a_buf],
                            2 * BLOCK_M_SPLIT * BLOCK_K,
                        )
                        # pyrefly: ignore [missing-attribute]
                        tlx.async_descriptor_load(
                            x_desc,
                            x_buffers[a_buf],
                            [offs_xm2, offs_k],
                            x_smem_full_bars[a_buf],
                        )

                    load_phase = load_phase ^ (buf == int(NUM_SMEM_BUFFERS) - 1)

                for slice_id in tl.static_range(EPILOGUE_SUBTILE):
                    for group_id in tl.static_range(NUM_MMA_GROUPS):
                        y_idx = slice_id * NUM_MMA_GROUPS + group_id
                        # pyrefly: ignore [missing-attribute]
                        y_buf_view = tlx.local_view(y_buffers, y_idx)
                        # pyrefly: ignore [missing-attribute]
                        y_bar = tlx.local_view(y_load_bars, y_idx)
                        # If Y and Z are shared we need to wait for Z to be empty.
                        if Y_Z_SHARED:
                            # pyrefly: ignore [missing-attribute]
                            y_empty = tlx.local_view(z_empty_bars, y_idx)
                        else:
                            # pyrefly: ignore [missing-attribute]
                            y_empty = tlx.local_view(y_empty_bars, y_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_wait(y_empty, y_load_phase ^ 1)
                        if BROADCAST_Y:
                            # pyrefly: ignore [missing-attribute]
                            tlx.barrier_expect_bytes(y_bar, 1 * slice_size * 2)
                            # pyrefly: ignore [missing-attribute]
                            tlx.async_descriptor_load(
                                y_desc,
                                y_buf_view,
                                [0, offs_wn_full + slice_id * slice_size],
                                y_bar,
                            )
                        else:
                            # pyrefly: ignore [missing-attribute]
                            tlx.barrier_expect_bytes(
                                y_bar, BLOCK_M_SPLIT * slice_size * 2
                            )
                            # pyrefly: ignore [missing-attribute]
                            tlx.async_descriptor_load(
                                y_desc,
                                y_buf_view,
                                [
                                    offs_xm + group_id * BLOCK_M_SPLIT,
                                    offs_wn_full + slice_id * slice_size,
                                ],
                                y_bar,
                            )

                y_load_phase = y_load_phase ^ 1

                processed_k_iters += k_tiles

        # TMA Store consumer. Added to simplify the barrier
        # logic.
        # pyrefly: ignore [missing-attribute]
        with tlx.async_task(num_warps=1, num_regs=24):
            start_pid = tl.program_id(axis=0)
            num_pid_m = tl.cdiv(M, BLOCK_M)
            if PAIR_CTA:
                # Round up to even for proper CTA pairing
                num_pid_m = (num_pid_m + 1) // 2 * 2
            num_pid_n = tl.cdiv(N, BLOCK_N)
            num_pid_in_group = GROUP_M * num_pid_n
            num_tiles = num_pid_m * num_pid_n
            z_load_phase = 0

            # Unroll the first iteration.
            # This guraranteed safe from our grid size.
            pid_m, pid_n = _compute_pid(
                start_pid, num_pid_in_group, num_pid_m, GROUP_M, NUM_SMS
            )
            offs_xm = pid_m * BLOCK_M
            offs_wn = pid_n * BLOCK_N
            z_idx = 0
            for slice_id in tl.static_range(EPILOGUE_SUBTILE):
                for group_id in tl.static_range(NUM_MMA_GROUPS):
                    # Determine the base "index" to decide if we need to wait on TMA.
                    z_idx_unrolled = slice_id * NUM_MMA_GROUPS + group_id
                    if z_idx_unrolled >= NUM_Z_BUFFERS:
                        # pyrefly: ignore [missing-attribute]
                        tlx.async_descriptor_store_wait(NUM_Z_BUFFERS - 1)
                        # pyrefly: ignore [missing-attribute]
                        z_empty = tlx.local_view(z_empty_bars, z_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_arrive(z_empty, 1)

                    # pyrefly: ignore [missing-attribute]
                    z_full = tlx.local_view(z_load_bars, z_idx)
                    # pyrefly: ignore [missing-attribute]
                    tlx.barrier_wait(z_full, z_load_phase)
                    # pyrefly: ignore [missing-attribute]
                    z_buf_view = tlx.local_view(z_buffers, z_idx)
                    # pyrefly: ignore [missing-attribute]
                    tlx.fence_async_shared()
                    # pyrefly: ignore [missing-attribute]
                    tlx.async_descriptor_store(
                        z_desc,
                        z_buf_view,
                        [
                            offs_xm + group_id * BLOCK_M_SPLIT,
                            offs_wn + slice_id * slice_size,
                        ],
                    )

                    z_load_phase = z_load_phase ^ (z_idx == (NUM_Z_BUFFERS - 1))
                    # pyre-ignore[58]
                    z_idx = (z_idx + 1) % NUM_Z_BUFFERS

            for tile_id in range(start_pid + NUM_SMS, num_tiles, NUM_SMS):
                pid_m, pid_n = _compute_pid(
                    tile_id, num_pid_in_group, num_pid_m, GROUP_M, NUM_SMS
                )
                offs_xm = pid_m * BLOCK_M
                offs_wn = pid_n * BLOCK_N
                for slice_id in tl.static_range(EPILOGUE_SUBTILE):
                    for group_id in tl.static_range(NUM_MMA_GROUPS):
                        # Wait on prior store to finish.
                        # pyrefly: ignore [missing-attribute]
                        tlx.async_descriptor_store_wait(NUM_Z_BUFFERS - 1)
                        # pyrefly: ignore [missing-attribute]
                        z_empty = tlx.local_view(z_empty_bars, z_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_arrive(z_empty, 1)
                        # Wait for the next load to be ready
                        # pyrefly: ignore [missing-attribute]
                        z_full = tlx.local_view(z_load_bars, z_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.barrier_wait(z_full, z_load_phase)
                        # pyrefly: ignore [missing-attribute]
                        z_buf_view = tlx.local_view(z_buffers, z_idx)
                        # pyrefly: ignore [missing-attribute]
                        tlx.async_descriptor_store(
                            z_desc,
                            z_buf_view,
                            [
                                offs_xm + group_id * BLOCK_M_SPLIT,
                                offs_wn + slice_id * slice_size,
                            ],
                        )
                        z_load_phase = z_load_phase ^ (z_idx == (NUM_Z_BUFFERS - 1))
                        # pyre-ignore[58]
                        z_idx = (z_idx + 1) % NUM_Z_BUFFERS

            # Wait for the last store.
            # pyrefly: ignore [missing-attribute]
            tlx.async_descriptor_store_wait(0)


@torch.fx.wrap
def triton_addmm_fwd_tma_persistent(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
    warp_specialize: bool | None = None,
    add_in_bias_dtype: bool = False,
) -> torch.Tensor:
    _meta_ws = _use_meta_ws()
    if warp_specialize is None:
        warp_specialize = _meta_ws

    M, K = x.shape
    _, N = w.shape

    is_y_1d = y.dim() == 1

    # Allocate output
    z = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return z

    # A dummy block value that will be overwritten when we have the real block size
    dummy_block = [1, 1]
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    x_desc = TensorDescriptor(x, x.shape, x.stride(), dummy_block)
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    w_desc = TensorDescriptor(w, w.shape, w.stride(), dummy_block)
    y = y.reshape(1, -1) if is_y_1d else y
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    y_desc = TensorDescriptor(y, y.shape, y.stride(), dummy_block)
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    z_desc = TensorDescriptor(z, z.shape, z.stride(), dummy_block)
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count

    def grid(meta):
        BLOCK_M = meta["BLOCK_M"]
        BLOCK_N = meta["BLOCK_N"]
        num_pid_m = triton.cdiv(M, BLOCK_M)
        if meta.get("TWO_CTAS", False):
            num_pid_m = (num_pid_m + 1) // 2 * 2
        num_tiles = num_pid_m * triton.cdiv(N, BLOCK_N)
        grid_size = min(NUM_SMS, num_tiles)
        if meta.get("TWO_CTAS", False) and grid_size % 2 == 1:
            grid_size = min(grid_size + 1, NUM_SMS)
            if grid_size % 2 == 1:
                grid_size -= 1
        return (grid_size,)

    _addmm_fwd_tma_persistent[grid](
        x_desc,
        w_desc,
        y_desc,
        z_desc,
        M,
        N,
        K,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        BROADCAST_Y=is_y_1d,
        WARP_SPECIALIZE=warp_specialize,
        NUM_SMS=NUM_SMS,
        USE_META_WS=_meta_ws,
        ADD_IN_BIAS_DTYPE=add_in_bias_dtype,
    )
    return z


@torch.fx.wrap
def triton_addmm_fwd_tma_ws_tlx(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    M, K = x.shape
    _, N = w.shape

    is_y_1d = y.dim() == 1

    # Allocate output
    z = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return z

    # A dummy block value that will be overwritten when we have the real block size
    dummy_block = [1, 1]
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    x_desc = TensorDescriptor(x, x.shape, x.stride(), dummy_block)
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    w_desc = TensorDescriptor(w, w.shape, w.stride(), dummy_block)
    y = y.reshape(1, -1) if is_y_1d else y
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    y_desc = TensorDescriptor(y, y.shape, y.stride(), dummy_block)
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    z_desc = TensorDescriptor(z, z.shape, z.stride(), dummy_block)

    def grid(meta):
        BLOCK_M = meta["BLOCK_M"]
        BLOCK_N = meta["BLOCK_N"]
        return (
            triton.cdiv(M, BLOCK_M),
            triton.cdiv(N, BLOCK_N),
        )

    _addmm_fwd_tma_ws[grid](
        x_desc,
        w_desc,
        y_desc,
        z_desc,
        M,
        N,
        K,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        BROADCAST_Y=is_y_1d,
        NUM_SMEM_BUFFERS=2,  # Double buffering
    )
    return z


@torch.fx.wrap
def triton_addmm_fwd_tma_ws_persistent_tlx(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    M, K = x.shape
    _, N = w.shape

    is_y_1d = y.dim() == 1

    # Allocate output
    z = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return z

    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count

    # A dummy block value that will be overwritten by the hook
    dummy_block = [1, 1]
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    x_desc = TensorDescriptor(x, x.shape, x.stride(), dummy_block)
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    w_desc = TensorDescriptor(w, w.shape, w.stride(), dummy_block)
    y = y.reshape(1, -1) if is_y_1d else y
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    y_desc = TensorDescriptor(y, y.shape, y.stride(), dummy_block)
    # pyre-ignore[6]: In call `TensorDescriptor.__init__`, for 2nd positional
    # argument, expected `List[int]` but got `Size`
    z_desc = TensorDescriptor(z, z.shape, z.stride(), dummy_block)

    def grid(meta):
        BLOCK_M = meta["BLOCK_M"]
        BLOCK_N = meta["BLOCK_N"]
        num_pid_m = triton.cdiv(M, BLOCK_M)
        num_pid_n = triton.cdiv(N, BLOCK_N)
        # Round up num_pid_m to even for PAIR_CTA cluster compatibility
        num_pid_m = (num_pid_m + 1) // 2 * 2
        total_tiles = num_pid_m * num_pid_n
        grid_size = min(NUM_SMS, total_tiles)
        # Ensure grid is even for cluster compatibility
        if grid_size % 2 == 1:
            grid_size = min(grid_size + 1, NUM_SMS)
            # If rounding up exceeds NUM_SMS and NUM_SMS is odd, round down instead
            if grid_size % 2 == 1:
                grid_size = grid_size - 1
        return (grid_size,)

    _addmm_fwd_tma_ws_persistent[grid](
        x_desc,
        w_desc,
        y_desc,
        z_desc,
        M,
        N,
        K,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        BROADCAST_Y=is_y_1d,
        NUM_SMS=NUM_SMS,
    )
    return z


@functools.lru_cache(maxsize=None)
def _is_sm80(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (8, 0)


# Devices for which this Triton's `triton.tlx.ops` has no addmm.
_TLX_ADDMM_UNSUPPORTED: Set[torch.device] = set()


def _tlx_addmm_sm80(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> bool:
    """Writes z = x @ w + y with the `triton.tlx.ops.addmm` sm80 kernel when it
    takes these inputs, and returns whether it did.

    The TLX kernel serves the (N,)-bias form: BF16, row-major x and w, M >= 128,
    N % 128 == 0, and K a multiple of 32 that splits into at least two k-steps.
    tlx.ops raises InvalidInput for anything else. The full-residual form
    (y [M, N]) stays on `_addmm_fwd`, which the TLX kernel did not beat there.
    """
    if (
        tlx_ops_addmm is None
        or not HAS_TLX
        or y.dim() != 1
        or not x.is_cuda
        or torch.compiler.is_compiling()
        or not _is_sm80(x.device)
        or x.device in _TLX_ADDMM_UNSUPPORTED
    ):
        return False
    try:
        with torch.no_grad():
            tlx_ops_addmm(y, x, w, out=z)
    except TLXInvalidInput:
        return False
    except TLXUnsupportedOp as e:
        _TLX_ADDMM_UNSUPPORTED.add(x.device)
        logger.warning(
            "triton.tlx.ops.addmm unavailable on %s, using _addmm_fwd: %s",
            x.device,
            e,
        )
        return False
    except ValueError as e:
        # Copies without sm80 support (3.8, 3.9) don't know the architecture
        # at all; only that error is permanent for the device. Anything else
        # falls back for this call alone, so a later shape still tries TLX.
        if "unrecognized CUDA compute capability" in str(e):
            _TLX_ADDMM_UNSUPPORTED.add(x.device)
            logger.warning(
                "triton.tlx.ops.addmm unavailable on %s, using _addmm_fwd: %s",
                x.device,
                e,
            )
        return False
    return True


@maybe_register_custom_op("generative_recommenders::triton_addmm_fwd", mutates_args=())
def triton_addmm_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    M, K = x.shape
    KB, N = w.shape
    assert K == KB, f"incompatible dimensions {K}, {KB}"

    is_y_1d = y.dim() == 1
    NY = y.shape[0] if is_y_1d else y.shape[1]
    assert N == NY, f"incompatible dimensions {N}, {NY}"

    # Allocate output
    z = torch.empty((M, N), device=x.device, dtype=x.dtype)
    if M == 0 or N == 0:
        return z
    if _tlx_addmm_sm80(x, w, y, z):
        return z

    grid = lambda meta: (  # noqa E731
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )

    _addmm_fwd[grid](
        x,
        w,
        y,
        z,
        M,
        N,
        K,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        y.stride(0) if not is_y_1d else 0,
        y.stride(1) if not is_y_1d else y.stride(0),
        z.stride(0),
        z.stride(1),
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        BROADCAST_Y=is_y_1d,
        ADD_IN_BIAS_DTYPE=False,
    )
    return z


@triton_addmm_fwd.register_fake
def triton_addmm_fwd_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Fake implementation for FakeTensor tracing."""
    M, _ = x.shape
    _, N = w.shape
    return torch.empty((M, N), device=x.device, dtype=x.dtype)


def triton_addmm_bwd(
    x: torch.Tensor,
    w: torch.Tensor,
    dz: torch.Tensor,
    is_y_1d: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if is_y_1d:
        dy = torch.sum(dz, dim=0)
    else:
        dy = dz
    dw = torch.mm(x.t(), dz)
    dx = torch.mm(dz, w.t())

    return dx, dw, dy


@maybe_register_custom_op(
    "generative_recommenders::maybe_triton_addmm_fwd", mutates_args=()
)
def maybe_triton_addmm_fwd(
    x: torch.Tensor,
    w: torch.Tensor,
    y: Optional[torch.Tensor],
) -> torch.Tensor:
    # triton addmm is slower than torch (cublas) on AMD/Blackwell.
    # Default to pytorch addmm on AMD/Blackwell for now.
    if y is None:
        return torch.mm(x, w)
    if is_sm100_plus() or torch.version.hip is not None:
        return torch.addmm(y, x, w)
    else:
        return triton_addmm_fwd(x=x, w=w, y=y)


@maybe_triton_addmm_fwd.register_fake
def maybe_triton_addmm_fwd_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """Fake implementation for FakeTensor tracing."""
    M, _ = x.shape
    _, N = w.shape
    return torch.empty((M, N), device=x.device, dtype=x.dtype)


class _AddMmFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, w)
        ctx.is_y_1d = y.dim() == 1
        if is_sm100_plus() and TMA_AVAILABLE and _check_tma_alignment(x, w, y):
            if x.dtype == torch.float32 or not HAS_TLX:
                return triton_addmm_fwd_tma_persistent(x, w, y, warp_specialize=True)
            else:
                return triton_addmm_fwd_tma_ws_persistent_tlx(
                    x, w, y
                )  # tlx.async_dot doesn't support fp32 inputs because of WGMMA requirements
        else:
            return triton_addmm_fwd(x, w, y)

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, dz: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (x, w) = ctx.saved_tensors
        return triton_addmm_bwd(x, w, dz, ctx.is_y_1d)


def triton_addmm(
    input: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
) -> torch.Tensor:
    return _AddMmFunction.apply(mat1, mat2, input)
