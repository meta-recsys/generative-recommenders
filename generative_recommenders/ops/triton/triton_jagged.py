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
import os
from types import ModuleType
from typing import List, Optional, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
from generative_recommenders.common import (
    autotune_max_seq_len,
    fine_grained_autotune_max_seq_len,
    switch_to_contiguous_if_needed,
    triton_autotune,
)
from generative_recommenders.ops.triton.triton_jagged_lb import (
    triton_concat_2D_jagged_jagged_lb_bwd,
    triton_concat_2D_jagged_jagged_lb_fwd,
    triton_split_2D_jagged_jagged_lb_bwd,
    triton_split_2D_jagged_jagged_lb_fwd,
)
from generative_recommenders.ops.utils import is_sm90, is_sm90_plus
from torch._inductor.runtime import triton_helpers

try:
    torch.ops.load_library(
        "//generative_recommenders/fb/ultra/ops/hopper/jagged_dense_bmm_add:jagged_dense_bmm_add"
    )
except OSError:
    pass

CUDA_JAGGED_DENSE_BMM_FWD = False
CUDA_JAGGED_DENSE_BMM_BWD = False
USE_SPLITK_JAGGED_DENSE_BMM_BWD = False

SPLIT_2D_JAGGED_KERNEL = None
GLN_MUL_DROPOUT_KERNEL = None
CONCAT_2D_JAGGED_KERNEL = None


def set_cuda_jagged_dense_bmm_fwd(value: bool) -> None:
    global CUDA_JAGGED_DENSE_BMM_FWD
    CUDA_JAGGED_DENSE_BMM_FWD = value


def get_cuda_jagged_dense_bmm_fwd() -> bool:
    # currently only supports H100
    return CUDA_JAGGED_DENSE_BMM_FWD and is_sm90()


def set_cuda_jagged_dense_bmm_bwd(value: bool) -> None:
    global CUDA_JAGGED_DENSE_BMM_BWD
    CUDA_JAGGED_DENSE_BMM_BWD = value


def get_cuda_jagged_dense_bmm_bwd() -> bool:
    # currently only supports H100
    return CUDA_JAGGED_DENSE_BMM_BWD and is_sm90()


def set_use_splitk_jagged_dense_bmm_bwd(value: bool) -> None:
    global USE_SPLITK_JAGGED_DENSE_BMM_BWD
    USE_SPLITK_JAGGED_DENSE_BMM_BWD = value


def get_use_splitk_jagged_dense_bmm_bwd() -> bool:
    return USE_SPLITK_JAGGED_DENSE_BMM_BWD


def set_split_2d_jagged_kernel(value: Optional[str]) -> None:
    global SPLIT_2D_JAGGED_KERNEL
    SPLIT_2D_JAGGED_KERNEL = value


def get_split_2d_jagged_kernel() -> Optional[str]:
    # only override during training
    if torch.is_grad_enabled():
        return SPLIT_2D_JAGGED_KERNEL
    return None


def set_concat_2d_jagged_kernel(value: Optional[str]) -> None:
    global CONCAT_2D_JAGGED_KERNEL
    CONCAT_2D_JAGGED_KERNEL = value


def get_concat_2d_jagged_kernel() -> Optional[str]:
    # only override during training
    if torch.is_grad_enabled():
        return CONCAT_2D_JAGGED_KERNEL
    return None


SPLIT_CONCAT_2D_JAGGED_USE_MULTIROW: Optional[bool] = None


def set_split_concat_2d_jagged_multirow_kernel(
    use_multirow: Optional[bool],
) -> None:
    global SPLIT_CONCAT_2D_JAGGED_USE_MULTIROW
    SPLIT_CONCAT_2D_JAGGED_USE_MULTIROW = use_multirow


def _should_use_multirow() -> bool:
    """Check if multirow kernel should be used.

    Priority order (first match wins):
      1. JAGGED_USE_MULTIROW_MI350 env var (MI350-specific, extended autotune configs)
      2. torch.version.hip: on AMD/HIP this returns True, short-circuiting BEFORE the
         module-level global, so set_split_concat_2d_jagged_multirow_kernel(False) is
         silently ignored on AMD.
      3. Module-level global set by set_split_concat_2d_jagged_multirow_kernel
      4. is_sm90_plus() hardware check
    """
    env = os.environ.get("JAGGED_USE_MULTIROW_MI350")
    if env is not None:
        return env == "1"
    # Enable multirow for AMD GPUs (CDNA benefits from processing multiple rows
    # per block due to 64-wide wavefronts) and NVIDIA SM90+ (H100/Blackwell),
    # where one CTA per BLOCK_N rows amortizes the redundant per-row offset loads
    # and cuts the single-row kernel's grid-launch/null-CTA overhead (its grid is
    # max_seq_len x B, most of which early-return on jagged data).
    if torch.version.hip is not None:
        return True
    if SPLIT_CONCAT_2D_JAGGED_USE_MULTIROW is not None:
        return SPLIT_CONCAT_2D_JAGGED_USE_MULTIROW
    return is_sm90_plus()


SPLIT_CONCAT_2D_JAGGED_USE_LB: bool = False


def set_split_concat_2d_jagged_lb_kernel(use_lb: bool) -> None:
    """Route jagged+jagged concat and split to the load-balanced (LB) Triton kernels.

    The LB kernels size their grid by the packed row count instead of
    max_seq_len x B (see triton_jagged_lb.py). They cover concat without prefix
    (including replace), split without prefix (including skip_left), and their
    backwards; every other path keeps the existing kernels.
    """
    global SPLIT_CONCAT_2D_JAGGED_USE_LB
    SPLIT_CONCAT_2D_JAGGED_USE_LB = use_lb


def _should_use_split_concat_2d_jagged_lb(
    values: torch.Tensor,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    n_prefix: int,
) -> bool:
    # Not validated on AMD GPUs, so HIP keeps the existing kernels. Like the
    # existing kernels, the LB kernels only copy values and accept any dtype.
    return (
        SPLIT_CONCAT_2D_JAGGED_USE_LB
        and torch.version.hip is None
        and offsets_a is not None
        and offsets_b is not None
        and n_prefix == 0
        and values.is_cuda
    )


def set_gln_mul_dropout_kernel(value: Optional[str]) -> None:
    global GLN_MUL_DROPOUT_KERNEL
    GLN_MUL_DROPOUT_KERNEL = value


def get_gln_mul_dropout_kernel() -> Optional[str]:
    # only override during training
    return GLN_MUL_DROPOUT_KERNEL


def _triton_concat_2D_jagged_internal(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    values_out: torch.Tensor,
    max_seq_len: int,
    B: int,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    D: int,
    dense_size: int,
    stride_dense_batch: int,
    n_prefix: int,
    is_dense_a: bool,
    is_dense_b: bool,
    is_replace: bool,
    BLOCK_D: int,
    skip_left: bool = False,
) -> None:
    use_multirow = _should_use_multirow()
    if n_prefix != 0:
        if use_multirow:

            def grid(meta):
                return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

            concat_2D_jagged_jagged_w_prefix_multirow[grid](
                OffsetsA=offsets_a,
                ValuesA=values_a,
                OffsetsB=offsets_b,
                ValuesB=values_b,
                Out=values_out,
                D=D,
                stride_ad=values_a.stride(-2),
                stride_bd=values_b.stride(-2),
                stride_od=values_out.stride(0),
                n_prefix_from_B=n_prefix,
                BLOCK_D=BLOCK_D,
                SKIP_LEFT=skip_left,
            )
        else:
            # TODO: teach the single-row kernels SKIP_LEFT so callers stop having
            # to predict the dispatch; then this assert and the
            # _should_use_multirow() checks in the autograd Functions can go away.
            assert not skip_left, (
                "skip_left=True reached the single-row fallback, which has no "
                "SKIP_LEFT parameter and always loads seq_len_a rows from ValuesA. "
                "Callers must pass `skip_left and _should_use_multirow()`."
            )
            concat_2D_jagged_jagged_w_prefix[(max_seq_len, B)](
                OffsetsA=offsets_a,
                ValuesA=values_a,
                OffsetsB=offsets_b,
                ValuesB=values_b,
                Out=values_out,
                D=D,
                stride_ad=values_a.stride(-2),
                stride_bd=values_b.stride(-2),
                stride_od=values_out.stride(0),
                n_prefix_from_B=n_prefix,
                BLOCK_D=BLOCK_D,  # pyre-ignore[6]
            )
    else:
        if use_multirow:

            def grid(meta):
                return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

            concat_2D_jagged_multirow[grid](
                OffsetsA=offsets_a,
                ValuesA=values_a,
                OffsetsB=offsets_b,
                ValuesB=values_b,
                DenseSize=dense_size,
                Out=values_out,
                D=D,
                stride_ad=values_a.stride(-2),
                stride_bd=values_b.stride(-2),
                stride_dense_batch=stride_dense_batch,
                stride_od=values_out.stride(0),
                IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
                IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
                BLOCK_D=BLOCK_D,  # pyre-ignore[6]
                IS_REPLACE=is_replace,  # pyre-ignore[6]
                SKIP_LEFT=skip_left,  # pyre-ignore[6]
            )
        else:
            assert not skip_left, (
                "skip_left=True reached the single-row fallback, which has no "
                "SKIP_LEFT parameter and always loads seq_len_a rows from ValuesA. "
                "Callers must pass `skip_left and _should_use_multirow()`."
            )
            concat_2D_jagged[(max_seq_len, B)](
                OffsetsA=offsets_a,
                ValuesA=values_a,
                OffsetsB=offsets_b,
                ValuesB=values_b,
                DenseSize=dense_size,
                Out=values_out,
                D=D,
                stride_ad=values_a.stride(-2),
                stride_bd=values_b.stride(-2),
                stride_dense_batch=stride_dense_batch,
                stride_od=values_out.stride(0),
                IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
                IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
                BLOCK_D=BLOCK_D,  # pyre-ignore[6]
                IS_REPLACE=is_replace,  # pyre-ignore[6]
            )


def _get_split_concat_2d_jagged_multirow_configs() -> List[triton.Config]:
    configs = []
    for BLOCK_N in [1, 2, 4, 8]:
        # AOT-T bakes the config autotune picks at a small trace-time shape, where
        # low-warp configs win on launch overhead. Floor at 4 warps once BLOCK_N > 1.
        num_warps_range = [1, 2, 4] if BLOCK_N == 1 else [4]
        for num_warps in num_warps_range:
            configs.append(
                triton.Config(
                    {"BLOCK_N": BLOCK_N},
                    num_warps=num_warps,
                )
            )
    return configs


def _get_split_concat_2d_jagged_multirow_configs_wrapper() -> List[triton.Config]:
    if torch.version.hip is not None:
        # AMD-specific configs with waves_per_eu and num_stages tuning.
        # - BLOCK_N: number of rows processed per block
        # - num_warps: 4+ warps needed to saturate CDNA CUs (wavefront = 64 threads)
        # - num_stages: 1-2 sufficient for these simple copy kernels
        # - waves_per_eu: AMD-specific, controls occupancy (waves per execution unit)
        configs = []
        for BLOCK_N in [1, 2, 4, 8, 16, 32]:
            for num_warps in [4, 8, 16, 32]:
                for num_stages in [1, 2]:
                    for waves_per_eu in [0, 1, 2, 4]:
                        configs.append(
                            triton.Config(
                                {"BLOCK_N": BLOCK_N, "waves_per_eu": waves_per_eu},
                                num_warps=num_warps,
                                num_stages=num_stages,
                            )
                        )
        return configs
    return _get_split_concat_2d_jagged_multirow_configs()


def _get_bmm_configs() -> List[triton.Config]:
    configs = []
    for BLOCK_M in [64, 128]:
        for BLOCK_N in [64, 128, 256]:
            for BLOCK_K in [32, 64]:
                for num_stages in [3, 5]:
                    for num_warps in [4, 8]:
                        configs.append(
                            triton.Config(
                                {
                                    "BLOCK_M": BLOCK_M,
                                    "BLOCK_N": BLOCK_N,
                                    "BLOCK_K": BLOCK_K,
                                },
                                num_stages=num_stages,
                                num_warps=num_warps,
                            )
                        )
    return configs


@triton_autotune(
    configs=_get_bmm_configs(),
    key=["AUTOTUNE_MAX_SEQ_LEN", "N", "K", "ELEMENTWISE", "HAS_BIAS"],
)
@triton.jit
def jagged_dense_bmm_broadcast_add_kernel(
    seq_offsets,
    Jagged,
    Dense,
    Bias,
    Out,
    AUTOTUNE_MAX_SEQ_LEN,
    N,
    K,
    stride_jm,
    stride_db,
    stride_dk,
    stride_dn,
    stride_bias_b,
    stride_om,
    HAS_BIAS: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ELEMENTWISE: tl.constexpr,
):
    """
    Computing bmm Out = Jagged x Dense + Bias
    M is the jagged dimension
    Jagged has shape (sum_B(M_i), K), Dense has shape (B, K, N), Bias has shape (B, N), and Out has shape (sum_B(M_i), N)
    """

    off_n = tl.program_id(0)
    off_m = tl.program_id(1).to(tl.int64)
    off_b = tl.program_id(2)

    seq_start = tl.load(seq_offsets + off_b).to(tl.int64)
    seq_end = tl.load(seq_offsets + off_b + 1)
    seq_len = seq_end - seq_start
    start_m = off_m * BLOCK_M
    start_n = off_n * BLOCK_N
    if start_m >= seq_len:
        return

    Jagged += (seq_start + start_m) * stride_jm
    Dense += off_b.to(tl.int64) * stride_db
    Out += seq_start * stride_om

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    jg_ptrs = Jagged + offs_m[:, None] * stride_jm + offs_k[None, :]
    dn_ptrs = Dense + offs_k[:, None] * stride_dk + offs_n[None, :] * stride_dn

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        jg = tl.load(
            jg_ptrs,
            # pyre-fixme[16]: `int` has no attribute `__getitem__`.
            mask=(offs_m[:, None] < (seq_len - start_m)) & ((k + offs_k)[None, :] < K),
            other=0.0,
        )
        dn = tl.load(
            dn_ptrs,
            mask=((k + offs_k)[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        accumulator += tl.dot(jg, dn, allow_tf32=ALLOW_TF32)
        jg_ptrs += BLOCK_K
        dn_ptrs += BLOCK_K * stride_dk

    if HAS_BIAS:
        if ELEMENTWISE:
            Bias += (seq_start + start_m) * stride_bias_b
            bias_ptrs = Bias + offs_m[:, None] * stride_bias_b + offs_n[None, :]
            bias = tl.load(
                bias_ptrs,
                mask=(offs_m[:, None] < (seq_len - start_m)) & (offs_n[None, :] < N),
                other=0.0,
            )
            accumulator += bias.to(tl.float32)
        else:
            bias_ptrs = Bias + off_b.to(tl.int64) * stride_bias_b + offs_n
            bias = tl.load(bias_ptrs, mask=offs_n < N)
            accumulator += bias[None, :].to(tl.float32)

    out = accumulator.to(Out.dtype.element_ty)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = start_n + tl.arange(0, BLOCK_N)
    Out += start_m * stride_om
    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :]
    tl.store(
        out_ptrs,
        out,
        mask=(offs_m[:, None] < (seq_len - start_m)) & (offs_n[None, :] < N),
    )


def _get_bmm_reduce_sum_configs() -> List[triton.Config]:
    configs = []
    for BLOCK_M in [32, 64, 128]:
        for BLOCK_N in [64, 128]:
            for BLOCK_K in [32, 64, 128]:
                for num_stages in [1, 2, 3, 4]:
                    for num_warps in [4, 8]:
                        for GROUP_M in [4, 1]:
                            configs.append(
                                triton.Config(
                                    {
                                        "BLOCK_M": BLOCK_M,
                                        "BLOCK_N": BLOCK_N,
                                        "BLOCK_K": BLOCK_K,
                                        "GROUP_M": GROUP_M,
                                    },
                                    num_stages=num_stages,
                                    num_warps=num_warps,
                                )
                            )
    return configs


@triton_autotune(
    configs=_get_bmm_reduce_sum_configs(),
    key=["M", "N", "AUTOTUNE_MAX_SEQ_LEN"],
)
@triton.jit
def _jagged_jagged_bmm_reduce_sum(
    seq_offsets,
    JaggedA,
    JaggedB,
    Out,
    ReduceOut,
    M,
    N,
    AUTOTUNE_MAX_SEQ_LEN,
    stride_ak,
    stride_bk,
    stride_ob,
    stride_om,
    stride_on,
    stride_orb,
    stride_orn,
    REDUCE_JAGGEDB: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """
    Computing bmm Out = Jagged x Jagged
    K is the jagged dimension
    JaggedA has shape (sum_B(K_i), M), JaggedB has shape (sum_B(K_i), N), and Out has shape (B, M, N)

    Program IDs use an autotuned grouped tile order. GROUP_M=1 preserves the
    original tile assignment, while larger groups place tiles that share
    JaggedA rows closer together in launch order.
    """

    # Group tiles by off_m so nearby programs can reuse JaggedA through L2.
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid = pid_m * num_pid_n + pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    off_m = (first_pid_m + (pid % group_size_m)).to(tl.int64)
    off_n = (pid % num_pid_in_group) // group_size_m
    off_b = tl.program_id(2)

    seq_start = tl.load(seq_offsets + off_b).to(tl.int64)
    seq_end = tl.load(seq_offsets + off_b + 1)
    seq_len = seq_end - seq_start

    start_m = off_m * BLOCK_M
    start_n = off_n * BLOCK_N

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    Out += off_b.to(tl.int64) * stride_ob
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = start_n + tl.arange(0, BLOCK_N)
    Out += start_m * stride_om
    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    if REDUCE_JAGGEDB:
        out_reduce_ptrs = (
            ReduceOut + off_b.to(tl.int64) * stride_orb + offs_n * stride_orn
        )
        acc_reduce = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if seq_len == 0:
        out = accumulator.to(Out.dtype.element_ty)
        tl.store(
            out_ptrs,
            out,
            mask=(offs_m[:, None] < (M - start_m)) & (offs_n[None, :] < N),
        )
        if REDUCE_JAGGEDB:
            if off_m == 0:
                tl.store(
                    out_reduce_ptrs,  # pyre-ignore [61]
                    # pyrefly: ignore [unbound-name]
                    acc_reduce.to(ReduceOut.dtype.element_ty),
                    mask=(offs_n < N),
                )
        return

    JaggedA += seq_start * stride_ak
    JaggedB += seq_start * stride_bk
    offs_k = tl.arange(0, BLOCK_K)
    jg_a_ptrs = JaggedA + offs_k[None, :] * stride_ak + (start_m + offs_m)[:, None]
    jg_b_ptrs = JaggedB + offs_k[:, None] * stride_bk + offs_n[None, :]

    for k in range(0, seq_len, BLOCK_K):
        jg_a = tl.load(
            jg_a_ptrs,
            # pyre-fixme[16]: `int` has no attribute `__getitem__`.
            mask=(offs_m[:, None] < (M - start_m)) & ((k + offs_k)[None, :] < seq_len),
            other=0.0,
        )
        jg_b = tl.load(
            jg_b_ptrs,
            mask=(offs_n[None, :] < N) & ((k + offs_k)[:, None] < seq_len),
            other=0.0,
        )

        accumulator += tl.dot(jg_a, jg_b, allow_tf32=ALLOW_TF32)
        if REDUCE_JAGGEDB:
            if off_m == 0:
                # pyrefly: ignore [unbound-name]
                acc_reduce += tl.sum(jg_b.to(tl.float32), axis=0)

        jg_a_ptrs += BLOCK_K * stride_ak
        jg_b_ptrs += BLOCK_K * stride_bk

    out = accumulator.to(Out.dtype.element_ty)
    tl.store(
        out_ptrs,
        out,
        mask=(offs_m[:, None] < (M - start_m)) & (offs_n[None, :] < N),
    )
    if REDUCE_JAGGEDB:
        if off_m == 0:
            tl.store(
                out_reduce_ptrs,  # pyre-ignore [61]
                # pyrefly: ignore [unbound-name]
                acc_reduce.to(ReduceOut.dtype.element_ty),
                mask=(offs_n < N),
            )


def _get_bmm_reduce_sum_splitk_configs() -> List[triton.Config]:
    return [
        triton.Config(
            {
                "K_CHUNK": k_chunk,
                "BLOCK_M": block_m,
                "BLOCK_N": block_n,
                "BLOCK_K": 64,
            },
            num_warps=4,
            num_stages=3,
        )
        for k_chunk in (8192, 16384)
        for block_m, block_n in ((64, 64), (128, 128))
    ]


@triton_autotune(
    configs=_get_bmm_reduce_sum_splitk_configs(),
    key=["M", "N", "AUTOTUNE_MAX_SEQ_LEN", "AUTOTUNE_B", "REDUCE_JAGGEDB"],
    reset_to_zero=["Out", "ReduceOut"],
)
@triton.jit
def _jagged_jagged_bmm_reduce_sum_splitk(  # noqa: TR001
    seq_offsets,
    JaggedA,
    JaggedB,
    Out,
    ReduceOut,
    M,
    N,
    MAX_SEQ_LEN,
    AUTOTUNE_MAX_SEQ_LEN,
    AUTOTUNE_B,
    stride_ak,
    stride_bk,
    stride_ob,
    stride_om,
    stride_on,
    stride_orb,
    stride_orn,
    REDUCE_JAGGEDB: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    K_CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    off_m = tl.program_id(0).to(tl.int64)
    off_n = tl.program_id(1)
    off_z = tl.program_id(2)

    tiles_per_batch = tl.cdiv(MAX_SEQ_LEN, K_CHUNK)
    off_b = off_z // tiles_per_batch
    if off_b >= AUTOTUNE_B:
        return
    k_tile = off_z % tiles_per_batch
    k_start = (k_tile * K_CHUNK).to(tl.int64)

    seq_start = tl.load(seq_offsets + off_b).to(tl.int64)
    seq_end = tl.load(seq_offsets + off_b + 1)
    seq_len = seq_end - seq_start

    if k_start >= seq_len:
        return

    chunk_len = tl.minimum(seq_len - k_start, K_CHUNK)

    start_m = off_m * BLOCK_M
    start_n = off_n * BLOCK_N

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if REDUCE_JAGGEDB:
        acc_reduce = tl.zeros((BLOCK_N,), dtype=tl.float32)

    row0 = seq_start + k_start
    JaggedA += row0 * stride_ak
    JaggedB += row0 * stride_bk
    jg_a_ptrs = JaggedA + offs_k[None, :] * stride_ak + (start_m + offs_m)[:, None]
    jg_b_ptrs = JaggedB + offs_k[:, None] * stride_bk + offs_n[None, :]

    for k in range(0, chunk_len, BLOCK_K):
        jg_a = tl.load(
            jg_a_ptrs,
            mask=(offs_m[:, None] < (M - start_m))
            & ((k + offs_k)[None, :] < chunk_len),
            other=0.0,
        )
        jg_b = tl.load(
            jg_b_ptrs,
            mask=(offs_n[None, :] < N) & ((k + offs_k)[:, None] < chunk_len),
            other=0.0,
        )
        accumulator += tl.dot(jg_a, jg_b, allow_tf32=ALLOW_TF32)
        if REDUCE_JAGGEDB:
            if off_m == 0:
                # pyrefly: ignore [unbound-name]
                acc_reduce += tl.sum(jg_b.to(tl.float32), axis=0)
        jg_a_ptrs += BLOCK_K * stride_ak
        jg_b_ptrs += BLOCK_K * stride_bk

    Out += off_b.to(tl.int64) * stride_ob + start_m * stride_om
    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.atomic_add(
        out_ptrs,
        accumulator,
        mask=(offs_m[:, None] < (M - start_m)) & (offs_n[None, :] < N),
    )
    if REDUCE_JAGGEDB:
        if off_m == 0:
            out_reduce_ptrs = (
                ReduceOut + off_b.to(tl.int64) * stride_orb + offs_n * stride_orn
            )
            tl.atomic_add(
                out_reduce_ptrs,
                acc_reduce,  # pyre-ignore [61]
                mask=(offs_n < N),
            )


class _JaggedDenseBmmFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        seq_offsets: torch.Tensor,
        jagged: torch.Tensor,
        dense: torch.Tensor,
    ):
        jagged = switch_to_contiguous_if_needed(jagged)
        L, D = jagged.shape
        B, _, K = dense.shape
        bmm_out = torch.empty((L, K), dtype=jagged.dtype, device=jagged.device)

        grid = lambda meta: (  # noqa E731
            triton.cdiv(K, meta["BLOCK_N"]),
            triton.cdiv(max_seq_len, meta["BLOCK_M"]),
            B,
        )

        jagged_dense_bmm_broadcast_add_kernel[grid](
            seq_offsets=seq_offsets,
            Jagged=jagged,
            Dense=dense,
            Bias=0,
            Out=bmm_out,
            AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(max_seq_len),
            N=K,
            K=D,
            stride_jm=jagged.stride(0),
            stride_db=dense.stride(0),
            stride_dk=dense.stride(1),
            stride_dn=dense.stride(2),
            stride_bias_b=0,
            stride_om=bmm_out.stride(0),
            HAS_BIAS=False,
            ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
            ELEMENTWISE=False,
        )

        ctx.save_for_backward(seq_offsets, jagged, dense)
        ctx.B = B
        ctx.max_seq_len = max_seq_len
        ctx.K = K
        ctx.D = D
        return bmm_out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, d_bmm_out: torch.Tensor
    ) -> Tuple[None, None, torch.Tensor, torch.Tensor]:
        seq_offsets, jagged, dense = ctx.saved_tensors
        d_jagged = torch.empty_like(jagged)
        d_dense = torch.empty_like(dense)

        grid = lambda meta: (  # noqa E731
            triton.cdiv(ctx.D, meta["BLOCK_N"]),
            triton.cdiv(ctx.max_seq_len, meta["BLOCK_M"]),
            ctx.B,
        )
        jagged_dense_bmm_broadcast_add_kernel[grid](
            seq_offsets=seq_offsets,
            Jagged=d_bmm_out,
            Dense=dense,
            Bias=None,
            Out=d_jagged,
            AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(ctx.max_seq_len),
            N=ctx.D,
            K=ctx.K,
            stride_jm=d_bmm_out.stride(0),
            stride_db=dense.stride(0),
            stride_dk=dense.stride(2),
            stride_dn=dense.stride(1),
            stride_bias_b=0,
            stride_om=d_jagged.stride(0),
            HAS_BIAS=False,
            ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
            ELEMENTWISE=False,
        )

        grid = lambda meta: (  # noqa E731
            triton.cdiv(ctx.D, meta["BLOCK_M"]),
            triton.cdiv(ctx.K, meta["BLOCK_N"]),
            ctx.B,
        )
        _jagged_jagged_bmm_reduce_sum[grid](
            seq_offsets=seq_offsets,
            JaggedA=jagged,
            JaggedB=d_bmm_out,
            Out=d_dense,
            ReduceOut=None,
            M=ctx.D,
            N=ctx.K,
            AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(ctx.max_seq_len),
            stride_ak=jagged.stride(0),
            stride_bk=d_bmm_out.stride(0),
            stride_ob=d_dense.stride(0),
            stride_om=d_dense.stride(1),
            stride_on=d_dense.stride(2),
            stride_orb=0,
            stride_orn=0,
            REDUCE_JAGGEDB=False,
            ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        )

        return None, None, d_jagged, d_dense


def _get_jagged_dense_broadcast_add_configs() -> List[triton.Config]:
    configs = []
    for BLOCK_N in [16, 32, 64]:
        for num_stages in [1, 2]:
            for num_warps in [2, 4, 8]:
                configs.append(
                    triton.Config(
                        {
                            "BLOCK_N": BLOCK_N,
                        },
                        num_stages=num_stages,
                        num_warps=num_warps,
                    )
                )
    return configs


@triton_autotune(
    configs=_get_jagged_dense_broadcast_add_configs(),
    key=["AUTOTUNE_MAX_SEQ_LEN"],
)
@triton.jit
def jagged_dense_broadcast_add_kernel(
    seq_offsets,
    Jagged,
    Dense,
    Out,
    AUTOTUNE_MAX_SEQ_LEN,
    D,
    stride_jn,
    stride_db,
    stride_on,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """
    Computing Out = Jagged + Dense
    JaggedA has shape (sum_B(N_i), D), Dense has shape (B, D), and Out has shape (sum_B(N_i), D)
    """

    off_b = tl.program_id(0)
    off_n = tl.program_id(1)
    seq_start = tl.load(seq_offsets + off_b)
    seq_end = tl.load(seq_offsets + off_b + 1)
    seq_len = seq_end - seq_start
    start_n = off_n * BLOCK_N
    if start_n >= seq_len:
        return
    Jagged += seq_start * stride_jn
    Dense += off_b * stride_db
    Out += seq_start * stride_on
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    jagged_ptrs = Jagged + offs_n[:, None] * stride_jn + offs_d[None, :]
    dense_ptrs = Dense + offs_d
    out_ptrs = Out + offs_n[:, None] * stride_jn + offs_d[None, :]
    for d in range(0, D, BLOCK_D):
        jg = tl.load(
            jagged_ptrs,
            # pyre-fixme[16]: `int` has no attribute `__getitem__`.
            mask=(offs_n[:, None] < seq_len) & ((d + offs_d)[None, :] < D),
        )
        dn = tl.load(dense_ptrs, mask=d + offs_d < D)
        out = jg + dn[None, :]
        tl.store(
            out_ptrs,
            out,
            mask=(offs_n[:, None] < seq_len) & ((d + offs_d)[None, :] < D),
        )
        dense_ptrs += BLOCK_D
        jagged_ptrs += BLOCK_D
        out_ptrs += BLOCK_D


@triton.jit
def jagged_reduce_sum(
    seq_offsets,
    Jagged,
    Out,
    D,
    stride_jn,
    stride_ob,
    BLOCK_D: tl.constexpr,
):
    """
    Computing Out = Jagged + Dense
    JaggedA has shape (sum_B(N_i), D), Dense has shape (B, D), and Out has shape (sum_B(N_i), D)
    """
    off_b = tl.program_id(0)
    off_d = tl.program_id(1) * BLOCK_D
    seq_start = tl.load(seq_offsets + off_b)
    seq_end = tl.load(seq_offsets + off_b + 1)
    seq_len = seq_end - seq_start
    Jagged += seq_start * stride_jn
    Out += off_b * stride_ob
    offs_d = off_d + tl.arange(0, BLOCK_D)
    jagged_ptrs = Jagged + offs_d
    out_ptrs = Out + offs_d
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for _ in range(0, seq_len):
        jg = tl.load(
            jagged_ptrs,
            mask=offs_d < D,
        )
        accumulator += jg
        jagged_ptrs += stride_jn
    out = accumulator.to(Out.dtype.element_ty)
    tl.store(
        out_ptrs,
        out,
        mask=offs_d < D,
    )


class _JaggedDenseBroadcastAddFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        seq_offsets: torch.Tensor,
        jagged: torch.Tensor,
        dense: torch.Tensor,
    ):
        jagged = switch_to_contiguous_if_needed(jagged)
        dense = switch_to_contiguous_if_needed(dense)
        L, D = jagged.shape
        B, _ = dense.shape
        out = torch.empty_like(jagged)

        grid = lambda meta: (  # noqa E731
            B,
            triton.cdiv(max_seq_len, meta["BLOCK_N"]),
        )
        BLOCK_D = triton.next_power_of_2(D) if D < 64 else 64
        jagged_dense_broadcast_add_kernel[grid](
            seq_offsets=seq_offsets,
            Jagged=jagged,
            Dense=dense,
            Out=out,
            AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(max_seq_len),
            D=D,
            stride_jn=jagged.stride(0),
            stride_db=dense.stride(0),
            stride_on=out.stride(0),
            BLOCK_D=BLOCK_D,
        )

        ctx.save_for_backward(seq_offsets)
        ctx.max_seq_len = max_seq_len
        ctx.B = B
        ctx.D = D
        return out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, d_out: torch.Tensor
    ) -> Tuple[None, None, torch.Tensor, torch.Tensor]:
        seq_offsets = ctx.saved_tensors[0]
        d_dense = torch.empty((ctx.B, ctx.D), device=d_out.device, dtype=d_out.dtype)
        BLOCK_D = triton.next_power_of_2(ctx.D) if ctx.D < 64 else 64
        jagged_reduce_sum[(ctx.B, triton.cdiv(ctx.D, BLOCK_D))](
            seq_offsets=seq_offsets,
            Jagged=d_out,
            Out=d_dense,
            D=ctx.D,
            stride_jn=d_out.stride(0),
            stride_ob=d_dense.stride(0),
            # pyrefly: ignore [bad-argument-type]
            BLOCK_D=BLOCK_D,
        )
        return None, None, d_out, d_dense


def triton_jagged_dense_bmm_add_fwd(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
    bias: torch.Tensor,
    elementwise: bool = False,
) -> Tuple[torch.Tensor, int, int, int]:
    jagged = switch_to_contiguous_if_needed(jagged)
    bias = switch_to_contiguous_if_needed(bias)
    L, K = jagged.shape
    B, _, N = dense.shape
    out = torch.empty((L, N), dtype=jagged.dtype, device=jagged.device)

    grid = lambda meta: (  # noqa E731
        triton.cdiv(N, meta["BLOCK_N"]),
        triton.cdiv(max_seq_len, meta["BLOCK_M"]),
        B,
    )

    jagged_dense_bmm_broadcast_add_kernel[grid](
        seq_offsets=seq_offsets,
        Jagged=jagged,
        Dense=dense,
        Bias=bias,
        Out=out,
        AUTOTUNE_MAX_SEQ_LEN=fine_grained_autotune_max_seq_len(max_seq_len),
        N=N,
        K=K,
        stride_jm=jagged.stride(0),
        stride_db=dense.stride(0),
        stride_dk=dense.stride(1),
        stride_dn=dense.stride(2),
        stride_bias_b=bias.stride(0),
        stride_om=out.stride(0),
        HAS_BIAS=True,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        ELEMENTWISE=elementwise,
    )

    return out, B, K, N


def triton_jagged_dense_bmm_add_bwd_jagged(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    d_jagged: torch.Tensor,
    dense: torch.Tensor,
    d_out: torch.Tensor,
    K: int,
    B: int,
    N: int,
) -> torch.Tensor:
    grid = lambda meta: (  # noqa E731
        triton.cdiv(K, meta["BLOCK_N"]),
        triton.cdiv(max_seq_len, meta["BLOCK_M"]),
        B,
    )
    jagged_dense_bmm_broadcast_add_kernel[grid](
        seq_offsets=seq_offsets,
        Jagged=d_out,
        Dense=dense,
        Bias=None,
        Out=d_jagged,
        AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(max_seq_len),
        N=K,
        K=N,
        stride_jm=d_out.stride(0),
        stride_db=dense.stride(0),
        stride_dk=dense.stride(2),
        stride_dn=dense.stride(1),
        stride_bias_b=0,
        stride_om=d_jagged.stride(0),
        HAS_BIAS=False,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
        ELEMENTWISE=False,
    )

    return d_jagged


def _triton_jagged_dense_bmm_add_bwd_dense_bias_base(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    d_dense: torch.Tensor,
    B: int,
    K: int,
    N: int,
    d_out: torch.Tensor,
    elementwise: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_bias = torch.empty((B, N), device=d_out.device, dtype=d_out.dtype)

    grid = lambda meta: (  # noqa E731
        triton.cdiv(K, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
        B,
    )

    if elementwise:
        d_bias = d_out
        reduce_out = None
        stride_orb = 0
        stride_orn = 0
        reduce_jaggedb = False
    else:
        reduce_out = d_bias
        stride_orb = d_bias.stride(0)
        stride_orn = d_bias.stride(1)
        reduce_jaggedb = True

    _jagged_jagged_bmm_reduce_sum[grid](
        seq_offsets=seq_offsets,
        JaggedA=jagged,
        JaggedB=d_out,
        Out=d_dense,
        ReduceOut=reduce_out,
        M=K,
        N=N,
        AUTOTUNE_MAX_SEQ_LEN=autotune_max_seq_len(max_seq_len),
        stride_ak=jagged.stride(0),
        stride_bk=d_out.stride(0),
        stride_ob=d_dense.stride(0),
        stride_om=d_dense.stride(1),
        stride_on=d_dense.stride(2),
        stride_orb=stride_orb,
        stride_orn=stride_orn,
        REDUCE_JAGGEDB=reduce_jaggedb,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
    )

    return d_dense, d_bias


def _should_use_splitk_jagged_dense_bmm_bwd(
    max_seq_len: int,
    B: int,
) -> bool:
    # B200 benchmark crossover for split-K: max_seq_len / B >= 32K.
    return max_seq_len >= 32768 * B


def _triton_jagged_dense_bmm_add_bwd_dense_bias_splitk(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    d_dense: torch.Tensor,
    B: int,
    K: int,
    N: int,
    d_out: torch.Tensor,
    elementwise: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    autotune_max_len = autotune_max_seq_len(max_seq_len)
    out_f32 = torch.zeros((B, K, N), device=d_dense.device, dtype=torch.float32)
    bias_f32 = torch.zeros((B, N), device=d_out.device, dtype=torch.float32)
    reduce_jaggedb = not elementwise

    def grid(meta):
        return (
            triton.cdiv(K, meta["BLOCK_M"]),
            triton.cdiv(N, meta["BLOCK_N"]),
            B * triton.cdiv(max_seq_len, meta["K_CHUNK"]),
        )

    _jagged_jagged_bmm_reduce_sum_splitk[grid](
        seq_offsets=seq_offsets,
        JaggedA=jagged,
        JaggedB=d_out,
        Out=out_f32,
        ReduceOut=bias_f32,
        M=K,
        N=N,
        MAX_SEQ_LEN=max_seq_len,
        AUTOTUNE_MAX_SEQ_LEN=autotune_max_len,
        AUTOTUNE_B=B,
        stride_ak=jagged.stride(0),
        stride_bk=d_out.stride(0),
        stride_ob=out_f32.stride(0),
        stride_om=out_f32.stride(1),
        stride_on=out_f32.stride(2),
        stride_orb=bias_f32.stride(0),
        stride_orn=bias_f32.stride(1),
        REDUCE_JAGGEDB=reduce_jaggedb,
        ALLOW_TF32=torch.backends.cuda.matmul.allow_tf32,
    )

    d_dense.copy_(out_f32.to(d_dense.dtype))
    d_bias = d_out if elementwise else bias_f32.to(d_out.dtype)
    return d_dense, d_bias


def triton_jagged_dense_bmm_add_bwd_dense_bias(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    d_dense: torch.Tensor,
    B: int,
    K: int,
    N: int,
    d_out: torch.Tensor,
    elementwise: bool,
    use_splitk: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_splitk and _should_use_splitk_jagged_dense_bmm_bwd(max_seq_len, B):
        return _triton_jagged_dense_bmm_add_bwd_dense_bias_splitk(
            max_seq_len,
            seq_offsets,
            jagged,
            d_dense,
            B,
            K,
            N,
            d_out,
            elementwise,
        )
    return _triton_jagged_dense_bmm_add_bwd_dense_bias_base(
        max_seq_len,
        seq_offsets,
        jagged,
        d_dense,
        B,
        K,
        N,
        d_out,
        elementwise,
    )


def triton_jagged_dense_bmm_broadcast_add_bwd_djagged(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    d_out: torch.Tensor,
    dense: torch.Tensor,
    jagged: torch.Tensor,
) -> torch.Tensor:
    """Compute d_jagged = d_out @ dense[g].T for each group g.

    Thin public wrapper around the private backward kernel so callers can
    time or invoke d_jagged in isolation without running d_dense or d_bias.
    Argument naming follows the forward convention (D = feature dim, K = output dim).
    """
    G, D, K_out = dense.shape
    d_jag = torch.empty_like(jagged)
    # Internal convention: K=feature_dim(jagged), N=output_dim(forward)
    return triton_jagged_dense_bmm_add_bwd_jagged(
        max_seq_len, seq_offsets, d_jag, dense, d_out, K=D, B=G, N=K_out
    )


def triton_jagged_dense_bmm_broadcast_add_bwd_ddense_dbias(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    d_out: torch.Tensor,
    dense: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (d_dense, d_bias) for each group g.

    Thin public wrapper around the private backward kernel so callers can
    time or invoke d_dense + d_bias in isolation without running d_jagged.
    Returns (d_dense, d_bias) with the same shapes as the forward inputs.
    """
    G, D, K_out = dense.shape
    d_den = torch.empty_like(dense)
    return triton_jagged_dense_bmm_add_bwd_dense_bias(
        max_seq_len,
        seq_offsets,
        jagged,
        d_den,
        B=G,
        K=D,
        N=K_out,
        d_out=d_out,
        elementwise=False,
        use_splitk=get_use_splitk_jagged_dense_bmm_bwd(),
    )


@functools.lru_cache(maxsize=None)
def _blackwell_jagged_bmm() -> ModuleType | None:
    """The ONEFLOW_TLX_BLACKWELL_JAGGED_BMM kernels, or None where the module
    is not available."""
    try:
        from fbr.flash.triton import (  # @manual=//fbr/flash/triton:tlx_mxfp8_jagged_bmm_blackwell
            tlx_mxfp8_jagged_bmm_blackwell,
        )
    except ImportError:
        return None
    return tlx_mxfp8_jagged_bmm_blackwell


class _JaggedDenseBmmAddFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        seq_offsets: torch.Tensor,
        jagged: torch.Tensor,
        dense: torch.Tensor,
        bias: torch.Tensor,
        elementwise: bool = False,
    ):
        bw = _blackwell_jagged_bmm()
        ctx.blackwell = bw is not None and bw.enabled(jagged, elementwise)
        out = None
        if ctx.blackwell:
            jagged = switch_to_contiguous_if_needed(jagged)
            bias = switch_to_contiguous_if_needed(bias)
            B, K, N = dense.shape[0], jagged.shape[1], dense.shape[2]
            out = bw.forward(
                max_seq_len,
                fine_grained_autotune_max_seq_len(max_seq_len),
                seq_offsets,
                jagged,
                dense,
                bias,
            )
        if out is None:
            if get_cuda_jagged_dense_bmm_fwd():
                jagged = switch_to_contiguous_if_needed(jagged)
                bias = switch_to_contiguous_if_needed(bias)
                # Ensure bias has same dtype as jagged (required by CUDA kernel)
                bias = bias.to(jagged.dtype)
                # Ensure seq_offsets is int64 (required by CUDA kernel)
                seq_offsets = seq_offsets.to(torch.int64)
                _, K = jagged.shape
                B, _, N = dense.shape
                out = torch.ops.jagged_dense_bmm_broadcast_add.jagged_dense_bmm_broadcast_add_fwd(
                    max_seq_len, seq_offsets, jagged, dense, bias, elementwise
                )
            else:
                out, B, K, N = triton_jagged_dense_bmm_add_fwd(
                    max_seq_len, seq_offsets, jagged, dense, bias, elementwise
                )

        ctx.save_for_backward(seq_offsets, jagged, dense)
        ctx.B = B
        ctx.max_seq_len = max_seq_len
        ctx.K = K
        ctx.N = N
        ctx.elementwise = elementwise
        ctx.use_splitk_bwd = get_use_splitk_jagged_dense_bmm_bwd()
        return out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, d_out: torch.Tensor
    ) -> Tuple[None, None, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        seq_offsets, jagged, dense = ctx.saved_tensors
        if get_cuda_jagged_dense_bmm_bwd():
            d_jagged, d_dense, d_bias = (
                torch.ops.jagged_dense_bmm_broadcast_add.jagged_dense_bmm_broadcast_add_bwd(
                    ctx.max_seq_len,
                    d_out,
                    seq_offsets.to(torch.int64),
                    jagged,
                    dense,
                    ctx.elementwise,
                )
            )
            return None, None, d_jagged, d_dense, d_bias, None

        # The CUDA kernels need sm90 and the Blackwell kernels sm100, so the
        # Blackwell path only replaces the Triton kernels below.
        bw = _blackwell_jagged_bmm() if ctx.blackwell else None
        d_jagged = (
            bw.backward_jagged(seq_offsets, dense, d_out) if bw is not None else None
        )
        if d_jagged is None:
            d_jagged = triton_jagged_dense_bmm_add_bwd_jagged(
                ctx.max_seq_len,
                seq_offsets,
                torch.empty_like(jagged),
                dense,
                d_out,
                ctx.K,
                ctx.B,
                ctx.N,
            )
        dense_grads = (
            bw.backward_dense(
                ctx.max_seq_len,
                fine_grained_autotune_max_seq_len(ctx.max_seq_len),
                seq_offsets,
                jagged,
                d_out,
                ctx.B,
            )
            if bw is not None
            else None
        )
        if dense_grads is None:
            dense_grads = triton_jagged_dense_bmm_add_bwd_dense_bias(
                ctx.max_seq_len,
                seq_offsets,
                jagged,
                torch.empty_like(dense),
                ctx.B,
                ctx.K,
                ctx.N,
                d_out,
                ctx.elementwise,
                ctx.use_splitk_bwd,
            )
        d_dense, d_bias = dense_grads

        return None, None, d_jagged, d_dense, d_bias, None


@triton.jit
def concat_2D_jagged_w_prefix(
    OffsetsA,
    ValuesA,
    OffsetsB,
    ValuesB,
    DenseSize,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_dense_batch,
    stride_od,
    n_prefix_from_B,  # nonzero is not supported when IS_REPLACE=True
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_REPLACE: tl.constexpr,
):
    off_z = tl.program_id(1)
    off_n = tl.program_id(0)
    if IS_DENSE_A:
        seq_start_a = off_z * DenseSize
        seq_len_a = DenseSize
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b
    elif IS_DENSE_B:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = off_z * DenseSize
        seq_len_b = DenseSize
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b

    if IS_REPLACE:
        seq_len = seq_len_a
    else:
        seq_len = seq_len_a + seq_len_b
    if off_n >= seq_len:
        return

    offs_d = tl.arange(0, BLOCK_D)
    if IS_REPLACE:
        out_seq_start = seq_start_a + off_n
        out_seq_b_start = seq_len_a - seq_len_b
    else:
        out_seq_start = seq_start_a + seq_start_b + off_n
        out_seq_b_start = seq_len_a + n_prefix_from_B

    out_ptrs = Out + out_seq_start.to(tl.int64) * stride_od + offs_d
    d_mask = offs_d < D

    # Determine whether this position reads from A or B.
    # Using mask-based loads avoids a pointer phi node (ValuesA vs ValuesB),
    # which fails on AMD when the inductor applies tt.pointer_range asymmetrically.
    use_a = (off_n < out_seq_b_start) & (off_n >= n_prefix_from_B)

    # Compute A pointers and load
    off_a = off_n - n_prefix_from_B
    if IS_DENSE_A:
        in_a_ptrs = (
            ValuesA
            + off_a.to(tl.int64) * stride_ad
            + off_z.to(tl.int64) * stride_dense_batch
            + offs_d
        )
    else:
        in_a_ptrs = ValuesA + (off_a + seq_start_a).to(tl.int64) * stride_ad + offs_d
    v_a = tl.load(in_a_ptrs, mask=use_a & d_mask, other=0.0)

    # Compute B pointers and load
    off_b = off_n - out_seq_b_start + n_prefix_from_B
    off_b = tl.where(
        off_n < n_prefix_from_B, off_b + out_seq_b_start - n_prefix_from_B, off_b
    )
    if IS_DENSE_B:
        in_b_ptrs = (
            ValuesB
            + off_b.to(tl.int64) * stride_bd
            + off_z.to(tl.int64) * stride_dense_batch
            + offs_d
        )
    else:
        in_b_ptrs = ValuesB + (off_b + seq_start_b).to(tl.int64) * stride_bd + offs_d
    v_b = tl.load(in_b_ptrs, mask=~use_a & d_mask, other=0.0)

    # Exactly one of v_a, v_b is non-zero due to mutually exclusive masks
    v = v_a + v_b
    tl.store(out_ptrs, v, mask=d_mask)


@triton.jit
def concat_2D_jagged(
    OffsetsA,
    ValuesA,
    OffsetsB,
    ValuesB,
    DenseSize,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_dense_batch,
    stride_od,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_REPLACE: tl.constexpr,
):
    concat_2D_jagged_w_prefix(
        OffsetsA,
        ValuesA,
        OffsetsB,
        ValuesB,
        DenseSize,
        Out,
        D,
        stride_ad,
        stride_bd,
        stride_dense_batch,
        stride_od,
        0,
        IS_DENSE_A,
        IS_DENSE_B,
        BLOCK_D,
        IS_REPLACE,
    )


@triton.jit
def concat_2D_jagged_jagged_w_prefix(
    OffsetsA,
    ValuesA,
    OffsetsB,
    ValuesB,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_od,
    n_prefix_from_B,
    BLOCK_D: tl.constexpr,
):
    concat_2D_jagged_w_prefix(
        OffsetsA,
        ValuesA,
        OffsetsB,
        ValuesB,
        0,
        Out,
        D,
        stride_ad,
        stride_bd,
        0,
        stride_od,
        n_prefix_from_B,
        IS_DENSE_A=False,
        IS_DENSE_B=False,
        BLOCK_D=BLOCK_D,
        IS_REPLACE=False,
    )


@triton.jit
def split_2D_jagged_w_prefix(
    JaggedIn,
    DenseSize,
    OffsetsA,
    OffsetsB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_REPLACE: tl.constexpr,
):
    off_z = tl.program_id(1)
    off_n = tl.program_id(0)
    if IS_DENSE_A:
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_start_a = off_z * DenseSize
        seq_len_a = DenseSize
        seq_len_b = seq_end_b - seq_start_b
    elif IS_DENSE_B:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = off_z * DenseSize
        seq_len_b = DenseSize
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b
    if IS_REPLACE:
        seq_len = seq_len_a
    else:
        seq_len = seq_len_a + seq_len_b
    if off_n >= seq_len:
        return

    if IS_REPLACE:
        seq_start = seq_start_a
        out_seq_b_start = seq_len_a - seq_len_b
    else:
        seq_start = seq_start_a + seq_start_b
        out_seq_b_start = seq_len_a + n_prefix_to_B

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    in_ptrs = JaggedIn + (seq_start + off_n).to(tl.int64) * stride_id + offs_d
    v = tl.load(in_ptrs, mask=d_mask)

    # Determine whether this position writes to A or B.
    # Using mask-based stores avoids a pointer phi node (OutA vs OutB),
    # which fails on AMD when the inductor applies tt.pointer_range asymmetrically.
    use_a = (off_n < out_seq_b_start) & (off_n >= n_prefix_to_B)

    # Store to A
    off_a = off_n - n_prefix_to_B
    out_a_ptrs = OutA + (off_a + seq_start_a).to(tl.int64) * stride_ad + offs_d
    tl.store(out_a_ptrs, v, mask=use_a & d_mask)

    # Store to B
    off_b = off_n - out_seq_b_start + n_prefix_to_B
    off_b = tl.where(
        off_n < n_prefix_to_B, off_b + out_seq_b_start - n_prefix_to_B, off_b
    )
    out_b_ptrs = OutB + (off_b + seq_start_b).to(tl.int64) * stride_bd + offs_d
    tl.store(out_b_ptrs, v, mask=~use_a & d_mask)


@triton.jit
def split_2D_jagged(
    JaggedIn,
    DenseSize,
    OffsetsA,
    OffsetsB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_REPLACE: tl.constexpr,
):
    split_2D_jagged_w_prefix(
        JaggedIn,
        DenseSize,
        OffsetsA,
        OffsetsB,
        OutA,
        OutB,
        D,
        stride_id,
        stride_ad,
        stride_bd,
        0,
        IS_DENSE_A,
        IS_DENSE_B,
        BLOCK_D,
        IS_REPLACE,
    )


@triton.jit
def split_2D_jagged_jagged_w_prefix(
    JaggedIn,
    OffsetsA,
    OffsetsB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    BLOCK_D: tl.constexpr,
):
    split_2D_jagged_w_prefix(
        JaggedIn,
        0,
        OffsetsA,
        OffsetsB,
        OutA,
        OutB,
        D,
        stride_id,
        stride_ad,
        stride_bd,
        n_prefix_to_B,
        IS_DENSE_A=False,
        IS_DENSE_B=False,
        BLOCK_D=BLOCK_D,
        IS_REPLACE=False,
    )


def _triton_split_2D_jagged_internal(
    jagged_in: torch.Tensor,
    max_seq_len: int,
    B: int,
    offsets_a: Optional[torch.Tensor],
    offsets_b: Optional[torch.Tensor],
    out_a: torch.Tensor,
    out_b: torch.Tensor,
    D: int,
    dense_size: int,
    n_prefix: int,
    is_dense_a: bool,
    is_dense_b: bool,
    is_replace: bool,
    BLOCK_D: int,
    skip_left: bool = False,
) -> None:
    use_multirow = _should_use_multirow()
    if n_prefix != 0:
        if use_multirow:

            def grid(meta):
                return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

            split_2D_jagged_jagged_w_prefix_multirow[grid](
                JaggedIn=jagged_in,
                OffsetsA=offsets_a,
                OffsetsB=offsets_b,
                OutA=out_a,
                OutB=out_b,
                D=D,
                stride_id=jagged_in.stride(0),
                stride_ad=out_a.stride(0),
                stride_bd=out_b.stride(0),
                n_prefix_to_B=n_prefix,
                BLOCK_D=BLOCK_D,
                SKIP_LEFT=skip_left,
            )
        else:
            assert not skip_left, (
                "skip_left=True reached the single-row fallback, which has no "
                "SKIP_LEFT parameter and always stores seq_len_a rows into OutA. "
                "Callers must pass `skip_left and _should_use_multirow()`."
            )
            split_2D_jagged_jagged_w_prefix[(max_seq_len, B)](
                JaggedIn=jagged_in,
                OffsetsA=offsets_a,
                OffsetsB=offsets_b,
                OutA=out_a,
                OutB=out_b,
                D=D,
                stride_id=jagged_in.stride(0),
                stride_ad=out_a.stride(0),
                stride_bd=out_b.stride(0),
                n_prefix_to_B=n_prefix,
                BLOCK_D=BLOCK_D,  # pyre-ignore[6]
            )
    else:
        if use_multirow:

            def grid(meta):
                return (triton.cdiv(max_seq_len, meta["BLOCK_N"]), B)

            split_2D_jagged_multirow[grid](
                JaggedIn=jagged_in,
                DenseSize=dense_size,
                OffsetsA=offsets_a,
                OffsetsB=offsets_b,
                OutA=out_a,
                OutB=out_b,
                D=D,
                stride_id=jagged_in.stride(0),
                stride_ad=out_a.stride(0),
                stride_bd=out_b.stride(0),
                IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
                IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
                BLOCK_D=BLOCK_D,  # pyre-ignore[6]
                IS_REPLACE=is_replace,  # pyre-ignore[6]
                SKIP_LEFT=skip_left,  # pyre-ignore[6]
            )
        else:
            assert not skip_left, (
                "skip_left=True reached the single-row fallback, which has no "
                "SKIP_LEFT parameter and always stores seq_len_a rows into OutA. "
                "Callers must pass `skip_left and _should_use_multirow()`."
            )
            split_2D_jagged[(max_seq_len, B)](
                JaggedIn=jagged_in,
                DenseSize=dense_size,
                OffsetsA=offsets_a,
                OffsetsB=offsets_b,
                OutA=out_a,
                OutB=out_b,
                D=D,
                stride_id=jagged_in.stride(0),
                stride_ad=out_a.stride(0),
                stride_bd=out_b.stride(0),
                IS_DENSE_A=is_dense_a,  # pyre-ignore[6]
                IS_DENSE_B=is_dense_b,  # pyre-ignore[6]
                BLOCK_D=BLOCK_D,  # pyre-ignore[6]
                IS_REPLACE=is_replace,  # pyre-ignore[6]
            )


class _Concat2DJaggedFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        values_a: torch.Tensor,
        values_b: torch.Tensor,
        offsets_a: Optional[torch.Tensor] = None,
        offsets_b: Optional[torch.Tensor] = None,
        is_replace: bool = False,
        n_prefix_from_right: int = 0,
    ):
        values_a = switch_to_contiguous_if_needed(values_a)
        values_b = switch_to_contiguous_if_needed(values_b)
        is_dense_a = offsets_a is None
        is_dense_b = offsets_b is None
        dense_size: int = 0
        if is_dense_a:
            assert offsets_b is not None
            B, dense_size, D = values_a.shape
            seq_len_a = dense_size * B
            seq_len_b, _ = values_b.shape
            device = values_b.device
            dtype = values_b.dtype
            stride_dense_batch = values_a.stride(0)
        elif is_dense_b:
            assert offsets_a is not None
            B, dense_size, D = values_b.shape
            seq_len_a, _ = values_a.shape
            seq_len_b = dense_size * B
            device = values_a.device
            dtype = values_a.dtype
            stride_dense_batch = values_b.stride(0)
        else:
            assert offsets_a is not None and offsets_b is not None
            B = offsets_a.shape[0] - 1
            seq_len_a, D = values_a.shape
            seq_len_b, _ = values_b.shape
            device = values_a.device
            dtype = values_a.dtype
            stride_dense_batch = 0

        BLOCK_D = triton.next_power_of_2(D)
        if is_replace:
            values_out = torch.empty_like(values_a)
        else:
            values_out = torch.empty(
                (seq_len_a + seq_len_b, D), device=device, dtype=dtype
            )
        use_lb = _should_use_split_concat_2d_jagged_lb(
            values_a, offsets_a, offsets_b, n_prefix_from_right
        )
        if use_lb:
            assert offsets_a is not None and offsets_b is not None
            triton_concat_2D_jagged_jagged_lb_fwd(
                values_a=values_a,
                values_b=values_b,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                values_out=values_out,
                is_replace=is_replace,
            )
        else:
            _triton_concat_2D_jagged_internal(
                values_a=values_a,
                values_b=values_b,
                values_out=values_out,
                max_seq_len=max_seq_len,
                B=B,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                D=D,
                dense_size=dense_size,
                stride_dense_batch=stride_dense_batch,
                n_prefix=n_prefix_from_right,
                is_dense_a=is_dense_a,
                is_dense_b=is_dense_b,
                is_replace=is_replace,
                BLOCK_D=BLOCK_D,
            )
        ctx.use_lb = use_lb
        ctx.save_for_backward(offsets_a, offsets_b)
        ctx.max_seq_len = max_seq_len
        ctx.seq_len_a = seq_len_a
        ctx.seq_len_b = seq_len_b
        ctx.is_dense_a = is_dense_a
        ctx.is_dense_b = is_dense_b
        ctx.dense_size = dense_size
        ctx.is_replace = is_replace
        ctx.n_prefix_from_right = n_prefix_from_right
        return values_out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, d_out: torch.Tensor
    ) -> Tuple[None, torch.Tensor, torch.Tensor, None, None, None, None]:
        offsets_a, offsets_b = ctx.saved_tensors
        is_dense_a, is_dense_b, is_replace = (
            ctx.is_dense_a,
            ctx.is_dense_b,
            ctx.is_replace,
        )
        dense_size = ctx.dense_size
        if is_dense_a:
            B = offsets_b.shape[0] - 1
        else:
            B = offsets_a.shape[0] - 1
        _, D = d_out.shape
        BLOCK_D = triton.next_power_of_2(D)
        # The LB backward writes every row of both gradients, so it skips the
        # zero fill of values_a.
        alloc_a = torch.empty if ctx.use_lb else torch.zeros
        values_a = alloc_a((ctx.seq_len_a, D), device=d_out.device, dtype=d_out.dtype)
        values_b = torch.empty(
            (ctx.seq_len_b, D), device=d_out.device, dtype=d_out.dtype
        )
        if ctx.use_lb:
            triton_concat_2D_jagged_jagged_lb_bwd(
                d_out=d_out,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                d_values_a=values_a,
                d_values_b=values_b,
                is_replace=is_replace,
            )
        else:
            _triton_split_2D_jagged_internal(
                jagged_in=d_out,
                max_seq_len=ctx.max_seq_len,
                B=B,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                out_a=values_a,
                out_b=values_b,
                D=D,
                dense_size=dense_size,
                n_prefix=ctx.n_prefix_from_right,
                is_dense_a=is_dense_a,
                is_dense_b=is_dense_b,
                is_replace=is_replace,
                BLOCK_D=BLOCK_D,
            )

        if is_dense_a:
            values_a = values_a.reshape((B, dense_size, D))
        elif is_dense_b:
            values_b = values_b.reshape((B, dense_size, D))
        return None, values_a, values_b, None, None, None, None


class _HelionConcat2DJaggedFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        max_seq_len: int,
        values_a: torch.Tensor,
        values_b: torch.Tensor,
        offsets_a: Optional[torch.Tensor] = None,
        offsets_b: Optional[torch.Tensor] = None,
    ):
        values_a = switch_to_contiguous_if_needed(values_a)
        values_b = switch_to_contiguous_if_needed(values_b)

        assert offsets_a is not None and offsets_b is not None
        B = offsets_a.shape[0] - 1
        seq_len_a, D = values_a.shape
        seq_len_b, _ = values_b.shape
        device = values_a.device
        dtype = values_a.dtype

        BLOCK_D = triton.next_power_of_2(D)
        values_out = torch.empty((seq_len_a + seq_len_b, D), device=device, dtype=dtype)
        _triton_concat_2D_jagged_internal(
            values_a=values_a,
            values_b=values_b,
            values_out=values_out,
            max_seq_len=max_seq_len,
            B=B,
            offsets_a=offsets_a,
            offsets_b=offsets_b,
            D=D,
            dense_size=0,
            stride_dense_batch=0,
            n_prefix=0,
            is_dense_a=False,
            is_dense_b=False,
            is_replace=False,
            BLOCK_D=BLOCK_D,
        )
        ctx.save_for_backward(offsets_a, offsets_b)
        ctx.max_seq_len = max_seq_len
        ctx.seq_len_a = seq_len_a
        ctx.seq_len_b = seq_len_b
        return values_out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, d_out: torch.Tensor
    ) -> Tuple[None, torch.Tensor, torch.Tensor, None, None, None, None]:
        offsets_a, offsets_b = ctx.saved_tensors
        d_out = switch_to_contiguous_if_needed(d_out)
        values_a, values_b = _helion_split_2D_jagged_impl(
            values=d_out,
            max_seq_len=ctx.max_seq_len,
            offsets_a=offsets_a,
            offsets_b=offsets_b,
            dense_size=0,
            total_len_a=ctx.seq_len_a,
            total_len_b=ctx.seq_len_b,
            skip_left=False,
        )

        return None, values_a, values_b, None, None, None, None


class _Split2DJaggedFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        values: torch.Tensor,
        max_seq_len: int,
        offsets_a: Optional[torch.Tensor] = None,
        offsets_b: Optional[torch.Tensor] = None,
        dense_size: int = 0,
        n_prefix_to_right: int = 0,
        seq_len_a: Optional[int] = None,
        seq_len_b: Optional[int] = None,
        total_seq_len: Optional[int] = None,
        skip_left: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        values = switch_to_contiguous_if_needed(values)
        is_dense_a: bool = offsets_a is None
        is_dense_b: bool = offsets_b is None
        assert not (skip_left and is_dense_a), (
            "skip_left is not supported for a dense left output: the returned "
            "0-row buffer cannot carry the (B, dense_size, D) shape that a dense "
            "left output promises. Pass offsets_a, or leave skip_left False."
        )
        # Decide before the dense branches below replace a None offsets.
        use_lb = _should_use_split_concat_2d_jagged_lb(
            values, offsets_a, offsets_b, n_prefix_to_right
        )
        if is_dense_a:
            L, _ = values.shape
            assert offsets_b is not None
            B = offsets_b.shape[0] - 1
            seq_len_a = dense_size * B
            seq_len_b = L - seq_len_a
            offsets_a = offsets_b.new_empty(0)
        elif is_dense_b:
            L, _ = values.shape
            assert offsets_a is not None
            B = offsets_a.shape[0] - 1
            seq_len_b = dense_size * B
            seq_len_a = L - seq_len_b
            offsets_b = offsets_a.new_empty(0)
        else:
            assert offsets_a is not None and offsets_b is not None
            B = offsets_a.shape[0] - 1

            # Select the last offset item using torch.index_select instead of
            # "int(offsets_a[-1].item())" so that it won't cause "Cannot cast
            # FakeTensor to python number" error for AOTI.
            if torch.compiler.is_compiling():
                offsets_b_last_idx = torch.tensor(offsets_b.size(0) - 1).to(
                    offsets_b.device, non_blocking=True
                )
                if seq_len_b is None:
                    # pyrefly: ignore [bad-assignment]
                    seq_len_b = offsets_b.index_select(dim=0, index=offsets_b_last_idx)
                if seq_len_a is None and total_seq_len is None:
                    offsets_a_last_idx = torch.tensor(offsets_a.size(0) - 1).to(
                        offsets_a.device, non_blocking=True
                    )
                    # pyrefly: ignore [bad-assignment]
                    seq_len_a = offsets_a.index_select(dim=0, index=offsets_a_last_idx)
            else:
                if seq_len_b is None:
                    seq_len_b = int(offsets_b[-1].item())
                if seq_len_a is None and total_seq_len is None:
                    seq_len_a = int(offsets_a[-1].item())
        _, D = values.shape
        BLOCK_D = triton.next_power_of_2(D)
        # pyre-ignore[6] Incompatible parameter type
        values_b = torch.empty((seq_len_b, D), device=values.device, dtype=values.dtype)
        if seq_len_a is None:
            # Derive seq_len_a from total_seq_len and values_b.size(0).
            # values_b.size(0) is a SymInt (from the torch.empty above),
            # so this is SymInt arithmetic — no new unbacked SymInt.
            assert total_seq_len is not None
            seq_len_a = total_seq_len - values_b.size(0)
        if isinstance(seq_len_a, int) and isinstance(seq_len_b, int):
            # The backward sizes the input gradient from values.size(0), so the
            # two parts must cover every input row.
            assert values.size(0) == seq_len_a + seq_len_b, (
                f"values has {values.size(0)} rows, but the split covers "
                f"{seq_len_a} + {seq_len_b}"
            )
        # pyre-ignore[6] Incompatible parameter type
        if skip_left and (use_lb or _should_use_multirow()):
            # Every multirow kernel guards its OutA use behind `if not SKIP_LEFT`,
            # and the LB kernel writes no A rows for a 0-row buffer, so it is
            # never dereferenced: skip the allocation entirely.
            values_a = torch.empty((0, D), device=values.device, dtype=values.dtype)
        else:
            # skip_left without multirow still needs the full buffer: the single-row
            # fallbacks take no SKIP_LEFT parameter and always store seq_len_a rows.
            values_a = torch.empty(
                (seq_len_a, D), device=values.device, dtype=values.dtype
            )
        if use_lb:
            triton_split_2D_jagged_jagged_lb_fwd(
                values=values,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                values_a=values_a,
                values_b=values_b,
            )
        else:
            _triton_split_2D_jagged_internal(
                jagged_in=values,
                max_seq_len=max_seq_len,
                B=B,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                out_a=values_a,
                out_b=values_b,
                D=D,
                dense_size=dense_size,
                n_prefix=n_prefix_to_right,
                is_dense_a=is_dense_a,
                is_dense_b=is_dense_b,
                is_replace=False,
                BLOCK_D=BLOCK_D,
                skip_left=skip_left and _should_use_multirow(),
            )
        if skip_left and not use_lb and not _should_use_multirow():
            # The fallback wrote the full left output; drop it so the returned
            # shape does not depend on which kernel was dispatched.
            values_a = torch.empty((0, D), device=values.device, dtype=values.dtype)
        if not skip_left and is_dense_a:
            values_a = values_a.reshape(B, dense_size, D)
        if is_dense_b:
            values_b = values_b.reshape(B, dense_size, D)
        ctx.save_for_backward(offsets_a, offsets_b)
        ctx.max_seq_len = max_seq_len
        # From a shape: stays an int even when seq_len_a/b are device tensors.
        ctx.num_rows = values.size(0)
        ctx.is_dense_a = is_dense_a
        ctx.is_dense_b = is_dense_b
        ctx.dense_size = dense_size
        ctx.B = B
        ctx.D = D
        ctx.n_prefix_to_right = n_prefix_to_right
        ctx.skip_left = skip_left
        ctx.use_lb = use_lb
        return values_a, values_b

    @staticmethod
    def backward(
        ctx, *d_values
    ) -> Tuple[torch.Tensor, None, None, None, None, None, None, None, None, None]:
        offsets_a, offsets_b = ctx.saved_tensors
        is_dense_a, is_dense_b = ctx.is_dense_a, ctx.is_dense_b
        values_a, values_b = d_values
        BLOCK_D = triton.next_power_of_2(ctx.D)
        skip_left = getattr(ctx, "skip_left", False)
        # Every concat path below writes all of dvalues: the multirow kernel stores
        # zeros over the left region under SKIP_LEFT, and the single-row fallback
        # gets a real zero buffer as ValuesA. So an uninitialized buffer is fine.
        dvalues = torch.empty(
            (ctx.num_rows, ctx.D),
            device=values_a.device if values_a.numel() > 0 else values_b.device,
            dtype=values_b.dtype,
        )
        if getattr(ctx, "use_lb", False):
            # The LB kernel writes every row of dvalues; with skip_left it stores
            # zeros over the left region without reading values_a.
            triton_split_2D_jagged_jagged_lb_bwd(
                d_values_a=values_a,
                d_values_b=values_b,
                offsets_a=offsets_a,
                offsets_b=offsets_b,
                d_values=dvalues,
                skip_left=skip_left,
            )
            return dvalues, None, None, None, None, None, None, None, None, None
        if skip_left and not _should_use_multirow() and values_a.numel() == 0:
            # The fallback concat really loads the left region; give it real zeros.
            concat_values_a = torch.zeros(
                (ctx.num_rows - values_b.numel() // ctx.D, ctx.D),
                device=values_b.device,
                dtype=values_b.dtype,
            )
        else:
            concat_values_a = values_a

        if is_dense_a:
            stride_dense_batch = (
                concat_values_a.stride(0) if concat_values_a.numel() > 0 else 0
            )
        elif is_dense_b:
            stride_dense_batch = values_b.stride(0)
        else:
            stride_dense_batch = 0
        _triton_concat_2D_jagged_internal(
            values_a=concat_values_a,
            values_b=values_b,
            values_out=dvalues,
            max_seq_len=ctx.max_seq_len,
            B=ctx.B,
            offsets_a=offsets_a,
            offsets_b=offsets_b,
            D=ctx.D,
            dense_size=ctx.dense_size,
            stride_dense_batch=stride_dense_batch,
            n_prefix=ctx.n_prefix_to_right,
            is_dense_a=is_dense_a,
            is_dense_b=is_dense_b,
            is_replace=False,
            BLOCK_D=BLOCK_D,
            skip_left=skip_left and _should_use_multirow(),
        )

        return dvalues, None, None, None, None, None, None, None, None, None


@torch.jit.unused
@torch.fx.wrap
def triton_jagged_dense_bmm_add(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
    bias: torch.Tensor,
    elementwise: bool = False,
) -> torch.Tensor:
    """
    Computing bmm Out = Jagged x Dense + Bias
    M is the jagged dimension
    Jagged has shape (sum_B(M_i), K), Dense has shape (B, K, N), Bias has shape (B, N) or (sum_B(M_i), N) depending on Elementwise, and Out has shape (sum_B(M_i), N)
    """
    return _JaggedDenseBmmAddFunction.apply(
        max_seq_len, seq_offsets, jagged, dense, bias, elementwise
    )


@torch.fx.wrap
def triton_concat_2D_jagged(
    max_seq_len: int,
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: Optional[torch.Tensor] = None,
    offsets_b: Optional[torch.Tensor] = None,
    is_replace: bool = False,
    n_prefix_from_right: int = 0,
) -> torch.Tensor:
    return _Concat2DJaggedFunction.apply(
        max_seq_len,
        values_a,
        values_b,
        offsets_a,
        offsets_b,
        is_replace,
        n_prefix_from_right,
    )


@torch.fx.wrap
def triton_concat_2D_jagged_jagged(
    max_seq_len_left: int,
    offsets_left: torch.Tensor,
    values_left: torch.Tensor,
    max_seq_len_right: int,
    offsets_right: torch.Tensor,
    values_right: torch.Tensor,
    is_replace: bool,
    n_prefix_from_right: int,
) -> torch.Tensor:
    return triton_concat_2D_jagged(
        max_seq_len=max_seq_len_left + max_seq_len_right,
        values_a=values_left,
        values_b=values_right,
        offsets_a=offsets_left,
        offsets_b=offsets_right,
        is_replace=is_replace,
        n_prefix_from_right=n_prefix_from_right,
    )


@torch.fx.wrap
def helion_concat_2D_jagged(
    max_seq_len: int,
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: Optional[torch.Tensor] = None,
    offsets_b: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _HelionConcat2DJaggedFunction.apply(
        max_seq_len,
        values_a,
        values_b,
        offsets_a,
        offsets_b,
    )


@torch.fx.wrap
def triton_concat_2D_dense_jagged(
    jagged_max_seq_len: int,
    jagged_offsets: torch.Tensor,
    jagged_values: torch.Tensor,
    dense_values: torch.Tensor,
) -> torch.Tensor:
    B, dense_size, D = dense_values.size()
    max_seq_len = jagged_max_seq_len + dense_size
    return triton_concat_2D_jagged(
        max_seq_len=max_seq_len,
        values_a=dense_values,
        values_b=jagged_values,
        offsets_a=None,
        offsets_b=jagged_offsets,
    )


def triton_jagged_dense_bmm(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
) -> torch.Tensor:
    return _JaggedDenseBmmFunction.apply(max_seq_len, seq_offsets, jagged, dense)


@torch.jit.unused
def triton_split_2D_jagged(
    values: torch.Tensor,
    max_seq_len: int,
    offsets_a: Optional[torch.Tensor] = None,
    offsets_b: Optional[torch.Tensor] = None,
    dense_size: int = 0,
    n_prefix_to_right: int = 0,
    seq_len_a: Optional[int] = None,
    seq_len_b: Optional[int] = None,
    total_seq_len: Optional[int] = None,
    skip_left: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _Split2DJaggedFunction.apply(
        values,
        max_seq_len,
        offsets_a,
        offsets_b,
        dense_size,
        n_prefix_to_right,
        seq_len_a,
        seq_len_b,
        total_seq_len,
        skip_left,
    )


@torch.jit.unused
def helion_split_2D_jagged(
    values: torch.Tensor,
    max_seq_len: int,
    offsets_a: Optional[torch.Tensor] = None,
    offsets_b: Optional[torch.Tensor] = None,
    dense_size: int = 0,
    skip_left: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _HelionSplit2DJaggedFunction.apply(
        values,
        max_seq_len,
        offsets_a,
        offsets_b,
        dense_size,
        skip_left,
    )


@triton.jit
def concat_2D_jagged_w_prefix_multirow(
    OffsetsA,
    ValuesA,
    OffsetsB,
    ValuesB,
    DenseSize,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_dense_batch,
    stride_od,
    n_prefix_from_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_REPLACE: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    off_z = tl.program_id(1)
    off_block_n = tl.program_id(0)

    if IS_DENSE_A:
        seq_start_a = off_z * DenseSize
        seq_len_a = DenseSize
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b
    elif IS_DENSE_B:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = off_z * DenseSize
        seq_len_b = DenseSize
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b

    if IS_REPLACE:
        seq_len = seq_len_a
        out_seq_start = seq_start_a
        out_seq_b_start = seq_len_a - seq_len_b
    else:
        seq_len = seq_len_a + seq_len_b
        out_seq_start = seq_start_a + seq_start_b
        out_seq_b_start = seq_len_a + n_prefix_from_B

    start_n = off_block_n * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    if start_n >= seq_len:
        return
    valid_mask = offs_n < seq_len

    out_ptrs = (
        Out
        + (out_seq_start + offs_n[:, None]).to(tl.int64) * stride_od
        + offs_d[None, :]
    )

    to_a_mask = (offs_n < out_seq_b_start) & (offs_n >= n_prefix_from_B) & valid_mask
    to_b_mask = ~to_a_mask & valid_mask

    if not SKIP_LEFT:
        off_a = offs_n - n_prefix_from_B
        if IS_DENSE_A:
            in_a_ptrs = (
                ValuesA
                + off_a[:, None].to(tl.int64) * stride_ad
                + off_z.to(tl.int64) * stride_dense_batch
                + offs_d[None, :]
            )
        else:
            in_a_ptrs = (
                ValuesA
                + (off_a[:, None] + seq_start_a).to(tl.int64) * stride_ad
                + offs_d[None, :]
            )

        v_a = tl.load(
            in_a_ptrs, mask=to_a_mask[:, None] & (offs_d[None, :] < D), other=0.0
        )
    else:
        # ValuesA is a 0-row placeholder, but Out spans both halves and the caller
        # still has to end up with a defined left region. These blocks are launched
        # either way, so zero-filling here replaces a caller-side memset over the
        # whole buffer with stores the grid was already going to pay for.
        v_a = tl.zeros([BLOCK_N, BLOCK_D], dtype=Out.dtype.element_ty)
    tl.store(out_ptrs, v_a, mask=to_a_mask[:, None] & (offs_d[None, :] < D))

    prefix_mask = offs_n < n_prefix_from_B

    off_b = tl.where(prefix_mask, offs_n, offs_n - out_seq_b_start + n_prefix_from_B)
    if IS_DENSE_B:
        in_b_ptrs = (
            ValuesB
            + off_b[:, None].to(tl.int64) * stride_bd
            + off_z.to(tl.int64) * stride_dense_batch
            + offs_d[None, :]
        )
    else:
        in_b_ptrs = (
            ValuesB
            + (off_b[:, None] + seq_start_b).to(tl.int64) * stride_bd
            + offs_d[None, :]
        )

    v_b = tl.load(in_b_ptrs, mask=to_b_mask[:, None] & (offs_d[None, :] < D), other=0.0)
    tl.store(out_ptrs, v_b, mask=to_b_mask[:, None] & (offs_d[None, :] < D))


@triton_autotune(
    configs=_get_split_concat_2d_jagged_multirow_configs_wrapper(),
    key=["BLOCK_D"],
)
@triton.jit
def concat_2D_jagged_multirow(
    OffsetsA,
    ValuesA,
    OffsetsB,
    ValuesB,
    DenseSize,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_dense_batch,
    stride_od,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_REPLACE: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    concat_2D_jagged_w_prefix_multirow(
        OffsetsA,
        ValuesA,
        OffsetsB,
        ValuesB,
        DenseSize,
        Out,
        D,
        stride_ad,
        stride_bd,
        stride_dense_batch,
        stride_od,
        0,
        IS_DENSE_A,
        IS_DENSE_B,
        BLOCK_D,
        BLOCK_N,
        IS_REPLACE,
        SKIP_LEFT,
    )


@triton_autotune(
    configs=_get_split_concat_2d_jagged_multirow_configs(),
    key=["BLOCK_D"],
)
@triton.jit
def concat_2D_jagged_jagged_w_prefix_multirow(
    OffsetsA,
    ValuesA,
    OffsetsB,
    ValuesB,
    Out,
    D,
    stride_ad,
    stride_bd,
    stride_od,
    n_prefix_from_B,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    concat_2D_jagged_w_prefix_multirow(
        OffsetsA,
        ValuesA,
        OffsetsB,
        ValuesB,
        0,
        Out,
        D,
        stride_ad,
        stride_bd,
        0,
        stride_od,
        n_prefix_from_B,
        IS_DENSE_A=False,
        IS_DENSE_B=False,
        BLOCK_D=BLOCK_D,
        BLOCK_N=BLOCK_N,
        IS_REPLACE=False,
        SKIP_LEFT=SKIP_LEFT,
    )


@triton.jit
def split_2D_jagged_w_prefix_multirow(
    JaggedIn,
    DenseSize,
    OffsetsA,
    OffsetsB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_REPLACE: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    off_z = tl.program_id(1)
    off_block_n = tl.program_id(0)

    if IS_DENSE_A:
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_start_a = off_z * DenseSize
        seq_len_a = DenseSize
        seq_len_b = seq_end_b - seq_start_b
    elif IS_DENSE_B:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = off_z * DenseSize
        seq_len_b = DenseSize
    else:
        seq_start_a = tl.load(OffsetsA + off_z)
        seq_end_a = tl.load(OffsetsA + off_z + 1)
        seq_len_a = seq_end_a - seq_start_a
        seq_start_b = tl.load(OffsetsB + off_z)
        seq_end_b = tl.load(OffsetsB + off_z + 1)
        seq_len_b = seq_end_b - seq_start_b

    if IS_REPLACE:
        seq_len = seq_len_a
    else:
        seq_len = seq_len_a + seq_len_b

    if IS_REPLACE:
        seq_start = seq_start_a
        out_seq_b_start = seq_len_a - seq_len_b
    else:
        seq_start = seq_start_a + seq_start_b
        out_seq_b_start = seq_len_a + n_prefix_to_B

    start_n = off_block_n * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    if start_n >= seq_len:
        return
    valid_mask = offs_n < seq_len

    in_ptrs = (
        JaggedIn
        + (seq_start + offs_n[:, None]).to(tl.int64) * stride_id
        + offs_d[None, :]
    )

    v = tl.load(in_ptrs, mask=valid_mask[:, None] & (offs_d[None, :] < D), other=0.0)

    to_a_mask = (offs_n < out_seq_b_start) & (offs_n >= n_prefix_to_B) & valid_mask
    to_b_mask = ~to_a_mask & valid_mask

    if not SKIP_LEFT:
        off_a = offs_n - n_prefix_to_B
        out_a_ptrs = (
            OutA
            + (off_a[:, None] + seq_start_a).to(tl.int64) * stride_ad
            + offs_d[None, :]
        )
        tl.store(out_a_ptrs, v, mask=to_a_mask[:, None] & (offs_d[None, :] < D))

    prefix_mask = offs_n < n_prefix_to_B

    off_b = tl.where(prefix_mask, offs_n, offs_n - out_seq_b_start + n_prefix_to_B)
    out_b_ptrs = (
        OutB + (off_b[:, None] + seq_start_b).to(tl.int64) * stride_bd + offs_d[None, :]
    )
    tl.store(out_b_ptrs, v, mask=to_b_mask[:, None] & (offs_d[None, :] < D))


@triton_autotune(
    configs=_get_split_concat_2d_jagged_multirow_configs_wrapper(),
    key=["BLOCK_D"],
)
@triton.jit
def split_2D_jagged_multirow(
    JaggedIn,
    DenseSize,
    OffsetsA,
    OffsetsB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    IS_DENSE_A: tl.constexpr,
    IS_DENSE_B: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_REPLACE: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    split_2D_jagged_w_prefix_multirow(
        JaggedIn,
        DenseSize,
        OffsetsA,
        OffsetsB,
        OutA,
        OutB,
        D,
        stride_id,
        stride_ad,
        stride_bd,
        0,
        IS_DENSE_A,
        IS_DENSE_B,
        BLOCK_D,
        BLOCK_N,
        IS_REPLACE,
        SKIP_LEFT,
    )


@triton_autotune(
    configs=_get_split_concat_2d_jagged_multirow_configs(),
    key=["BLOCK_D"],
)
@triton.jit
def split_2D_jagged_jagged_w_prefix_multirow(
    JaggedIn,
    OffsetsA,
    OffsetsB,
    OutA,
    OutB,
    D,
    stride_id,
    stride_ad,
    stride_bd,
    n_prefix_to_B,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    split_2D_jagged_w_prefix_multirow(
        JaggedIn,
        0,
        OffsetsA,
        OffsetsB,
        OutA,
        OutB,
        D,
        stride_id,
        stride_ad,
        stride_bd,
        n_prefix_to_B,
        IS_DENSE_A=False,
        IS_DENSE_B=False,
        BLOCK_D=BLOCK_D,
        BLOCK_N=BLOCK_N,
        IS_REPLACE=False,
        SKIP_LEFT=SKIP_LEFT,
    )


def triton_jagged_dense_broadcast_add(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    jagged: torch.Tensor,
    dense: torch.Tensor,
) -> torch.Tensor:
    return _JaggedDenseBroadcastAddFunction.apply(
        max_seq_len, seq_offsets, jagged, dense
    )


@triton.jit
def _helion_split_2d_jagged_kernel(
    offsets_a,
    offsets_b,
    values_flat,
    out_a_flat,
    out_b_flat,
    max_seq_len,
    D: tl.constexpr,
    _BLOCK_SIZE_0: tl.constexpr,
    _BLOCK_SIZE_1: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
) -> None:
    # Get program ID and decompose to batch and sequence block coordinates
    program_id = tl.program_id(0)
    flat_program_id = program_id
    batch_id = triton_helpers.div_floor_integer(
        flat_program_id,
        triton_helpers.div_floor_integer(
            -1 + _BLOCK_SIZE_0 + max_seq_len, _BLOCK_SIZE_0
        ),
    )
    seq_block_id = triton_helpers.remainder_integer(  # noqa: F841
        flat_program_id,
        triton_helpers.div_floor_integer(
            -1 + _BLOCK_SIZE_0 + max_seq_len, _BLOCK_SIZE_0
        ),
    )
    # Load output boundaries for part A
    out_a_start = tl.load(offsets_a + batch_id * 1, None, eviction_policy="evict_last")
    batch_id_plus_1 = 1 + triton_helpers.div_floor_integer(
        flat_program_id,
        triton_helpers.div_floor_integer(
            -1 + _BLOCK_SIZE_0 + max_seq_len, _BLOCK_SIZE_0
        ),
    )
    out_a_end = tl.load(
        offsets_a + batch_id_plus_1 * 1, None, eviction_policy="evict_last"
    )
    len_a = out_a_end - out_a_start
    # Load output boundaries for part B
    out_b_start = tl.load(offsets_b + batch_id * 1, None)
    out_b_end = tl.load(
        offsets_b + batch_id_plus_1 * 1, None, eviction_policy="evict_last"
    )
    len_b = out_b_end - out_b_start
    # Compute input start and total length for this batch
    input_start = out_a_start + out_b_start
    total_len = len_a + len_b
    # Calculate sequence offset for this block
    seq_offset = _BLOCK_SIZE_0 * triton_helpers.remainder_integer(
        flat_program_id,
        triton_helpers.div_floor_integer(
            -1 + _BLOCK_SIZE_0 + max_seq_len, _BLOCK_SIZE_0
        ),
    )
    if SKIP_LEFT:
        has_work = (seq_offset < total_len) & (seq_offset + _BLOCK_SIZE_0 > len_a)
    else:
        has_work = total_len > seq_offset
    if has_work:
        # Generate row indices for this sequence block
        seq_range = tl.arange(0, _BLOCK_SIZE_0)
        seq_offset_i32 = tl.cast(seq_offset, tl.int32)
        row_indices = seq_range + seq_offset_i32

        # Create masks for valid rows and parts A/B
        total_len_i32 = tl.cast(total_len[None], tl.int32)
        len_a_i32 = tl.cast(len_a[None], tl.int32)
        valid_mask = row_indices < total_len_i32
        is_part_a = row_indices < len_a_i32
        is_part_b = (row_indices >= len_a_i32) & valid_mask

        # Extract scalar values once
        input_start_i64 = tl.cast(input_start[None, None], tl.int64)
        out_a_start_i64 = tl.cast(out_a_start[None, None], tl.int64)
        out_b_start_i64 = tl.cast(out_b_start[None, None], tl.int64)

        # Process features in smaller tiles
        for feature_offset in tl.range(
            0,
            D,
            _BLOCK_SIZE_1,
            loop_unroll_factor=1,
            num_stages=4,
            disallow_acc_multi_buffer=True,
            flatten=True,
        ):
            feature_indices = feature_offset + tl.arange(0, _BLOCK_SIZE_1).to(tl.int32)

            # Compute D constant and feature mask once per feature iteration
            D_i64 = tl.cast(D, tl.int64)
            D_i32 = tl.cast(D, tl.int32)
            feature_mask = feature_indices < D_i32

            # Compute input pointers shared by parts A and B
            row_subscript = tl.cast(row_indices[:, None], tl.int64)
            input_row = input_start_i64 + row_subscript
            input_ptrs = values_flat + input_row * D_i64 + feature_indices[None, :]

            # Parts A and B are masked separately, so SKIP_LEFT elides the left
            # read too; out_a_flat is 0-row and never dereferenced.
            if not SKIP_LEFT:
                # Compute pointers for part A
                out_a_row = out_a_start_i64 + row_subscript
                out_a_ptrs = out_a_flat + out_a_row * D_i64 + feature_indices[None, :]

                mask_a = (
                    is_part_a[:, None] & valid_mask[:, None] & feature_mask[None, :]
                )

                # Load and store part A data
                slice_a = tl.load(
                    input_ptrs,
                    mask_a,
                    other=0,
                    eviction_policy="evict_first",
                )
                tl.store(out_a_ptrs, slice_a, mask_a)

            # Compute pointers for part B
            row_minus_len_a = row_subscript - tl.cast(len_a_i32, tl.int64)
            out_b_row = out_b_start_i64 + row_minus_len_a
            out_b_ptrs = out_b_flat + out_b_row * D_i64 + feature_indices[None, :]

            mask_b = is_part_b[:, None] & feature_mask[None, :]

            # Load and store part B data
            slice_b = tl.load(
                input_ptrs,
                mask_b,
                other=0,
                eviction_policy="evict_first",
            )
            tl.store(out_b_ptrs, slice_b, mask_b)


class _HelionSplit2DJaggedFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        values: torch.Tensor,
        max_seq_len: int,
        offsets_a: torch.Tensor,
        offsets_b: torch.Tensor,
        dense_size: int = 0,  # noqa: F841
        skip_left: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        values = switch_to_contiguous_if_needed(values)
        assert not (skip_left and (offsets_a is None or dense_size != 0)), (
            "skip_left needs a jagged left side, got "
            f"offsets_a={'None' if offsets_a is None else 'tensor'} "
            f"dense_size={dense_size}"
        )
        B = offsets_a.shape[0] - 1
        D = values.size(1)

        # TODO: maybe check if torch.compiler.is_compiling() and use index_select instead
        seq_len_a = int(offsets_a[-1].item())
        seq_len_b = int(offsets_b[-1].item())

        values_a, values_b = _helion_split_2D_jagged_impl(
            values=values,
            max_seq_len=max_seq_len,
            offsets_a=offsets_a,
            offsets_b=offsets_b,
            dense_size=dense_size,
            total_len_a=seq_len_a,
            total_len_b=seq_len_b,
            skip_left=skip_left,
        )

        ctx.save_for_backward(offsets_a, offsets_b)
        ctx.max_seq_len = max_seq_len
        ctx.seq_len_a = seq_len_a
        ctx.seq_len_b = seq_len_b
        ctx.dense_size = dense_size
        ctx.skip_left = skip_left
        ctx.B = B
        ctx.D = D
        return values_a, values_b

    @staticmethod
    def backward(ctx, *d_values) -> Tuple[torch.Tensor, None, None, None, None, None]:
        offsets_a, offsets_b = ctx.saved_tensors
        # The concat kernels index rows by stride(-2), so a non-contiguous grad
        # silently reads the wrong memory (`.sum()` hands back a stride-0 view).
        values_a = switch_to_contiguous_if_needed(d_values[0])
        values_b = switch_to_contiguous_if_needed(d_values[1])
        BLOCK_D = triton.next_power_of_2(ctx.D)
        skip_left = ctx.skip_left
        # Read the global once: it is mutable at runtime, and two disagreeing
        # reads would drop the zero buffer while telling the kernel to expect one.
        use_multirow = _should_use_multirow()

        # Every concat path writes all of dvalues (multirow zero-fills the left
        # under SKIP_LEFT; the fallback gets a real zero buffer), so empty is safe.
        dvalues = torch.empty(
            (ctx.seq_len_a + ctx.seq_len_b, ctx.D),
            device=values_b.device,
            dtype=values_b.dtype,
        )
        if skip_left and not use_multirow:
            # The fallback concat really loads the left region; hand it real zeros.
            concat_values_a = torch.zeros(
                (ctx.seq_len_a, ctx.D),
                device=values_b.device,
                dtype=values_b.dtype,
            )
        else:
            concat_values_a = values_a

        _triton_concat_2D_jagged_internal(
            values_a=concat_values_a,
            values_b=values_b,
            values_out=dvalues,
            max_seq_len=ctx.max_seq_len,
            B=ctx.B,
            offsets_a=offsets_a,
            offsets_b=offsets_b,
            D=ctx.D,
            dense_size=0,
            stride_dense_batch=0,
            n_prefix=0,
            is_dense_a=False,
            is_dense_b=False,
            is_replace=False,
            BLOCK_D=BLOCK_D,
            skip_left=skip_left and use_multirow,
        )
        return dvalues, None, None, None, None, None


def _helion_split_2D_jagged_impl(
    values: torch.Tensor,
    max_seq_len: int,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    dense_size: int = 0,  # noqa: F841
    total_len_a: Optional[int] = None,
    total_len_b: Optional[int] = None,
    skip_left: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = values.size(1)

    # Select dtype-specific optimal parameters
    if values.dtype == torch.float32:
        # FP32-optimized parameters
        block_size_0 = 64
        block_size_1 = 64
        num_warps = 4
        num_stages = 4
    else:
        # BF16/FP16-optimized parameters
        block_size_0 = 128
        block_size_1 = triton.next_power_of_2(D)
        num_warps = 32
        num_stages = 7

    return _helion_split_2d_jagged(
        values,
        max_seq_len,
        offsets_a,
        offsets_b,
        dense_size,
        block_size_0=block_size_0,
        block_size_1=block_size_1,
        num_warps=num_warps,
        num_stages=num_stages,
        total_len_a=total_len_a,
        total_len_b=total_len_b,
        skip_left=skip_left,
    )


def _helion_split_2d_jagged(
    values: torch.Tensor,
    max_seq_len: int,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    dense_size: int,  # noqa: F841
    block_size_0: int = 64,
    block_size_1: int = 64,
    num_warps: int = 4,
    num_stages: int = 4,
    total_len_a: Optional[int] = None,
    total_len_b: Optional[int] = None,
    skip_left: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    values = values.contiguous()
    num_batches = offsets_a.size(0) - 1
    D = values.size(1)
    num_seq_blocks = (max_seq_len + block_size_0 - 1) // block_size_0
    if total_len_a is None:
        total_len_a = int(offsets_a[-1].item())
    if total_len_b is None:
        total_len_b = int(offsets_b[-1].item())
    out_a = torch.empty(
        [0 if skip_left else total_len_a, D], dtype=values.dtype, device=values.device
    )
    out_b = torch.empty([total_len_b, D], dtype=values.dtype, device=values.device)
    values_flat = values.view(-1)
    out_a_flat = out_a.view(-1)
    out_b_flat = out_b.view(-1)
    total_programs = num_batches * num_seq_blocks

    # pyre-ignore[28]
    _helion_split_2d_jagged_kernel[(total_programs,)](
        offsets_a,
        offsets_b,
        values_flat,
        out_a_flat,
        out_b_flat,
        max_seq_len,
        # pyrefly: ignore [bad-argument-type]
        D,
        # pyrefly: ignore [bad-argument-type]
        block_size_0,
        # pyrefly: ignore [bad-argument-type]
        block_size_1,
        # pyrefly: ignore [bad-argument-type]
        SKIP_LEFT=skip_left,
        # pyrefly: ignore [unexpected-keyword]
        num_warps=num_warps,
        # pyrefly: ignore [unexpected-keyword]
        num_stages=num_stages,
    )
    return (out_a, out_b)
