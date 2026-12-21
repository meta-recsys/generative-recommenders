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
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
from generative_recommenders.common import (
    switch_to_contiguous_if_needed,
    triton_autotune,
)
from generative_recommenders.ops.utils import (
    is_sm100_plus,
    is_sm90,
    maybe_register_custom_op,
)

try:
    # @manual=//triton:triton
    from triton.language.extra.libdevice import fast_dividef, rsqrt as libdevice_rsqrt
except ImportError:
    try:
        # @manual=//triton:triton
        from triton.language.extra.cuda.libdevice import (
            fast_dividef,
            rsqrt as libdevice_rsqrt,
        )
    except ImportError:
        # pyre-ignore: Undefined import [21]
        # @manual=//triton:triton
        from triton.language.math import fast_dividef, rsqrt as libdevice_rsqrt


def _get_layer_norm_fwd_configs() -> List[triton.Config]:
    """Generate autotune configs for multi-row LayerNorm kernels."""
    configs = []
    block_ns = [4, 8, 16] if is_sm100_plus() else [1, 2, 4, 8]
    for BLOCK_N in block_ns:
        for num_warps in [1, 2, 4, 8]:
            if torch.version.hip is not None and BLOCK_N == 1 and num_warps == 8:
                # This single-row/eight-warp candidate is a persistent AMD outlier.
                continue
            configs.append(
                triton.Config(
                    {"BLOCK_N": BLOCK_N},
                    num_warps=num_warps,
                )
            )
    return configs


_LN_LARGE_ROWS: int = 1 << 20


def _ln_rows_bucket(n: int) -> int:
    """Row-count bucket of a multi-row LayerNorm launch with
    GR_LN_ROWS_BUCKET=1 (read per launch, default off): calls of at least
    2**20 rows share one bucket, smaller calls use the parent autotuner (0).
    Two classes only: a row count that wanders across a finer boundary
    mid-training retunes on that rank alone and stalls every rank at the next
    collective."""
    if os.environ.get("GR_LN_ROWS_BUCKET", "0") != "1":
        return 0
    return _LN_LARGE_ROWS if n >= _LN_LARGE_ROWS else 0


_ln_bucket_tuners: Dict[Tuple[int, int], Any] = {}


def _ln_tuned(kernel: Any, n: int) -> Any:
    """``kernel`` (an autotuned multi-row LayerNorm kernel keyed on BLOCK_D) with
    one autotuner per row-count bucket over the same JIT function, so a config
    tuned on a small call does not serve a multi-million-row call of the same
    width. The kernels and their signatures (TritonCC specs) are unchanged;
    without GR_LN_ROWS_BUCKET=1 this launches ``kernel`` itself."""
    bucket = 0 if torch.compiler.is_compiling() else _ln_rows_bucket(n)
    if bucket == 0:
        return kernel
    key = (id(kernel), bucket)
    tuner = _ln_bucket_tuners.get(key)
    if tuner is None:
        # Keeps the parent's early config prune (the HIP/spill prune callbacks).
        prune = getattr(kernel, "early_config_prune", None)
        tuner = triton_autotune(
            configs=kernel.configs,
            key=list(kernel.keys),
            prune_configs_by={"early_config_prune": prune} if prune else None,
        )(kernel.fn)
        _ln_bucket_tuners[key] = tuner
    # Follows the parent's config list (tests narrow it).
    tuner.configs = kernel.configs
    return tuner


# GR_LN_PRUNE_SPILL_CONFIGS=1 (read at import; off keeps the autotuners
# unchanged): on CUDA sm100+, do not benchmark multi-row LayerNorm candidates
# whose [BLOCK_N, BLOCK_D] tile exceeds GR_LN_PRUNE_SPILL_MAX_ELEMS_PER_THREAD
# elements per thread. Such candidates spill to local memory (BLOCK_D=4096,
# BLOCK_N=16, num_warps=1: ~36 KB/thread in _weighted_layer_norm_bwd_dx), and one
# launch grows the CUDA local-memory reservation (per-thread stack x 2048 threads
# x #SMs, ~10 GiB on B200) for the rest of the process. Each config computes the
# same math, so this only narrows the candidate set; the default limit keeps
# every config the B200 job selected.
_LN_PRUNE_SPILL_CONFIGS: bool = os.environ.get("GR_LN_PRUNE_SPILL_CONFIGS", "0") == "1"
_LN_PRUNE_SPILL_MAX_ELEMS_PER_THREAD: int = int(
    os.environ.get("GR_LN_PRUNE_SPILL_MAX_ELEMS_PER_THREAD", "128")
)


def _prune_spilling_layer_norm_configs(
    configs: List[triton.Config], named_args, **kwargs
) -> List[triton.Config]:
    """early_config_prune for the kernels using _get_layer_norm_fwd_configs."""
    block_d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D"))
    x = named_args.get("X")
    if (
        block_d is None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or torch.version.hip is not None
        or torch.compiler.is_compiling()
        or torch.is_inference_mode_enabled()
        or torch.cuda.get_device_capability(x.device)[0] < 10
    ):
        return configs
    kept = [
        c
        for c in configs
        if c.kwargs["BLOCK_N"] * block_d
        <= _LN_PRUNE_SPILL_MAX_ELEMS_PER_THREAD * 32 * c.num_warps
    ]
    if not kept:
        return configs
    logging.getLogger(__name__).info(
        "GR_LN_PRUNE_SPILL_CONFIGS: BLOCK_D=%d dtype=%s autotunes %d/%d "
        "configs (BLOCK_N*BLOCK_D/(32*num_warps) <= %d)",
        block_d,
        x.dtype,
        len(kept),
        len(configs),
        _LN_PRUNE_SPILL_MAX_ELEMS_PER_THREAD,
    )
    return kept


_LN_PRUNE_CONFIGS_BY = (
    {"early_config_prune": _prune_spilling_layer_norm_configs}
    if _LN_PRUNE_SPILL_CONFIGS
    else None
)


def _with_spill_prune(prune_configs_by):
    """Chains the spill prune after an existing early_config_prune (when on)."""
    if not _LN_PRUNE_SPILL_CONFIGS:
        return prune_configs_by
    base = (prune_configs_by or {}).get("early_config_prune")
    if base is None:
        return _LN_PRUNE_CONFIGS_BY

    def _prune(configs, named_args, **kwargs):
        return _prune_spilling_layer_norm_configs(
            base(configs, named_args, **kwargs), named_args, **kwargs
        )

    return {**prune_configs_by, "early_config_prune": _prune}


def _bwd_pre_hook(nargs):
    nargs["DW"].zero_()
    if "DB" in nargs:
        nargs["DB"].zero_()


def _get_norm_bwd_configs() -> List[triton.Config]:
    """Generate autotune configs for multi-row LayerNorm kernels."""
    configs = []
    if is_sm100_plus():
        block_ns = [8, 16]
        num_shards_list = [8, 16]
        num_warps_list = [2, 4]
    elif is_sm90():
        block_ns = [2, 4]
        num_shards_list = [8]
        num_warps_list = [2, 4]
    else:
        block_ns = [1, 2]
        num_shards_list = [8]
        num_warps_list = [2, 4]
    for BLOCK_N in block_ns:
        for num_warps in num_warps_list:
            for num_shards in num_shards_list:
                configs.append(
                    triton.Config(
                        {"BLOCK_N": BLOCK_N, "SHARDS_PER_SM": num_shards},
                        num_warps=num_warps,
                    )
                )
    return configs


@triton_autotune(
    configs=_get_layer_norm_fwd_configs(),
    key=["BLOCK_D"],
    prune_configs_by=_LN_PRUNE_CONFIGS_BY,
)
@triton.jit
def _layer_norm_fwd(
    X,
    Y,
    Mean,
    Rstd,
    N,
    D,
    eps,
    stride_x,
    stride_y,
    TRAINING: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_MEAN_AND_RSTD: tl.constexpr,
):
    block_id = tl.program_id(0)
    start_row = block_id * BLOCK_N

    X_block_ptr = tl.make_block_ptr(
        base=X,
        shape=(N, D),
        strides=(stride_x, 1),
        offsets=(start_row, 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )

    Y_block_ptr = tl.make_block_ptr(
        base=Y,
        shape=(N, D),
        strides=(stride_y, 1),
        offsets=(start_row, 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )

    x_block = tl.load(X_block_ptr, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )

    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    rows = start_row + tl.arange(0, BLOCK_N)
    row_mask = rows < N

    if COMPUTE_MEAN_AND_RSTD:
        mean = tl.sum(x_block, axis=1) / D
        if TRAINING:
            tl.store(Mean + rows, mean, row_mask)
        mean = tl.expand_dims(mean, 1)
    else:
        mean = tl.load(Mean + rows, row_mask, other=0.0)
        mean = tl.expand_dims(mean, 1)

    x_mean = x_block - mean
    x_mean = tl.where(row_mask[:, None] & col_mask[None, :], x_mean, 0.0)

    if COMPUTE_MEAN_AND_RSTD:
        _var = x_mean * x_mean
        var = tl.sum(_var, axis=1) / D
        rstd = 1 / tl.sqrt(var + eps)
        if TRAINING:
            tl.store(Rstd + rows, rstd, row_mask)
    else:
        rstd = tl.load(Rstd + rows, row_mask, other=0.0)

    rstd = tl.expand_dims(rstd, 1)
    y = x_mean * rstd

    tl.store(Y_block_ptr, y.to(Y.dtype.element_ty), boundary_check=(0, 1))


# Read once at import: each autotuner below is built with or without its prune.
_HIP_FWD_PRUNE: bool = (
    torch.version.hip is not None and os.environ.get("LN_FWD_HIP_PRUNE", "0") == "1"
)
_HIP_BWD_DX_PRUNE: bool = (
    torch.version.hip is not None and os.environ.get("LN_BWD_DX_HIP_PRUNE", "0") == "1"
)


def _hip_lane_elems(config: triton.Config, block_d: int) -> int:
    return config.kwargs["BLOCK_N"] * block_d // (64 * config.num_warps)


def _prune_hip_configs(
    configs: List[triton.Config], block_d: int, lane_budget: int
) -> List[triton.Config]:
    # A [BLOCK_N, BLOCK_D] tile of more than lane_budget fp32 values per wave64 lane
    # (half that at 8 warps, which halves the VGPRs per wave) spills, and the first
    # launch of a spilling config needs device-wide scratch from outside the caching
    # allocator. If no config fits, keep the smallest tile, then the fewest warps.
    kept = [
        config
        for config in configs
        if _hip_lane_elems(config, block_d)
        <= (lane_budget // 2 if config.num_warps >= 8 else lane_budget)
    ]
    return kept or [
        min(configs, key=lambda c: (_hip_lane_elems(c, block_d), c.num_warps))
    ]


def _prune_hip_fwd_configs(configs, named_args, **kwargs) -> List[triton.Config]:
    block_d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 0))
    is_swish = kwargs.get("IS_SWISH", named_args.get("IS_SWISH", False))
    return _prune_hip_configs(configs, block_d, 64 if is_swish else 128)


def _hip_bwd_dx_prune_configs_by(
    enabled: bool,
) -> Optional[Dict[str, Callable[..., List[triton.Config]]]]:
    if not enabled:
        return None

    # Keep this callback nested: PostFuser rejects top-level closure functions with
    # **kwargs, while Triton calls the prune with (configs, named_args, **kwargs).
    def early_config_prune(
        configs: List[triton.Config], named_args: Dict[str, Any], **kwargs: Any
    ) -> List[triton.Config]:
        block_d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 0))
        is_swish = kwargs.get("IS_SWISH", named_args.get("IS_SWISH", False))
        return _prune_hip_configs(configs, block_d, 32 if is_swish else 64)

    return {"early_config_prune": early_config_prune}


@triton_autotune(
    configs=_get_layer_norm_fwd_configs(),
    key=["BLOCK_D", "IS_SWISH"] if _HIP_FWD_PRUNE else ["BLOCK_D"],
    prune_configs_by=_with_spill_prune(
        {"early_config_prune": _prune_hip_fwd_configs} if _HIP_FWD_PRUNE else None
    ),
)
@triton.jit
def _weighted_layer_norm_fwd(
    X,
    Y,
    W,
    B,
    Mean,
    Rstd,
    N,
    D,
    eps,
    stride_x,
    stride_y,
    IS_SWISH: tl.constexpr,
    TRAINING: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    COMPUTE_MEAN_AND_RSTD: tl.constexpr,
):
    # Get the block ID and calculate starting row
    block_id = tl.program_id(0)
    start_row = block_id * BLOCK_N

    # Load weight and bias once (shared across all rows in this block)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)
    b = tl.load(B + cols, mask=col_mask, other=0.0).to(tl.float32)

    # Create block pointers for X and Y
    X_block_ptr = tl.make_block_ptr(
        base=X,
        shape=(N, D),
        strides=(stride_x, 1),
        offsets=(start_row, 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )

    Y_block_ptr = tl.make_block_ptr(
        base=Y,
        shape=(N, D),
        strides=(stride_y, 1),
        offsets=(start_row, 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )

    x_block = tl.load(X_block_ptr, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )

    rows = start_row + tl.arange(0, BLOCK_N)
    row_mask = rows < N

    if COMPUTE_MEAN_AND_RSTD:
        mean = tl.sum(x_block, axis=1) / D
        if TRAINING:
            tl.store(Mean + rows, mean, row_mask)
        mean = tl.expand_dims(mean, 1)
    else:
        mean = tl.load(Mean + rows, row_mask, other=0.0)
        mean = tl.expand_dims(mean, 1)

    x_mean = x_block - mean
    x_mean = tl.where(row_mask[:, None] & col_mask[None, :], x_mean, 0.0)

    if COMPUTE_MEAN_AND_RSTD:
        _var = x_mean * x_mean
        var = tl.sum(_var, axis=1) / D
        rstd = libdevice_rsqrt(var + eps)
        if TRAINING:
            tl.store(Rstd + rows, rstd, row_mask)
    else:
        rstd = tl.load(Rstd + rows, row_mask, other=0.0)

    rstd = tl.expand_dims(rstd, 1)
    y = x_mean * rstd
    y = y * w[None, :] + b[None, :]

    if IS_SWISH:
        y = tl.sigmoid(y) * x_block

    tl.store(Y_block_ptr, y.to(Y.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _layer_norm_bwd_dx(
    DX,
    DY,
    X,
    Mean,
    Rstd,
    stride_dx,
    stride_dy,
    stride_x,
    D,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    X += row.to(tl.int64) * stride_x
    DY += row.to(tl.int64) * stride_dy
    DX += row.to(tl.int64) * stride_dx

    # Load data to SRAM
    x = tl.load(X + cols, mask=mask, other=0).to(tl.float32)
    dy = tl.load(DY + cols, mask=mask, other=0).to(tl.float32)
    mean = tl.load(Mean + row)
    rstd = tl.load(Rstd + row)

    # Compute dx
    xhat = (x - mean) * rstd
    xhat = tl.where(mask, xhat, 0.0)
    dy = tl.where(mask, dy, 0.0)
    c1 = tl.sum(xhat * dy, axis=0) / D
    c2 = tl.sum(dy, axis=0) / D
    dx = (dy - (xhat * c1 + c2)) * rstd
    # Write dx
    tl.store(DX + cols, dx, mask=mask)


@triton_autotune(
    configs=_get_layer_norm_fwd_configs(),
    key=["BLOCK_D", "IS_SWISH"] if _HIP_BWD_DX_PRUNE else ["BLOCK_D"],
    prune_configs_by=_with_spill_prune(_hip_bwd_dx_prune_configs_by(_HIP_BWD_DX_PRUNE)),
)
@triton.jit
def _weighted_layer_norm_bwd_dx(
    DX,
    DY,
    DW,
    DB,
    X,
    W,
    B,
    Mean,
    Rstd,
    stride_dx,
    stride_dy,
    stride_x,
    D,
    eps,
    IS_SWISH: tl.constexpr,
    N,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_num = tl.num_programs(0)
    num_blocks = tl.cdiv(N, BLOCK_N)
    blocks_per_tile = num_blocks // tile_num
    if pid < num_blocks % tile_num:
        blocks_per_tile += 1

    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)

    acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_db = tl.zeros([BLOCK_D], dtype=tl.float32)

    start_block = pid

    for idx in range(blocks_per_tile):
        current_block = start_block + idx * tile_num
        start_row = current_block * BLOCK_N

        X_block_ptr = tl.make_block_ptr(
            base=X,
            shape=(N, D),
            strides=(stride_x, 1),
            offsets=(start_row, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )

        DX_block_ptr = tl.make_block_ptr(
            base=DX,
            shape=(N, D),
            strides=(stride_dx, 1),
            offsets=(start_row, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )

        DY_block_ptr = tl.make_block_ptr(
            base=DY,
            shape=(N, D),
            strides=(stride_dy, 1),
            offsets=(start_row, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )

        # Load data blocks
        x_block = tl.load(X_block_ptr, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        dy_block = tl.load(
            DY_block_ptr, boundary_check=(0, 1), padding_option="zero"
        ).to(tl.float32)

        # Load mean and rstd for all rows in this block
        rows = start_row + tl.arange(0, BLOCK_N)
        row_mask = rows < N
        mean = tl.load(Mean + rows, row_mask, other=0.0)
        rstd = tl.load(Rstd + rows, row_mask, other=0.0)

        # Expand dimensions for broadcasting
        mean = tl.expand_dims(mean, 1)
        rstd = tl.expand_dims(rstd, 1)

        xhat = (x_block - mean) * rstd

        xhat = tl.where(row_mask[:, None] & col_mask[None, :], xhat, 0.0)
        wdy = w[None, :] * dy_block
        wdy = tl.where(row_mask[:, None] & col_mask[None, :], wdy, 0.0)

        # Compute dx
        if IS_SWISH:
            b = tl.load(B + cols, mask=col_mask, other=0.0).to(tl.float32)
            sigmoid_layer_norm = tl.sigmoid(xhat * w[None, :] + b[None, :])
            sigmoid_layer_norm = tl.where(
                row_mask[:, None] & col_mask[None, :], sigmoid_layer_norm, 0.0
            )

            sigmoid_deriv = sigmoid_layer_norm * (1 - sigmoid_layer_norm)
            x_ = wdy * x_block * sigmoid_deriv
            x_ = tl.where(row_mask[:, None] & col_mask[None, :], x_, 0.0)

            c1 = tl.sum(xhat * x_, axis=1) / D
            c2 = tl.sum(x_, axis=1) / D
            c1 = tl.expand_dims(c1, 1)
            c2 = tl.expand_dims(c2, 1)
            dx = (x_ - (xhat * c1 + c2)) * rstd

            dx = dy_block * sigmoid_layer_norm + dx
            # Write dx
            tl.store(DX_block_ptr, dx.to(DX.dtype.element_ty), boundary_check=(0, 1))
            partial_dw = tl.sum(dy_block * x_block * xhat * sigmoid_deriv, axis=0)
            partial_db = tl.sum(dy_block * x_block * sigmoid_deriv, axis=0)
        else:
            c1 = tl.sum(xhat * wdy, axis=1) / D
            c2 = tl.sum(wdy, axis=1) / D
            c1 = tl.expand_dims(c1, 1)
            c2 = tl.expand_dims(c2, 1)
            dx = (wdy - (xhat * c1 + c2)) * rstd
            # Write dx
            tl.store(DX_block_ptr, dx.to(DX.dtype.element_ty), boundary_check=(0, 1))
            partial_dw = tl.sum(dy_block * xhat, axis=0)
            partial_db = tl.sum(dy_block, axis=0)

        # Accumulate partial sums in shared memory
        acc_dw += partial_dw
        acc_db += partial_db

    # Store accumulated sums back to global memory
    dw_ptrs = DW + pid.to(tl.int64) * D + cols
    db_ptrs = DB + pid.to(tl.int64) * D + cols
    tl.store(dw_ptrs, acc_dw, mask=col_mask)
    tl.store(db_ptrs, acc_db, mask=col_mask)


def _get_weighted_layer_norm_bwd_large_n_configs() -> List[triton.Config]:
    # (BLOCK_N, num_warps, NUM_STAGES)
    params = [
        (8, 2, 3),
        (8, 4, 3),
        (16, 2, 3),
        (16, 4, 2),
        (16, 4, 3),
        (16, 4, 4),
        (16, 8, 3),
        (32, 4, 2),
        (32, 4, 3),
        (32, 8, 3),
        (32, 8, 4),
        (64, 8, 3),
    ]
    return [
        triton.Config(
            {"BLOCK_N": BLOCK_N, "NUM_STAGES": num_stages}, num_warps=num_warps
        )
        for BLOCK_N, num_warps, num_stages in params
    ]


def _prune_weighted_layer_norm_bwd_large_n_configs(
    configs, named_args, **kwargs
) -> List[triton.Config]:
    # Keep a full 16-byte vector and at most 64 elements per thread. Each kept
    # config then spreads a row over the same lanes, in the same per-thread
    # chunks, as the num_warps=1 configs of _weighted_layer_norm_bwd_dx, so the
    # dx row reductions, and dx itself, are bitwise the same.
    block_d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 0))
    vec = 16 // named_args["X"].element_size()
    return [
        config
        for config in configs
        if vec <= config.kwargs["BLOCK_N"] * block_d // (32 * config.num_warps) <= 64
    ]


@triton_autotune(
    configs=_get_weighted_layer_norm_bwd_large_n_configs(),
    key=["BLOCK_D", "N_BUCKET"],
    prune_configs_by={
        "early_config_prune": _prune_weighted_layer_norm_bwd_large_n_configs
    },
)
@triton.jit(do_not_specialize=["N_BUCKET"])
def _weighted_layer_norm_bwd_large_n(  # triton-lint: disable=TR001 (triton_autotune)
    DX,
    DY,
    DW,
    DB,
    X,
    W,
    Mean,
    Rstd,
    stride_dx,
    stride_dy,
    stride_x,
    D,
    N,
    N_BUCKET,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """_weighted_layer_norm_bwd_dx with IS_SWISH=False and the same dx math.

    The dW/dB partials stay in [BLOCK_N, BLOCK_D] registers and are reduced
    over rows once per program rather than once per block, which is what makes
    multi-warp configs cheap here. N_BUCKET only keys the autotuner.
    """
    pid = tl.program_id(0)
    tile_num = tl.num_programs(0)
    num_blocks = tl.cdiv(N, BLOCK_N)

    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)

    acc_dw = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
    acc_db = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

    for block in tl.range(pid, num_blocks, tile_num, num_stages=NUM_STAGES):
        rows = block * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < N
        mask = row_mask[:, None] & col_mask[None, :]
        rows_64 = rows.to(tl.int64)[:, None]
        x_block = tl.load(
            X + rows_64 * stride_x + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        dy_block = tl.load(
            DY + rows_64 * stride_dy + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        mean = tl.load(Mean + rows, row_mask, other=0.0)
        rstd = tl.load(Rstd + rows, row_mask, other=0.0)
        mean = tl.expand_dims(mean, 1)
        rstd = tl.expand_dims(rstd, 1)

        xhat = (x_block - mean) * rstd
        xhat = tl.where(mask, xhat, 0.0)
        wdy = w[None, :] * dy_block
        wdy = tl.where(mask, wdy, 0.0)
        c1 = tl.sum(xhat * wdy, axis=1) / D
        c2 = tl.sum(wdy, axis=1) / D
        c1 = tl.expand_dims(c1, 1)
        c2 = tl.expand_dims(c2, 1)
        dx = (wdy - (xhat * c1 + c2)) * rstd
        tl.store(
            DX + rows_64 * stride_dx + cols[None, :],
            dx.to(DX.dtype.element_ty),
            mask=mask,
        )
        acc_dw += dy_block * xhat
        acc_db += dy_block

    dw_ptrs = DW + pid.to(tl.int64) * D + cols
    db_ptrs = DB + pid.to(tl.int64) * D + cols
    tl.store(dw_ptrs, tl.sum(acc_dw, axis=0), mask=col_mask)
    tl.store(db_ptrs, tl.sum(acc_db, axis=0), mask=col_mask)


def _get_bwd_dwdb_configs() -> List[triton.Config]:
    configs = []
    BLOCK_N_CHOICES = [32, 64, 128, 256]
    if is_sm100_plus():
        BLOCK_N_CHOICES = [128, 256, 512, 1024]
    for BLOCK_N in BLOCK_N_CHOICES:
        for num_warps in [8, 16] + ([] if torch.ops.hip else [32]):
            configs.append(
                triton.Config(
                    {"BLOCK_N": BLOCK_N},
                    num_warps=num_warps,
                )
            )
    return configs


@triton_autotune(
    configs=_get_bwd_dwdb_configs(),
    key=["D"],
)
@triton.jit
def _layer_norm_bwd_dwdb(
    DW,
    DB,
    FINAL_DW,
    FINAL_DB,
    N,
    D,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    dw = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    db = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    for i in range(0, N, BLOCK_N):
        rows = i + tl.arange(0, BLOCK_N)
        # pyre-fixme[16]: `int` has no attribute `__getitem__`.
        mask = (rows[:, None] < N) & (cols[None, :] < D)
        offs = rows[:, None] * D + cols[None, :]
        dw += tl.load(DW + offs, mask=mask, other=0.0)
        db += tl.load(DB + offs, mask=mask, other=0.0)

    sum_dw = tl.sum(dw, axis=0)
    sum_db = tl.sum(db, axis=0)
    tl.store(FINAL_DW + cols, sum_dw.to(FINAL_DW.dtype.element_ty), mask=cols < D)
    tl.store(FINAL_DB + cols, sum_db.to(FINAL_DB.dtype.element_ty), mask=cols < D)


def compute_BLOCK_D(x: torch.Tensor) -> int:
    """Compute the BLOCK_D parameter for layer norm kernels."""
    D = x.shape[-1]
    MAX_FUSED_SIZE = 65536 // x.element_size()
    return min(MAX_FUSED_SIZE, triton.next_power_of_2(D))


@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_layer_norm_fwd", mutates_args=()
)
def triton_weighted_layer_norm_fwd(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    mean: Optional[torch.Tensor] = None,
    rstd: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert x.dim() == 2, f"x.dim() == {x.dim()}, expected 2"
    x = switch_to_contiguous_if_needed(x)
    N, D = x.shape
    learnable = weight is not None
    if learnable:
        assert bias is not None and weight is not None
        assert weight.dim() == 1
        assert bias.dim() == 1
        assert weight.numel() == D
        assert bias.numel() == D

    y = torch.empty_like(x)
    compute_mean_and_rstd = mean is None or rstd is None
    # Always allocate new tensors to avoid aliasing inputs with outputs
    out_mean = torch.empty((N,), dtype=torch.float32, device=x.device)
    out_rstd = torch.empty((N,), dtype=torch.float32, device=x.device)
    if not compute_mean_and_rstd:
        assert mean is not None and rstd is not None
        out_mean.copy_(mean)
        out_rstd.copy_(rstd)

    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // x.element_size()
    BLOCK_D: int = min(MAX_FUSED_SIZE, triton.next_power_of_2(D))
    if D > BLOCK_D:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")

    # Opt-in AOTI row counts can be unbacked SymInts; Triton handles empty grids.
    skip_empty_check = False
    if not torch.jit.is_scripting() and torch.compiler.is_compiling():
        skip_empty_check = (
            os.environ.get("TRITON_JAGGED_ALLOW_EMPTY_UNDER_COMPILE") == "1"
        )
    if not skip_empty_check and N == 0:
        return y, out_mean, out_rstd

    # pyre-ignore[28]
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)  # noqa E731
    if learnable:
        _ln_tuned(_weighted_layer_norm_fwd, N)[grid](
            x,
            y,
            weight,
            bias,
            out_mean,
            out_rstd,
            N,
            D,
            eps,
            x.stride(0),
            y.stride(0),
            IS_SWISH=False,
            TRAINING=True,
            BLOCK_D=BLOCK_D,
            COMPUTE_MEAN_AND_RSTD=compute_mean_and_rstd,
        )
    else:
        _ln_tuned(_layer_norm_fwd, N)[grid](
            x,
            y,
            out_mean,
            out_rstd,
            N,
            D,
            eps,
            x.stride(0),
            y.stride(0),
            TRAINING=True,
            BLOCK_D=BLOCK_D,
            COMPUTE_MEAN_AND_RSTD=compute_mean_and_rstd,
        )

    return y, out_mean, out_rstd


@triton_weighted_layer_norm_fwd.register_fake
def _(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    mean: Optional[torch.Tensor] = None,
    rstd: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = x.shape[0]
    y = torch.empty_like(x)
    # Always allocate new tensors to avoid aliasing inputs with outputs
    out_mean = torch.empty((N,), dtype=torch.float32, device=x.device)
    out_rstd = torch.empty((N,), dtype=torch.float32, device=x.device)
    return y, out_mean, out_rstd


@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_layer_norm_bwd", mutates_args=()
)
def _triton_weighted_layer_norm_bwd_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    learnable: bool,
    eps: float,
    BLOCK_D: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_warps: int = min(max(BLOCK_D // 256, 1), 8)
    if learnable:
        N, D = x.shape
        dx = torch.empty_like(x)
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        tile_num = max(1, min(sms * 8, N // 4))
        _dweight = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
        _dbias = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
        dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
        dbias = torch.empty((D,), dtype=weight.dtype, device=x.device)
        if N == 0:
            dweight.zero_()
            dbias.zero_()
            return dx, dweight, dbias
        # pyre-ignore[28]
        _ln_tuned(_weighted_layer_norm_bwd_dx, N)[(tile_num,)](
            dx,
            dy,
            _dweight,
            _dbias,
            x,
            weight,
            bias,
            mean,
            rstd,
            dx.stride(0),
            dy.stride(0),
            x.stride(0),
            D,
            eps,
            IS_SWISH=False,
            N=N,
            BLOCK_D=BLOCK_D,
        )

        def grid(META):
            return (triton.cdiv(D, META["BLOCK_D"]),)

        blocks = triton.next_power_of_2(sms * 4)
        BLOCK_D = triton.next_power_of_2(triton.cdiv(D, blocks))
        BLOCK_D = min(max(BLOCK_D, 4), 128)
        _layer_norm_bwd_dwdb[grid](
            _dweight,
            _dbias,
            dweight,
            dbias,
            tile_num,
            D,
            BLOCK_D=BLOCK_D,
        )

        return dx, dweight, dbias
    else:
        N, D = x.shape
        dx = torch.empty_like(x)
        # Return empty tensors as sentinels for None
        dweight = torch.empty(0, dtype=x.dtype, device=x.device)
        dbias = torch.empty(0, dtype=x.dtype, device=x.device)
        if N == 0:
            return dx, dweight, dbias
        # pyre-ignore[28]
        _layer_norm_bwd_dx[(N,)](
            dx,
            dy,
            x,
            mean,
            rstd,
            dx.stride(0),
            dy.stride(0),
            x.stride(0),
            D,
            eps,
            # pyrefly: ignore [bad-argument-type]
            BLOCK_D=BLOCK_D,
            # pyrefly: ignore [unexpected-keyword]
            num_warps=num_warps,
        )
        return dx, dweight, dbias


@_triton_weighted_layer_norm_bwd_impl.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    learnable: bool,
    eps: float,
    BLOCK_D: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x)
    if learnable:
        D = x.shape[-1]
        dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
        dbias = torch.empty((D,), dtype=weight.dtype, device=x.device)
    else:
        dweight = torch.empty(0, dtype=x.dtype, device=x.device)
        dbias = torch.empty(0, dtype=x.dtype, device=x.device)
    return dx, dweight, dbias


@functools.lru_cache(maxsize=None)
def _multi_processor_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


# A separate op rather than a flag on triton_weighted_layer_norm_bwd, so graphs
# that call it can never share an FX graph cache entry with graphs that do not.
@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_layer_norm_bwd_large_n",
    mutates_args=(),
)
def _triton_weighted_layer_norm_bwd_large_n_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
    BLOCK_D: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = x.shape
    vec = 16 // x.element_size()
    aligned = all(
        v % 16 == 0 for v in (D, x.stride(0), dy.stride(0), x.data_ptr(), dy.data_ptr())
    )
    contiguous_rows = x.stride(1) == 1 and dy.stride(1) == 1
    if not (aligned and contiguous_rows and 8 * vec <= BLOCK_D <= 32 * vec):
        # Otherwise the default kernel can lay a row out differently (across
        # warps, or in chunks smaller than a 16-byte vector), and dx would no
        # longer match it bitwise.
        return _triton_weighted_layer_norm_bwd_impl(
            dy, x, weight, bias, mean, rstd, True, eps, BLOCK_D
        )
    dx = torch.empty_like(x)
    dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
    dbias = torch.empty((D,), dtype=weight.dtype, device=x.device)
    if N == 0:
        dweight.zero_()
        dbias.zero_()
        return dx, dweight, dbias
    sms = _multi_processor_count(x.device)
    # Many more programs than fit at once, so the last wave stays short
    # whatever occupancy the autotuned config reaches.
    tile_num = max(1, min(sms * 32, triton.cdiv(N, 64)))
    _dweight = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
    _dbias = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
    # pyre-ignore[28]
    _weighted_layer_norm_bwd_large_n[(tile_num,)](
        dx,
        dy,
        _dweight,
        _dbias,
        x,
        weight,
        mean,
        rstd,
        dx.stride(0),
        dy.stride(0),
        x.stride(0),
        D,
        N,
        N.bit_length(),
        BLOCK_D=BLOCK_D,
    )

    def grid(META):
        return (triton.cdiv(D, META["BLOCK_D"]),)

    blocks = triton.next_power_of_2(sms * 4)
    dwdb_BLOCK_D = triton.next_power_of_2(triton.cdiv(D, blocks))
    dwdb_BLOCK_D = min(max(dwdb_BLOCK_D, 4), 128)
    _layer_norm_bwd_dwdb[grid](
        _dweight,
        _dbias,
        dweight,
        dbias,
        tile_num,
        D,
        BLOCK_D=dwdb_BLOCK_D,
    )
    return dx, dweight, dbias


@_triton_weighted_layer_norm_bwd_large_n_impl.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
    BLOCK_D: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    dx = torch.empty_like(x)
    dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
    dbias = torch.empty((D,), dtype=weight.dtype, device=x.device)
    return dx, dweight, dbias


def triton_weighted_layer_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    learnable: bool,
    eps: float,
    BLOCK_D: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    # Use sentinel tensors for custom_op compatibility (can't return Optional[Tensor])
    _weight = (
        weight if weight is not None else torch.empty(0, dtype=x.dtype, device=x.device)
    )
    _bias = bias if bias is not None else torch.empty(0, dtype=x.dtype, device=x.device)
    dx, dweight, dbias = _triton_weighted_layer_norm_bwd_impl(
        dy=dy,
        x=x,
        weight=_weight,
        bias=_bias,
        mean=mean,
        rstd=rstd,
        learnable=learnable,
        eps=eps,
        BLOCK_D=BLOCK_D,
    )
    if not learnable:
        return dx, None, None
    return dx, dweight, dbias


def triton_weighted_layer_norm_bwd_large_n(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
    BLOCK_D: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """triton_weighted_layer_norm_bwd for a learnable norm, with dx in
    multi-warp, pipelined configs autotuned per power-of-two bucket of N.
    Inputs where the row layout could differ from the default kernel's
    num_warps=1 configs (unaligned or non-contiguous rows, another BLOCK_D)
    fall back to the default op, so dx stays bitwise the same; dW/dB sum in a
    different order.
    """
    return _triton_weighted_layer_norm_bwd_large_n_impl(
        dy=dy,
        x=x,
        weight=weight,
        bias=bias,
        mean=mean,
        rstd=rstd,
        eps=eps,
        BLOCK_D=BLOCK_D,
    )


class LayerNormFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        eps: float,
    ) -> torch.Tensor:
        x = x if x.stride(-1) == 1 else x.contiguous()
        y, mean, rstd = triton_weighted_layer_norm_fwd(
            x=x,
            weight=weight,
            bias=bias,
            eps=eps,
        )
        BLOCK_D = compute_BLOCK_D(x)
        learnable = weight is not None
        if learnable:
            ctx.save_for_backward(x, weight, bias, mean, rstd)
        else:
            ctx.save_for_backward(x, mean, rstd)
        ctx.BLOCK_D = BLOCK_D
        ctx.eps = eps
        ctx.learnable = learnable
        return y

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, dy: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], None]:
        if ctx.learnable:
            x, weight, bias, mean, rstd = ctx.saved_tensors
        else:
            x, mean, rstd = ctx.saved_tensors
            weight, bias = None, None
        dy = dy if dy.stride(-1) == 1 else dy.contiguous()
        dx, dweight, dbias = triton_weighted_layer_norm_bwd(
            dy=dy,
            x=x,
            weight=weight,
            bias=bias,
            mean=mean,
            rstd=rstd,
            learnable=ctx.learnable,
            eps=ctx.eps,
            BLOCK_D=ctx.BLOCK_D,
        )
        return dx, dweight, dbias, None


def _get_rms_norm_fwd_configs() -> List[triton.Config]:
    """Generate autotune configs for multi-row RMSNorm kernels."""
    configs = []
    for BLOCK_N in [1, 4, 16]:
        for num_warps in [2, 4]:
            configs.append(
                triton.Config(
                    {"BLOCK_N": BLOCK_N},
                    num_warps=num_warps,
                )
            )
    return configs


def _prune_rms_norm_configs(configs, named_args, **kwargs) -> List[triton.Config]:
    block_d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 0))
    assert block_d is not None
    if not is_sm100_plus() or block_d < 4096:
        return configs
    # Large per-thread tiles cause excessive register spilling and compile time.
    return [
        config
        for config in configs
        if config.kwargs["BLOCK_N"] * block_d <= 256 * 32 * config.num_warps
    ]


def _get_rms_norm_bwd_configs() -> List[triton.Config]:
    configs = _get_layer_norm_fwd_configs()
    if is_sm100_plus():
        configs.extend(
            triton.Config({"BLOCK_N": block_n}, num_warps=num_warps)
            for block_n in [1, 2]
            for num_warps in [4, 8]
        )
    return configs


def _prune_rms_norm_bwd_configs(configs, named_args, **kwargs) -> List[triton.Config]:
    block_d = kwargs.get("BLOCK_D", named_args.get("BLOCK_D", 0))
    assert block_d is not None
    if is_sm100_plus() and block_d < 4096:
        return [config for config in configs if config.kwargs["BLOCK_N"] >= 4]
    return _prune_rms_norm_configs(configs, named_args, **kwargs)


@triton_autotune(
    configs=_get_rms_norm_fwd_configs(),
    key=["BLOCK_D", "SILU"],
    prune_configs_by={"early_config_prune": _prune_rms_norm_configs},
)
@triton.jit
# Triton TR001: the shared Hammer wrapper provides normal-mode autotuning.
def _weighted_rms_norm_fwd(  # noqa: TR001
    X,
    Y,
    W,
    Rstd,
    N,
    D: tl.constexpr,
    eps,
    stride_x,
    stride_y,
    SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    block_id = tl.program_id(0)
    start_row = block_id * BLOCK_N

    # Load weight once (shared across all rows in this block)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)

    # Create block pointers for X and Y
    X_block_ptr = tl.make_block_ptr(
        base=X,
        shape=(N, D),
        strides=(stride_x, 1),
        offsets=(start_row, 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )

    Y_block_ptr = tl.make_block_ptr(
        base=Y,
        shape=(N, D),
        strides=(stride_y, 1),
        offsets=(start_row, 0),
        block_shape=(BLOCK_N, BLOCK_D),
        order=(1, 0),
    )

    x_block = tl.load(X_block_ptr, boundary_check=(0, 1), padding_option="zero").to(
        tl.float32
    )

    rows = start_row + tl.arange(0, BLOCK_N)
    row_mask = rows < N

    # Compute variance (RMS norm uses x directly, not x - mean)
    x_masked = tl.where(row_mask[:, None] & col_mask[None, :], x_block, 0.0)
    _var = x_masked * x_masked
    var = tl.sum(_var, axis=1) / D
    rstd = 1 / tl.sqrt(var + eps)
    tl.store(Rstd + rows, rstd, row_mask)

    # Normalize and apply linear transformation
    rstd = tl.expand_dims(rstd, 1)
    y = x_block * rstd
    y = y * w[None, :]

    if SILU:
        # pyre-ignore[16]: Module `triton.language.math` has no attribute `fast_dividef`
        y = fast_dividef(y, 1.0 + tl.exp(-y))

    tl.store(Y_block_ptr, y.to(Y.dtype.element_ty), boundary_check=(0, 1))


@triton.jit
def _weighted_rms_norm_bwd_dx(
    DX,
    DY,
    DW,
    X,
    W,
    Rstd,
    Lock,
    stride_dx,
    stride_dy,
    stride_x,
    D: tl.constexpr,
    eps,
    GROUP_N,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    X += row.to(tl.int64) * stride_x
    DY += row.to(tl.int64) * stride_dy
    DX += row.to(tl.int64) * stride_dx

    # Load data to SRAM
    x = tl.load(X + cols, mask=mask, other=0).to(tl.float32)
    dy = tl.load(DY + cols, mask=mask, other=0).to(tl.float32)
    rstd = tl.load(Rstd + row)

    # Compute dx
    xhat = x * rstd
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    wdy = w * dy

    xhat = tl.where(mask, xhat, 0.0)
    wdy = tl.where(mask, wdy, 0.0)
    c1 = tl.sum(xhat * wdy, axis=0) / D
    dx = (wdy - (xhat * c1)) * rstd
    # Write dx
    tl.store(DX + cols, dx, mask=mask)

    # Offset locks and weights/biases gradient pointer for parallel reduction
    lock_id = row % GROUP_N
    Lock += lock_id
    Count = Lock + GROUP_N
    DW = DW + lock_id * D + cols
    # Accumulate partial sums for dw/db
    partial_dw = dy * xhat
    while tl.atomic_cas(Lock, 0, 1) == 1:
        pass
    count = tl.load(Count)
    # First store doesn't accumulate
    if count == 0:
        tl.atomic_xchg(Count, 1)
    else:
        partial_dw += tl.load(DW, mask=mask)
    tl.store(DW, partial_dw, mask=mask)
    # Release the lock
    tl.atomic_xchg(Lock, 0)


@triton_autotune(
    configs=_get_rms_norm_bwd_configs(),
    key=["BLOCK_D", "SILU"],
    prune_configs_by=_with_spill_prune(
        {"early_config_prune": _prune_rms_norm_bwd_configs}
    ),
)
@triton.jit
def _weighted_rms_norm_bwd(
    DX,
    DY,
    DW,
    X,
    W,
    Rstd,
    stride_dx,
    stride_dy,
    stride_x,
    D,
    eps,
    N,
    SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    tile_num = tl.num_programs(0)
    num_blocks = tl.cdiv(N, BLOCK_N)
    blocks_per_tile = num_blocks // tile_num
    if pid < num_blocks % tile_num:
        blocks_per_tile += 1

    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)

    start_block = pid

    acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

    for idx in range(blocks_per_tile):
        current_block = start_block + idx * tile_num
        start_row = current_block * BLOCK_N

        X_block_ptr = tl.make_block_ptr(
            base=X,
            shape=(N, D),
            strides=(stride_x, 1),
            offsets=(start_row, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )

        DX_block_ptr = tl.make_block_ptr(
            base=DX,
            shape=(N, D),
            strides=(stride_dx, 1),
            offsets=(start_row, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )

        DY_block_ptr = tl.make_block_ptr(
            base=DY,
            shape=(N, D),
            strides=(stride_dy, 1),
            offsets=(start_row, 0),
            block_shape=(BLOCK_N, BLOCK_D),
            order=(1, 0),
        )

        # Load data blocks
        x_block = tl.load(X_block_ptr, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        dy_block = tl.load(
            DY_block_ptr, boundary_check=(0, 1), padding_option="zero"
        ).to(tl.float32)

        # Load rstd for all rows in this block
        rows = start_row + tl.arange(0, BLOCK_N)
        row_mask = rows < N
        rstd = tl.load(Rstd + rows, row_mask, other=0.0)

        # Expand dimensions for broadcasting
        rstd = tl.expand_dims(rstd, 1)

        # Compute dx
        xhat = x_block * rstd

        # Apply SILU backward if enabled
        if SILU:
            y_before_silu = xhat * w[None, :]
            # pyre-fixme[16]
            sig_y = fast_dividef(1.0, 1.0 + tl.exp(-y_before_silu))
            # SILU derivative: sigmoid(y) + y * sigmoid(y) * (1 - sigmoid(y))
            dy_block = dy_block * (sig_y + y_before_silu * sig_y * (1.0 - sig_y))

        wdy = w[None, :] * dy_block

        c1 = tl.sum(xhat * wdy, axis=1) / D
        c1 = tl.expand_dims(c1, 1)
        dx = (wdy - (xhat * c1)) * rstd

        # Write dx
        tl.store(DX_block_ptr, dx.to(DX.dtype.element_ty), boundary_check=(0, 1))

        # Accumulate partial sums for dw
        # Compute dw for all rows, then sum locally before storing per pid
        partial_dw_block = dy_block * xhat
        # Local reduction: sum across all rows in this block
        partial_dw = tl.sum(partial_dw_block, axis=0)
        acc_dw += partial_dw

    # Store accumulated sums back to global memory per pid for 2-phase reduction
    dw_ptrs = DW + pid.to(tl.int64) * D + cols
    tl.store(dw_ptrs, acc_dw, mask=col_mask)


@triton_autotune(
    configs=_get_bwd_dwdb_configs(),
    key=["D"],
)
@triton.jit
def _rms_norm_bwd_dwdb(
    DW,
    FINAL_DW,
    N,
    D,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    dw = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    for i in range(0, N, BLOCK_N):
        rows = i + tl.arange(0, BLOCK_N)
        # pyre-fixme[16]: `int` has no attribute `__getitem__`.
        mask = (rows[:, None] < N) & (cols[None, :] < D)
        offs = rows[:, None] * D + cols[None, :]
        dw += tl.load(DW + offs, mask=mask, other=0.0)

    sum_dw = tl.sum(dw, axis=0)
    tl.store(FINAL_DW + cols, sum_dw.to(FINAL_DW.dtype.element_ty), mask=cols < D)


@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_rms_norm_fwd", mutates_args=()
)
def triton_weighted_rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    silu: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm counterpart of triton_weighted_layer_norm_fwd.

    Returns (y, rstd). Unlike the LayerNorm version there is no mean to save,
    and no bias, so callers that keep a mean slot should pass an empty tensor.

    There is deliberately no rstd input for recomputation, unlike the LayerNorm
    version: the underlying _weighted_rms_norm_fwd signature is pinned by the
    TritonCC specs in hammer/ops/triton/cc/rms_norm/specs.py and by the AOT-T
    annotations in triton_aot/ops/triton_rms_norm.py, so it must not grow a
    COMPUTE_RSTD constexpr. Callers recomputing normed_x in backward just call
    this again and discard rstd, which costs one extra reduction over D and is
    the usual activation-recompute trade.
    """
    assert x.dim() == 2, f"x.dim() == {x.dim()}, expected 2"
    x = switch_to_contiguous_if_needed(x)
    N, D = x.shape
    assert weight.dim() == 1
    assert weight.numel() == D

    y = torch.empty_like(x)
    rstd = torch.empty((N,), dtype=torch.float32, device=x.device)

    # Less than 64KB per feature: enqueue fused kernel. RMSNormFunction stashes
    # compute_BLOCK_D(x) on ctx for the backward, so derive the launch value
    # from that same helper rather than repeating the formula here: two copies
    # could drift and leave backward running with a BLOCK_D the forward never
    # launched with.
    BLOCK_D: int = compute_BLOCK_D(x)
    if D > BLOCK_D:
        raise RuntimeError("This rms norm doesn't support feature dim >= 64KB.")

    if N == 0:
        return y, rstd

    # pyre-ignore[28]
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)  # noqa E731
    _weighted_rms_norm_fwd[grid](
        x,
        y,
        weight,
        rstd,
        N,
        D,
        eps,
        x.stride(0),
        y.stride(0),
        SILU=silu,
        BLOCK_D=BLOCK_D,
    )
    return y, rstd


@triton_weighted_rms_norm_fwd.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    silu: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N = x.shape[0]
    y = torch.empty_like(x)
    rstd = torch.empty((N,), dtype=torch.float32, device=x.device)
    return y, rstd


@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_rms_norm_bwd", mutates_args=()
)
def triton_weighted_rms_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
    BLOCK_D: int,
    silu: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm counterpart of triton_weighted_layer_norm_bwd.

    Returns (dx, dweight). RMSNorm has no bias, so there is no dbias: the
    caller must return None for the bias grad.
    """
    dy = dy if dy.stride(-1) == 1 else dy.contiguous()
    N, D = x.shape
    dx = torch.empty_like(x)
    dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
    if N == 0:
        dweight.zero_()
        return dx, dweight

    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    tile_num = max(1, min(sms * 8, N // 4, 1024))
    _dweight = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)

    _weighted_rms_norm_bwd[(tile_num,)](
        dx,
        dy,
        _dweight,
        x,
        weight,
        rstd,
        dx.stride(0),
        dy.stride(0),
        x.stride(0),
        D,
        eps,
        N=N,
        SILU=silu,
        BLOCK_D=BLOCK_D,
    )

    def grid(META):
        return (triton.cdiv(D, META["BLOCK_D"]),)

    blocks = triton.next_power_of_2(sms * 4)
    dwdb_BLOCK_D = triton.next_power_of_2(triton.cdiv(D, blocks))
    dwdb_BLOCK_D = min(max(dwdb_BLOCK_D, 4), 128)
    _rms_norm_bwd_dwdb[grid](
        _dweight,
        dweight,
        tile_num,
        D,
        BLOCK_D=dwdb_BLOCK_D,
    )

    return dx, dweight


@triton_weighted_rms_norm_bwd.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
    BLOCK_D: int,
    silu: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    dx = torch.empty_like(x)
    dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
    return dx, dweight


@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_rms_norm_fwd_per_head",
    mutates_args=(),
)
def triton_weighted_rms_norm_fwd_per_head(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm of x [L, H, D] over D, with one [D] scale shared by the H heads.

    Returns y [L, H, D] (contiguous) and rstd [H, L]. Each head is normalized
    by its own launch on the [L, D] view x[:, h], so x only needs a unit last
    stride: a q or k slice of a wider projection is read in place, where
    flattening it to [L * H, D] for triton_weighted_rms_norm_fwd would copy it.
    """
    assert x.dim() == 3, f"x.dim() == {x.dim()}, expected 3"
    assert x.stride(-1) == 1, "x needs a unit last stride"
    L, H, D = x.shape
    assert weight.dim() == 1 and weight.numel() == D
    y = torch.empty((L, H, D), dtype=x.dtype, device=x.device)
    rstd = torch.empty((H, L), dtype=torch.float32, device=x.device)
    BLOCK_D: int = compute_BLOCK_D(x)
    if D > BLOCK_D:
        raise RuntimeError("This rms norm doesn't support feature dim >= 64KB.")
    if L == 0:
        return y, rstd

    # pyre-ignore[28]
    grid = lambda meta: (triton.cdiv(L, meta["BLOCK_N"]),)  # noqa E731
    for h in range(H):
        _weighted_rms_norm_fwd[grid](
            x[:, h],
            y[:, h],
            weight,
            rstd[h],
            L,
            D,
            eps,
            x.stride(0),
            y.stride(0),
            SILU=False,
            BLOCK_D=BLOCK_D,
        )
    return y, rstd


@triton_weighted_rms_norm_fwd_per_head.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    L, H, D = x.shape
    y = torch.empty((L, H, D), dtype=x.dtype, device=x.device)
    rstd = torch.empty((H, L), dtype=torch.float32, device=x.device)
    return y, rstd


@maybe_register_custom_op(
    "generative_recommenders::triton_weighted_rms_norm_bwd_per_head_inplace",
    mutates_args=("dy",),
)
def triton_weighted_rms_norm_bwd_per_head_(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Backward of triton_weighted_rms_norm_fwd_per_head that overwrites dy
    [L, H, D] with dx and returns dweight, reduced over every head and row.

    dy and x only need a unit last stride, so dy can be the dq or dk slice of
    a fused projection gradient. Each head's dx goes through one [L, D]
    scratch buffer before it is copied into dy: writing dx straight over dy
    would let the autotuner's repeated benchmark launches read an already
    overwritten dy.
    """
    assert x.dim() == 3 and dy.shape == x.shape
    assert x.stride(-1) == 1 and dy.stride(-1) == 1
    L, H, D = x.shape
    dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
    if L == 0:
        dweight.zero_()
        return dweight

    BLOCK_D: int = compute_BLOCK_D(x)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    tile_num = max(1, min(sms * 8, L // 4, 1024))
    # One fp32 partial row per tile per head, reduced once below, so dweight
    # is rounded to weight.dtype only once.
    _dweight = torch.empty((H * tile_num, D), dtype=torch.float32, device=x.device)
    dx = torch.empty((L, D), dtype=dy.dtype, device=dy.device)
    for h in range(H):
        _weighted_rms_norm_bwd[(tile_num,)](
            dx,
            dy[:, h],
            _dweight[h * tile_num : (h + 1) * tile_num],
            x[:, h],
            weight,
            rstd[h],
            dx.stride(0),
            dy.stride(0),
            x.stride(0),
            D,
            eps,
            N=L,
            SILU=False,
            BLOCK_D=BLOCK_D,
        )
        dy[:, h].copy_(dx)

    def grid(META):
        return (triton.cdiv(D, META["BLOCK_D"]),)

    blocks = triton.next_power_of_2(sms * 4)
    dwdb_BLOCK_D = triton.next_power_of_2(triton.cdiv(D, blocks))
    dwdb_BLOCK_D = min(max(dwdb_BLOCK_D, 4), 128)
    _rms_norm_bwd_dwdb[grid](
        _dweight,
        dweight,
        H * tile_num,
        D,
        BLOCK_D=dwdb_BLOCK_D,
    )
    return dweight


@triton_weighted_rms_norm_bwd_per_head_.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty((x.shape[-1],), dtype=weight.dtype, device=x.device)


class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        silu: bool,
    ) -> torch.Tensor:
        # Compact action batches can have zero rows. The opaque RMSNorm ops
        # support them; do not impose the generic helper's positive-row guard.
        x = x if x.stride(-1) == 1 else x.contiguous()
        y, rstd = triton_weighted_rms_norm_fwd(
            x=x,
            weight=weight,
            eps=eps,
            silu=silu,
        )
        ctx.save_for_backward(x, weight, rstd)
        ctx.silu = silu
        ctx.BLOCK_D = compute_BLOCK_D(x)
        ctx.eps = eps
        return y

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, dy: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], None, None]:
        x, weight, rstd = ctx.saved_tensors
        dx, dweight = triton_weighted_rms_norm_bwd(
            dy=dy,
            x=x,
            weight=weight,
            rstd=rstd,
            eps=ctx.eps,
            BLOCK_D=ctx.BLOCK_D,
            silu=ctx.silu,
        )
        return dx, dweight, None, None


@maybe_register_custom_op(
    "generative_recommenders::triton_swish_layer_norm_fwd", mutates_args=()
)
def triton_swish_layer_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(y, mean, rstd)``."""
    assert x.dim() == 2, f"x.dim() == {x.dim()}, expected 2"
    x = switch_to_contiguous_if_needed(x)
    N, D = x.shape
    assert weight.dim() == 1
    assert bias.dim() == 1
    assert weight.numel() == D
    assert bias.numel() == D

    y = torch.empty_like(x)
    mean = torch.empty((N,), dtype=torch.float32, device=x.device)
    rstd = torch.empty((N,), dtype=torch.float32, device=x.device)
    if N == 0:
        return y, mean, rstd

    # pyre-ignore[28]
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)  # noqa E731
    _weighted_layer_norm_fwd[grid](
        x,
        y,
        weight,
        bias,
        mean,
        rstd,
        N,
        D,
        eps,
        x.stride(0),
        y.stride(0),
        IS_SWISH=True,
        TRAINING=True,
        BLOCK_D=triton.next_power_of_2(D),
        COMPUTE_MEAN_AND_RSTD=True,
    )
    return y, mean, rstd


@triton_swish_layer_norm_fwd.register_fake
def _(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = x.shape[0]
    return (
        torch.empty_like(x),
        x.new_empty((N,), dtype=torch.float32),
        x.new_empty((N,), dtype=torch.float32),
    )


@maybe_register_custom_op(
    "generative_recommenders::triton_swish_layer_norm_bwd", mutates_args=()
)
def triton_swish_layer_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(dx, dweight, dbias)``."""
    N, D = x.shape
    dx = torch.empty_like(x)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    tile_num = max(1, min(sms * 8, N // 4))
    _dweight = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
    _dbias = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
    dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
    dbias = torch.empty((D,), dtype=weight.dtype, device=x.device)
    if N == 0:
        dweight.zero_()
        dbias.zero_()
        return dx, dweight, dbias
    # pyre-ignore[28]
    _weighted_layer_norm_bwd_dx[(tile_num,)](
        dx,
        dy,
        _dweight,
        _dbias,
        x,
        weight,
        bias,
        mean,
        rstd,
        dx.stride(0),
        dy.stride(0),
        x.stride(0),
        D,
        eps,
        IS_SWISH=True,
        N=N,
        BLOCK_D=triton.next_power_of_2(D),
    )

    def grid(META):
        return (triton.cdiv(D, META["BLOCK_D"]),)

    blocks = triton.next_power_of_2(sms * 4)
    BLOCK_D = triton.next_power_of_2(triton.cdiv(D, blocks))
    BLOCK_D = min(max(BLOCK_D, 4), 128)
    _layer_norm_bwd_dwdb[grid](
        _dweight,
        _dbias,
        dweight,
        dbias,
        tile_num,
        D,
        BLOCK_D=BLOCK_D,
    )
    return dx, dweight, dbias


@triton_swish_layer_norm_bwd.register_fake
def _(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x.shape[1]
    return (
        torch.empty_like(x),
        x.new_empty((D,), dtype=weight.dtype),
        x.new_empty((D,), dtype=weight.dtype),
    )


class SwishLayerNormFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        assert x.dim() == 2, f"x.dim() == {x.dim()}, expected 2"
        x = switch_to_contiguous_if_needed(x)
        N, D = x.shape

        assert bias is not None and weight is not None
        assert weight.dim() == 1
        assert bias.dim() == 1
        assert weight.numel() == D
        assert bias.numel() == D

        y = torch.empty_like(x)
        mean = torch.empty((N,), dtype=torch.float32, device=x.device)
        rstd = torch.empty((N,), dtype=torch.float32, device=x.device)

        BLOCK_D = triton.next_power_of_2(D)
        num_warps = min(max(BLOCK_D // 256, 1), 8)

        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.BLOCK_D = BLOCK_D
        ctx.num_warps = num_warps
        ctx.eps = eps
        if N == 0:
            return y

        # pyre-ignore[28]
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]),)  # noqa E731
        _ln_tuned(_weighted_layer_norm_fwd, N)[grid](
            x,
            y,
            weight,
            bias,
            mean,
            rstd,
            N,
            D,
            eps,
            x.stride(0),
            y.stride(0),
            IS_SWISH=True,
            TRAINING=True,
            BLOCK_D=BLOCK_D,
            COMPUTE_MEAN_AND_RSTD=True,
        )

        return y

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, dy: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], None]:
        x, weight, bias, mean, rstd = ctx.saved_tensors
        dy = dy if dy.stride(-1) == 1 else dy.contiguous()
        N, D = x.shape
        dx = torch.empty_like(x)
        sms = torch.cuda.get_device_properties(x.device).multi_processor_count
        tile_num = max(1, min(sms * 8, N // 4))
        _dweight = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
        _dbias = torch.empty((tile_num, D), dtype=torch.float32, device=x.device)
        dweight = torch.empty((D,), dtype=weight.dtype, device=x.device)
        dbias = torch.empty((D,), dtype=weight.dtype, device=x.device)
        if N == 0:
            dweight.zero_()
            dbias.zero_()
            return dx, dweight, dbias, None
        # pyre-ignore[28]
        _ln_tuned(_weighted_layer_norm_bwd_dx, N)[(tile_num,)](
            dx,
            dy,
            _dweight,
            _dbias,
            x,
            weight,
            bias,
            mean,
            rstd,
            dx.stride(0),
            dy.stride(0),
            x.stride(0),
            D,
            ctx.eps,
            IS_SWISH=True,
            N=N,
            BLOCK_D=ctx.BLOCK_D,
        )

        def grid(META):
            return (triton.cdiv(D, META["BLOCK_D"]),)

        blocks = triton.next_power_of_2(sms * 4)
        BLOCK_D = triton.next_power_of_2(triton.cdiv(D, blocks))
        BLOCK_D = min(max(BLOCK_D, 4), 128)
        _layer_norm_bwd_dwdb[grid](
            _dweight,
            _dbias,
            dweight,
            dbias,
            tile_num,
            D,
            BLOCK_D=BLOCK_D,
        )

        return dx, dweight, dbias, None


class TraceableSwishLayerNormFunction(torch.autograd.Function):
    """``SwishLayerNormFunction`` with the kernels behind custom ops (with fake
    kernels), so it traces with fake tensors (make_fx / torch.compile). Same
    kernels and numerics; ``SwishLayerNormFunction`` is kept as is for its
    existing users."""

    @staticmethod
    # pyre-ignore[14]
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        x = switch_to_contiguous_if_needed(x)
        y, mean, rstd = triton_swish_layer_norm_fwd(x, weight, bias, eps)
        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.eps = eps
        return y

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx, dy: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], None]:
        x, weight, bias, mean, rstd = ctx.saved_tensors
        dx, dweight, dbias = triton_swish_layer_norm_bwd(
            switch_to_contiguous_if_needed(dy), x, weight, bias, mean, rstd, ctx.eps
        )
        return dx, dweight, dbias, None


@torch.jit.unused
@torch.fx.wrap
def triton_layer_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    return LayerNormFunction.apply(x, weight, bias, eps)


@torch.jit.unused
@torch.fx.wrap
def triton_rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    silu: bool = False,
) -> torch.Tensor:
    return RMSNormFunction.apply(x, weight, eps, silu)


@torch.jit.unused
@torch.fx.wrap
def triton_swish_layer_norm(
    x: torch.Tensor,
    normalized_shape: List[int],
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    return SwishLayerNormFunction.apply(x, weight, bias, eps)


@torch.jit.unused
@torch.fx.wrap
def triton_traceable_swish_layer_norm(
    x: torch.Tensor,
    normalized_shape: List[int],
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    return TraceableSwishLayerNormFunction.apply(x, weight, bias, eps)
