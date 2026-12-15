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

"""Load-balanced bijective Triton kernel for per-segment jagged reversal.

Reverses each jagged segment [offsets[z], offsets[z + 1]) along dim 0 without
materializing a per-row index tensor. Each program checks with a single scalar
binary search whether its BLOCK_N row tile sits inside one segment; on the
single-batch fast path, it streams SUB_N-row vectorized sub-tiles in reverse
order with no per-row search. Because segment reversal is an involution, the
backward pass invokes the exact same gather kernel with no atomic scatter-add
and no zero-initialization.

Offsets must start at zero, be nondecreasing, and satisfy offsets[B] <= N.
Trailing rows beyond offsets[B] are zero-filled in both forward and backward.
"""

from typing import Optional, Tuple

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl

# Fixed launch parameters tuned on B200 (~6.7 TB/s, 31-32 regs, 0 spills):
# keep ~16 KB per program by using BLOCK_N=64 for D<=128 and BLOCK_N=32 above.
_SUB_N = 16
_MAX_BLOCK_D = 256
_NUM_WARPS = 4


@triton.jit
def _scalar_upper_bound(
    Offsets,
    stride_o,
    target_row,
    NUM_BATCH,
    SEARCH_STEPS: tl.constexpr,
):
    """Smallest index in [0, NUM_BATCH] with Offsets[idx] > target_row."""
    lo = tl.full([], 0, tl.int32)
    hi = tl.full([], 0, tl.int32) + NUM_BATCH
    for _ in tl.range(SEARCH_STEPS):
        active = lo < hi
        mid = (lo + hi) >> 1
        key = tl.load(Offsets + mid * stride_o, eviction_policy="evict_last")
        advance = active & (key <= target_row)
        lo = tl.where(advance, mid + 1, lo)
        hi = tl.where(active & ~advance, mid, hi)
    return lo


@triton.jit
def _copy_subtile(
    Values,
    Out,
    src_rows,
    rows,
    mapped,
    valid,
    stride_r,
    stride_c,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROW_ALIGN: tl.constexpr,
    CONTIG_COLS: tl.constexpr,
):
    src_row_offs = src_rows.to(tl.int64) * stride_r
    out_row_offs = rows.to(tl.int64) * D
    if CONTIG_COLS and ROW_ALIGN > 1:
        src_row_offs = tl.multiple_of(src_row_offs, ROW_ALIGN)
        out_row_offs = tl.multiple_of(out_row_offs, ROW_ALIGN)

    for d_start in tl.static_range(0, D, BLOCK_D):
        cols = d_start + tl.arange(0, BLOCK_D)
        col_mask = cols[None, :] < D
        load_mask = mapped[:, None] & col_mask
        store_mask = valid[:, None] & col_mask
        if CONTIG_COLS:
            src_ptrs = Values + src_row_offs[:, None] + cols[None, :]
        else:
            src_ptrs = (
                Values + src_row_offs[:, None] + cols[None, :].to(tl.int64) * stride_c
            )
        vals = tl.load(src_ptrs, mask=load_mask, other=0)
        out_ptrs = Out + out_row_offs[:, None] + cols[None, :]
        tl.store(out_ptrs, vals.to(Out.dtype.element_ty), mask=store_mask)


# Triton TR001: fixed launch configuration, no autotuning.
@triton.jit
def _jagged_reverse_kernel(  # noqa: TR001
    Values,
    Offsets,
    Out,
    N,
    NUM_BATCH,
    stride_o,
    stride_r,
    stride_c,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SUB_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROW_ALIGN: tl.constexpr,
    CONTIG_COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    first_row = pid * BLOCK_N
    last_row = tl.minimum(first_row + BLOCK_N - 1, N - 1)

    # Fast path: one scalar binary search checks if the whole BLOCK_N tile lies
    # within one segment, amortizing search cost across BLOCK_N // SUB_N loads.
    lo_first = _scalar_upper_bound(
        Offsets, stride_o, first_row, NUM_BATCH, SEARCH_STEPS
    )
    z0 = tl.maximum(lo_first - 1, 0)
    start0 = tl.load(Offsets + z0 * stride_o, eviction_policy="evict_last")
    end0 = tl.load(Offsets + (z0 + 1) * stride_o, eviction_policy="evict_last")

    if (first_row >= start0) & (last_row < end0):
        rev_base = start0 + end0 - 1
        for sub in tl.static_range(0, BLOCK_N, SUB_N):
            rows = first_row + sub + tl.arange(0, SUB_N)
            valid = rows < N
            src_rows = rev_base - rows
            _copy_subtile(
                Values,
                Out,
                src_rows,
                rows,
                valid,
                valid,
                stride_r,
                stride_c,
                D,
                BLOCK_D,
                ROW_ALIGN,
                CONTIG_COLS,
            )
    else:
        # Tile straddles a segment boundary or trailing rows: narrow binary
        # search within [lo_first, lo_last] per SUB_N sub-tile.
        lo_last = _scalar_upper_bound(
            Offsets, stride_o, last_row, NUM_BATCH, SEARCH_STEPS
        )
        for sub in tl.static_range(0, BLOCK_N, SUB_N):
            rows = first_row + sub + tl.arange(0, SUB_N)
            valid = rows < N
            lo = tl.zeros([SUB_N], tl.int32) + lo_first
            hi = tl.zeros([SUB_N], tl.int32) + lo_last
            for _ in tl.range(SEARCH_STEPS):
                active = lo < hi
                mid = (lo + hi) >> 1
                # Triton TR003: mask vector load along SUB_N dimension.
                key = tl.load(
                    Offsets + mid * stride_o,
                    mask=valid,
                    other=0,
                    eviction_policy="evict_last",
                )
                advance = active & (key <= rows)
                lo = tl.where(advance, mid + 1, lo)
                hi = tl.where(active & ~advance, mid, hi)
            z = tl.maximum(lo - 1, 0)
            # Triton TR003: mask vector loads along SUB_N dimension.
            start_z = tl.load(
                Offsets + z * stride_o,
                mask=valid,
                other=0,
                eviction_policy="evict_last",
            )
            end_z = tl.load(
                Offsets + (z + 1) * stride_o,
                mask=valid,
                other=0,
                eviction_policy="evict_last",
            )
            mapped = valid & (rows >= start_z) & (rows < end_z)
            src_rows = (start_z + end_z - 1) - rows
            _copy_subtile(
                Values,
                Out,
                src_rows,
                rows,
                mapped,
                valid,
                stride_r,
                stride_c,
                D,
                BLOCK_D,
                ROW_ALIGN,
                CONTIG_COLS,
            )


def _row_align(stride_r: int, out_d: int, elem_size: int) -> int:
    """Largest power-of-two element alignment up to 16 bytes shared by input/output rows."""
    if stride_r <= 0 or out_d <= 0 or elem_size <= 0:
        return 1
    max_elems = max(1, 16 // elem_size)
    # Pure bitmask (no math.gcd) to stay Dynamo/torch.compile graph-break free.
    common = stride_r | out_d
    align = common & -common
    return min(align, max_elems)


@torch.library.triton_op(
    "generative_recommenders::triton_jagged_reverse", mutates_args=()
)
def _triton_jagged_reverse_op(
    values: torch.Tensor,
    offsets: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    n, d = values.shape
    dst_dtype = values.dtype if out_dtype is None else out_dtype
    out = torch.empty((n, d), device=values.device, dtype=dst_dtype)
    if n == 0 or d == 0:
        return out
    num_batch = offsets.size(0) - 1
    if num_batch <= 0:
        out.zero_()
        return out
    if d <= 128 and n >= num_batch * 256:
        block_n = 64
    elif n >= num_batch * 128:
        block_n = 32
    else:
        block_n = _SUB_N
    block_d = min(_MAX_BLOCK_D, 1 << (d - 1).bit_length())
    contig_cols = values.stride(1) == 1
    max_elem = max(values.element_size(), out.element_size())
    row_align = _row_align(values.stride(0), d, max_elem) if contig_cols else 1
    grid = (triton.cdiv(n, block_n),)
    torch.library.wrap_triton(_jagged_reverse_kernel)[grid](
        values,
        offsets,
        out,
        n,
        num_batch,
        offsets.stride(0),
        values.stride(0),
        values.stride(1),
        D=d,
        SEARCH_STEPS=num_batch.bit_length(),
        BLOCK_N=block_n,
        SUB_N=_SUB_N,
        BLOCK_D=block_d,
        ROW_ALIGN=row_align,
        CONTIG_COLS=contig_cols,
        num_warps=_NUM_WARPS,
    )
    return out


def _setup_context(
    ctx: torch.autograd.function.FunctionCtx,
    inputs: Tuple[object, ...],
    output: torch.Tensor,
) -> None:
    values, offsets, _ = inputs
    assert isinstance(values, torch.Tensor)
    assert isinstance(offsets, torch.Tensor)
    ctx.save_for_backward(offsets)
    # pyrefly: ignore[missing-attribute]
    ctx.in_dtype = values.dtype


def _backward(
    ctx: torch.autograd.function.FunctionCtx,
    grad_out: torch.Tensor,
) -> Tuple[torch.Tensor, None, None]:
    (offsets,) = ctx.saved_tensors
    # pyrefly: ignore[missing-attribute]
    in_dtype: torch.dtype = ctx.in_dtype
    # Reversing each segment is an involution: backward is the same gather.
    grad_in = _triton_jagged_reverse_op(grad_out, offsets, out_dtype=in_dtype)
    return grad_in, None, None


_triton_jagged_reverse_op.register_autograd(_backward, setup_context=_setup_context)


def triton_jagged_reverse(
    values: torch.Tensor,
    offsets: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Reverse each jagged segment along dim 0 using a load-balanced Triton kernel."""
    assert values.dim() == 2, f"Expected 2D values, got {values.dim()}D"
    assert offsets.dim() == 1, f"Expected 1D offsets, got {offsets.dim()}D"
    return _triton_jagged_reverse_op(values, offsets, out_dtype=out_dtype)
