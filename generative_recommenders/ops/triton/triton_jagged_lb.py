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

"""Load-balanced Triton kernels for jagged+jagged concat and split.

Tile output rows and binary-search offsets to find each row's batch.
Split reuses concat's forward and backward kernels in reverse. With
skip_left, split returns an empty A and zeros A's rows in the input gradient.
With is_replace, concat instead writes A's rows with the last len(B[z]) rows
of each A[z] taken from B[z]; each B[z] must fit in its A[z].

Offsets must start at zero, be nondecreasing, and fit the logical row layout.
Trailing rows beyond the offsets are zero-filled. Outputs must be contiguous.
"""

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl

_NUM_WARPS = 2


@triton.jit
def _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, idx, ADD_B: tl.constexpr):
    key = tl.load(OffsetsA + idx * stride_oa, eviction_policy="evict_last")
    if ADD_B:
        key += tl.load(OffsetsB + idx * stride_ob, eviction_policy="evict_last")
    return key


@triton.jit
def _lb_find_batch_bounds(
    OffsetsA,
    stride_oa,
    OffsetsB,
    stride_ob,
    first_row,
    last_row,
    NUM_BATCH,
    SEARCH_STEPS: tl.constexpr,
    ADD_B: tl.constexpr,
):
    lo_first = tl.full([], 0, tl.int32)
    hi_first = tl.full([], 0, tl.int32) + NUM_BATCH
    lo_last = tl.full([], 0, tl.int32)
    hi_last = tl.full([], 0, tl.int32) + NUM_BATCH
    for _ in tl.range(SEARCH_STEPS):
        active = lo_first < hi_first
        mid = (lo_first + hi_first) >> 1
        advance = active & (
            _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, mid, ADD_B)
            <= first_row
        )
        lo_first = tl.where(advance, mid + 1, lo_first)
        hi_first = tl.where(active & ~advance, mid, hi_first)
        active = lo_last < hi_last
        mid = (lo_last + hi_last) >> 1
        advance = active & (
            _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, mid, ADD_B)
            <= last_row
        )
        lo_last = tl.where(advance, mid + 1, lo_last)
        hi_last = tl.where(active & ~advance, mid, hi_last)
    return lo_first, lo_last


@triton.jit
def _lb_narrow_batches(
    OffsetsA,
    stride_oa,
    OffsetsB,
    stride_ob,
    rows,
    lo_first,
    lo_last,
    ADD_B: tl.constexpr,
):
    lo = tl.zeros_like(rows) + lo_first
    hi = tl.zeros_like(rows) + lo_last
    span = lo_last - lo_first
    while span > 0:
        active = lo < hi
        mid = (lo + hi) >> 1
        advance = active & (
            _lb_offsets_key(OffsetsA, stride_oa, OffsetsB, stride_ob, mid, ADD_B)
            <= rows
        )
        lo = tl.where(advance, mid + 1, lo)
        hi = tl.where(active & ~advance, mid, hi)
        span = span >> 1
    return lo - 1


# Triton TR001: fixed launch configuration, no autotuning.
@triton.jit
def _concat_2D_jagged_jagged_lb_fwd(  # noqa: TR001
    ValuesA,
    ValuesB,
    OffsetsA,
    OffsetsB,
    Out,
    NOUT,
    NUM_BATCH,
    stride_oa,
    stride_ob,
    stride_ar,
    stride_ac,
    stride_br,
    stride_bc,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SKIP_LEFT: tl.constexpr = False,
    IS_REPLACE: tl.constexpr = False,
    ROW_ALIGN: tl.constexpr = 1,
    TILE_SEARCH: tl.constexpr = False,
):
    first_row = tl.program_id(0) * BLOCK_N
    rows = first_row + tl.arange(0, BLOCK_N)
    valid = rows < NOUT
    # Largest z with offsets_a[z] + offsets_b[z] <= row, or offsets_a[z] <= row
    # with IS_REPLACE.
    if TILE_SEARCH:
        lo_first, lo_last = _lb_find_batch_bounds(
            OffsetsA,
            stride_oa,
            OffsetsB,
            stride_ob,
            first_row,
            tl.minimum(first_row + BLOCK_N, NOUT) - 1,
            NUM_BATCH,
            SEARCH_STEPS,
            not IS_REPLACE,
        )
        if lo_first == lo_last:
            z0 = lo_first - 1
            end_a = tl.zeros_like(rows) + tl.load(
                OffsetsA + (z0 + 1) * stride_oa, eviction_policy="evict_last"
            )
            start_b = tl.zeros_like(rows) + tl.load(
                OffsetsB + z0 * stride_ob, eviction_policy="evict_last"
            )
            end_b = tl.zeros_like(rows) + tl.load(
                OffsetsB + (z0 + 1) * stride_ob, eviction_policy="evict_last"
            )
            if not IS_REPLACE:
                start_a = tl.zeros_like(rows) + tl.load(
                    OffsetsA + z0 * stride_oa, eviction_policy="evict_last"
                )
        else:
            z = _lb_narrow_batches(
                OffsetsA,
                stride_oa,
                OffsetsB,
                stride_ob,
                rows,
                lo_first,
                lo_last,
                not IS_REPLACE,
            )
            end_a = tl.load(
                OffsetsA + (z + 1) * stride_oa, eviction_policy="evict_last"
            )
            start_b = tl.load(OffsetsB + z * stride_ob, eviction_policy="evict_last")
            end_b = tl.load(
                OffsetsB + (z + 1) * stride_ob, eviction_policy="evict_last"
            )
            if not IS_REPLACE:
                start_a = tl.load(
                    OffsetsA + z * stride_oa, eviction_policy="evict_last"
                )
    else:
        lo = tl.zeros([BLOCK_N], tl.int32)
        hi = tl.zeros([BLOCK_N], tl.int32) + NUM_BATCH
        for _ in tl.range(SEARCH_STEPS):
            active = lo < hi
            mid = (lo + hi) >> 1
            boundary = tl.load(OffsetsA + mid * stride_oa, eviction_policy="evict_last")
            if not IS_REPLACE:
                boundary += tl.load(
                    OffsetsB + mid * stride_ob, eviction_policy="evict_last"
                )
            advance = active & (boundary <= rows)
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(active & ~advance, mid, hi)
        z = lo - 1
        end_a = tl.load(OffsetsA + (z + 1) * stride_oa, eviction_policy="evict_last")
        start_b = tl.load(OffsetsB + z * stride_ob, eviction_policy="evict_last")
        end_b = tl.load(OffsetsB + (z + 1) * stride_ob, eviction_policy="evict_last")
        if not IS_REPLACE:
            start_a = tl.load(OffsetsA + z * stride_oa, eviction_policy="evict_last")
    if IS_REPLACE:
        # Output row r of A[z] comes from B row r - end_a + end_b once it is
        # within len(B[z]) of end_a.
        from_a = rows < end_a - (end_b - start_b)
        mapped = valid & (rows < end_a)
        row_a = rows.to(tl.int64) * stride_ar
        row_b = (rows - end_a + end_b).to(tl.int64) * stride_br
    else:
        from_a = rows < end_a + start_b
        mapped = valid & (rows >= start_a + start_b) & (rows < end_a + end_b)
        if SKIP_LEFT:
            # A rows are stored as zeros without being loaded.
            mapped = mapped & ~from_a
        row_a = (rows - start_b).to(tl.int64) * stride_ar
        row_b = (rows - end_a).to(tl.int64) * stride_br
    row_a = tl.multiple_of(row_a, ROW_ALIGN)
    row_b = tl.multiple_of(row_b, ROW_ALIGN)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols[None, :] < D
    load_mask = mapped[:, None] & col_mask
    store_mask = valid[:, None] & col_mask
    ptr_a = ValuesA + row_a[:, None] + cols[None, :] * stride_ac
    ptr_b = ValuesB + row_b[:, None] + cols[None, :] * stride_bc
    # One gather load per row from the side that owns it.
    values = tl.load(tl.where(from_a[:, None], ptr_a, ptr_b), load_mask, other=0)
    out_rows = rows.to(tl.int64)[:, None] * D + cols[None, :]
    tl.store(Out + out_rows, values, store_mask)


@triton.jit
def _concat_2D_jagged_jagged_lb_bwd_side(
    Grad,
    OffsetsOwn,
    stride_own,
    OffsetsOther,
    stride_other,
    Dst,
    N,
    pid,
    NUM_BATCH,
    stride_gr,
    stride_gc,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_A: tl.constexpr,
    IS_REPLACE: tl.constexpr,
    ROW_ALIGN: tl.constexpr,
    TILE_SEARCH: tl.constexpr,
):
    first_row = pid * BLOCK_N
    rows = first_row + tl.arange(0, BLOCK_N)
    valid = rows < N
    # Largest z with offsets_own[z] <= row.
    if TILE_SEARCH:
        lo_first, lo_last = _lb_find_batch_bounds(
            OffsetsOwn,
            stride_own,
            OffsetsOwn,
            stride_own,
            first_row,
            tl.minimum(first_row + BLOCK_N, N) - 1,
            NUM_BATCH,
            SEARCH_STEPS,
            False,
        )
        if lo_first == lo_last:
            z0 = lo_first - 1
            end_own = tl.zeros_like(rows) + tl.load(
                OffsetsOwn + (z0 + 1) * stride_own, eviction_policy="evict_last"
            )
            other_start = tl.zeros_like(rows) + tl.load(
                OffsetsOther + z0 * stride_other, eviction_policy="evict_last"
            )
            other_end = tl.zeros_like(rows) + tl.load(
                OffsetsOther + (z0 + 1) * stride_other, eviction_policy="evict_last"
            )
        else:
            z = _lb_narrow_batches(
                OffsetsOwn,
                stride_own,
                OffsetsOwn,
                stride_own,
                rows,
                lo_first,
                lo_last,
                False,
            )
            end_own = tl.load(
                OffsetsOwn + (z + 1) * stride_own, eviction_policy="evict_last"
            )
            other_start = tl.load(
                OffsetsOther + z * stride_other, eviction_policy="evict_last"
            )
            other_end = tl.load(
                OffsetsOther + (z + 1) * stride_other, eviction_policy="evict_last"
            )
    else:
        lo = tl.zeros([BLOCK_N], tl.int32)
        hi = tl.zeros([BLOCK_N], tl.int32) + NUM_BATCH
        for _ in tl.range(SEARCH_STEPS):
            active = lo < hi
            mid = (lo + hi) >> 1
            advance = active & (
                tl.load(OffsetsOwn + mid * stride_own, eviction_policy="evict_last")
                <= rows
            )
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(active & ~advance, mid, hi)
        z = lo - 1
        end_own = tl.load(
            OffsetsOwn + (z + 1) * stride_own, eviction_policy="evict_last"
        )
        other_start = tl.load(
            OffsetsOther + z * stride_other, eviction_policy="evict_last"
        )
        other_end = tl.load(
            OffsetsOther + (z + 1) * stride_other, eviction_policy="evict_last"
        )
    # A row a comes from output row a + offsets_b[z]; B row b comes from
    # output row b + offsets_a[z + 1]. With IS_REPLACE, A row a comes from
    # output row a unless B[z] replaced it, and B row b comes from output row
    # b + offsets_a[z + 1] - offsets_b[z + 1].
    end_mapped = end_own
    if IS_A and IS_REPLACE:
        end_mapped -= other_end - other_start
        src_idx = rows
    elif IS_A:
        src_idx = rows + other_start
    else:
        shift = other_end - end_own if IS_REPLACE else other_end
        src_idx = rows + shift
    mapped = valid & (rows < end_mapped)
    if not IS_A and IS_REPLACE:
        mapped = mapped & (src_idx >= other_start)
    src_rows = tl.multiple_of(src_idx.to(tl.int64) * stride_gr, ROW_ALIGN)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols[None, :] < D
    load_mask = mapped[:, None] & col_mask
    store_mask = valid[:, None] & col_mask
    grad = tl.load(
        Grad + src_rows[:, None] + cols[None, :] * stride_gc, load_mask, other=0
    )
    dst_rows = rows.to(tl.int64)[:, None] * D + cols[None, :]
    tl.store(Dst + dst_rows, grad, store_mask)


# Triton TR001: fixed launch configuration, no autotuning.
@triton.jit
def _concat_2D_jagged_jagged_lb_bwd(  # noqa: TR001
    Grad,
    OffsetsA,
    OffsetsB,
    GradA,
    GradB,
    NA,
    NB,
    NUM_BATCH,
    stride_oa,
    stride_ob,
    stride_gr,
    stride_gc,
    D: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IS_REPLACE: tl.constexpr = False,
    ROW_ALIGN: tl.constexpr = 1,
    TILE_SEARCH_A: tl.constexpr = False,
    TILE_SEARCH_B: tl.constexpr = False,
):
    # Programs [0, blocks_a) write GradA and the rest write GradB. Each branch
    # stores into its own destination so the stores stay contiguous.
    pid = tl.program_id(0)
    blocks_a = tl.cdiv(NA, BLOCK_N)
    if pid < blocks_a:
        _concat_2D_jagged_jagged_lb_bwd_side(
            Grad,
            OffsetsA,
            stride_oa,
            OffsetsB,
            stride_ob,
            GradA,
            NA,
            pid,
            NUM_BATCH,
            stride_gr,
            stride_gc,
            D,
            SEARCH_STEPS,
            BLOCK_N,
            BLOCK_D,
            True,
            IS_REPLACE,
            ROW_ALIGN,
            TILE_SEARCH_A,
        )
    else:
        _concat_2D_jagged_jagged_lb_bwd_side(
            Grad,
            OffsetsB,
            stride_ob,
            OffsetsA,
            stride_oa,
            GradB,
            NB,
            pid - blocks_a,
            NUM_BATCH,
            stride_gr,
            stride_gc,
            D,
            SEARCH_STEPS,
            BLOCK_N,
            BLOCK_D,
            False,
            IS_REPLACE,
            ROW_ALIGN,
            TILE_SEARCH_B,
        )


# The launch helpers use plain integer math because they run on every call.
def triton_concat_2D_jagged_jagged_lb_fwd(
    values_a: torch.Tensor,
    values_b: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    values_out: torch.Tensor,
    skip_left: bool = False,
    is_replace: bool = False,
) -> None:
    """Fill contiguous values_out [Na + Nb, D] with A[z] followed by B[z].

    With skip_left, values_a is not read and the A rows are stored as zeros.
    With is_replace, values_out is [Na, D] and holds A[z] with its last
    len(B[z]) rows replaced by B[z].
    """
    n, d = values_out.shape
    if n == 0 or d == 0:
        return
    num_batch = offsets_a.size(0) - 1
    if num_batch == 0:
        values_out.zero_()
        return
    block_d = 1 << (d - 1).bit_length()
    if block_d <= 64 and not torch.compiler.is_compiling():
        cand_n = min(512, 8192 // block_d)
        tile_search = n >= 4 * cand_n * num_batch
        block_n = cand_n if tile_search else 16
    else:
        block_n = 16
        tile_search = False
    stride_ar = values_a.stride(0)
    stride_br = values_b.stride(0)
    align_mask = int(stride_ar) | int(stride_br) | 16
    _concat_2D_jagged_jagged_lb_fwd[((n + block_n - 1) // block_n,)](
        values_a,
        values_b,
        offsets_a,
        offsets_b,
        values_out,
        n,
        num_batch,
        offsets_a.stride(0),
        offsets_b.stride(0),
        stride_ar,
        values_a.stride(1),
        stride_br,
        values_b.stride(1),
        D=d,
        SEARCH_STEPS=num_batch.bit_length(),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        SKIP_LEFT=skip_left,
        IS_REPLACE=is_replace,
        ROW_ALIGN=align_mask & -align_mask,
        TILE_SEARCH=tile_search,
        num_warps=_NUM_WARPS,
    )


def triton_concat_2D_jagged_jagged_lb_bwd(
    d_out: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    d_values_a: torch.Tensor,
    d_values_b: torch.Tensor,
    is_replace: bool = False,
) -> None:
    """Split d_out [Na + Nb, D] into contiguous d_values_a [Na, D] and d_values_b [Nb, D].

    A 0-row d_values_a skips the A side, so only d_values_b is written. With
    is_replace, d_out is [Na, D] and the replaced A rows get zero gradient.
    """
    na, d = d_values_a.shape
    nb = d_values_b.size(0)
    if (na == 0 and nb == 0) or d == 0:
        return
    num_batch = offsets_a.size(0) - 1
    if num_batch == 0:
        d_values_a.zero_()
        d_values_b.zero_()
        return
    block_d = 1 << (d - 1).bit_length()
    if block_d <= 64 and not torch.compiler.is_compiling():
        cand_n = min(512, 8192 // block_d)
        tile_a = na >= 4 * cand_n * num_batch
        tile_b = nb >= 4 * cand_n * num_batch
        block_n = cand_n if (tile_a or tile_b) else 16
    else:
        block_n = 16
        tile_a = False
        tile_b = False
    stride_gr = d_out.stride(0)
    align_mask = int(stride_gr) | 16
    grid = ((na + block_n - 1) // block_n + (nb + block_n - 1) // block_n,)
    _concat_2D_jagged_jagged_lb_bwd[grid](
        d_out,
        offsets_a,
        offsets_b,
        d_values_a,
        d_values_b,
        na,
        nb,
        num_batch,
        offsets_a.stride(0),
        offsets_b.stride(0),
        stride_gr,
        d_out.stride(1),
        D=d,
        SEARCH_STEPS=num_batch.bit_length(),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        IS_REPLACE=is_replace,
        ROW_ALIGN=align_mask & -align_mask,
        TILE_SEARCH_A=tile_a,
        TILE_SEARCH_B=tile_b,
        num_warps=_NUM_WARPS,
    )


def triton_split_2D_jagged_jagged_lb_fwd(
    values: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    values_a: torch.Tensor,
    values_b: torch.Tensor,
) -> None:
    """Split values [Na + Nb, D] into contiguous values_a and values_b.

    Pass a 0-row values_a for skip_left; only values_b is written then.
    """
    triton_concat_2D_jagged_jagged_lb_bwd(
        values, offsets_a, offsets_b, values_a, values_b
    )


def triton_split_2D_jagged_jagged_lb_bwd(
    d_values_a: torch.Tensor,
    d_values_b: torch.Tensor,
    offsets_a: torch.Tensor,
    offsets_b: torch.Tensor,
    d_values: torch.Tensor,
    skip_left: bool,
) -> None:
    """Fill contiguous d_values [Na + Nb, D] from d_values_a and d_values_b.

    With skip_left, d_values_a is not read and the A rows get zero gradient.
    """
    triton_concat_2D_jagged_jagged_lb_fwd(
        d_values_a, d_values_b, offsets_a, offsets_b, d_values, skip_left
    )
