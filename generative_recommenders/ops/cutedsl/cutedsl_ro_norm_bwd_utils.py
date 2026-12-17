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

"""The CuTeDSL helpers the RO-norm backward kernel needs.

Copied from Quack 0.3.11 (fbsource/third-party/pypi/quack-kernels/0.3.11, Copyright (c) 2025 Wentao Guo, Ted
Zadouri, Tri Dao; copy_utils.py, layout_utils.py, utils.py, reduction_base.py,). Quack is not in
the trainer image, and newer Quack (0.6.x, torch/_vendor/quack) needs a newer cutlass-dsl than fbcode's.
Only the functions used here are kept; ReductionBase's methods became free functions.
"""

from typing import Optional, Tuple, Type

import cutlass
import cutlass.cute as cute
from cutlass import const_expr, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op, T


@dsl_user_op
def get_copy_atom(
    dtype: Type[cutlass.Numeric],
    num_copy_elems: int,
    is_async: bool = False,
    *,
    loc=None,
    ip=None,
) -> cute.CopyAtom:
    num_copy_bits = const_expr(min(128, num_copy_elems * dtype.width))
    copy_op = cpasync.CopyG2SOp() if is_async else cute.nvgpu.CopyUniversalOp()
    return cute.make_copy_atom(copy_op, dtype, num_bits_per_copy=num_copy_bits)


@dsl_user_op
def copy(
    src: cute.Tensor,
    dst: cute.Tensor,
    *,
    pred: Optional[cute.Tensor] = None,
    is_async: bool = False,
    loc=None,
    ip=None,
) -> None:
    num_copy_elems = src.shape[0][0]
    copy_atom = get_copy_atom(src.element_type, num_copy_elems, is_async)
    cute.copy(copy_atom, src, dst, pred=pred, loc=loc, ip=ip)


def tiled_copy_2d(
    dtype: Type[cutlass.Numeric],
    threads_per_row: int,
    num_threads: int,
    num_copy_elems: int = 1,
) -> cute.TiledCopy:
    copy_atom = cute.make_copy_atom(
        cute.nvgpu.CopyUniversalOp(),
        dtype,
        num_bits_per_copy=num_copy_elems * dtype.width,
    )
    assert num_threads % threads_per_row == 0
    thr_layout = cute.make_ordered_layout(
        (num_threads // threads_per_row, threads_per_row), order=(1, 0)
    )
    val_layout = cute.make_layout((1, num_copy_elems))
    return cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)


def expand(a: cute.Tensor, dim: int, size: Int32 | int) -> cute.Tensor:
    """Insert a stride-0 mode of `size` at `dim` (broadcast)."""
    shape = (*a.shape[:dim], size, *a.shape[dim:])
    stride = (*a.layout.stride[:dim], 0, *a.layout.stride[dim:])
    return cute.make_tensor(a.iterator, cute.make_layout(shape, stride=stride))


@dsl_user_op
def elem_pointer(
    x: cute.Tensor, coord: cute.Coord, *, loc=None, ip=None
) -> cute.Pointer:
    return x.iterator + cute.crd2idx(coord, x.layout, loc=loc, ip=ip)


@dsl_user_op
def set_block_rank(
    smem_ptr: cute.Pointer, peer_cta_rank_in_cluster: Int32, *, loc=None, ip=None
) -> Int32:
    """Map the given smem pointer to the address at another CTA rank in the cluster."""
    smem_ptr_i32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [smem_ptr_i32, peer_cta_rank_in_cluster.ir_value()],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
        )
    )


@dsl_user_op
def store_shared_remote(
    val: Float32,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: cute.typing.Int,
    *,
    loc=None,
    ip=None,
) -> None:
    """st.async an fp32 into a peer CTA's smem, completing tx bytes on the peer's mbarrier."""
    remote_smem_ptr_i32 = set_block_rank(
        smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    remote_mbar_ptr_i32 = set_block_rank(
        mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    llvm.inline_asm(
        None,
        [remote_smem_ptr_i32, val.ir_value(loc=loc, ip=ip), remote_mbar_ptr_i32],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];",
        "r,f,r",
        has_side_effects=True,
        is_align_stack=False,
    )


def row_tiled_copy(
    dtype: Type[cutlass.Numeric], N: int, num_threads: int, cluster_n: int, vecsize: int
) -> Tuple[cute.TiledCopy, Tuple[int, int]]:
    """ReductionBase._get_tiled_copy with threads_per_row = num_threads: one row per CTA tile, the row's N / cluster_n
    columns spread over the CTA in vecsize-element vectors."""
    assert N % vecsize == 0
    num_blocks_n = cute.ceil_div(N // vecsize, num_threads * cluster_n)
    tiler_mn = (1, vecsize * num_blocks_n * num_threads)
    return tiled_copy_2d(dtype, num_threads, num_threads, vecsize), tiler_mn


def allocate_reduction_buffer_and_mbar(
    smem: cutlass.utils.SmemAllocator, num_warps: int, cluster_n: int, stage: int
) -> Tuple[cute.Tensor, cute.Pointer]:
    """ReductionBase._allocate_reduction_buffer_and_mbar (persistent, one row per tile): an fp32 buffer
    (1, (num_warps, cluster_n), stage) and 2 * stage mbarriers (full[stage], empty[stage])."""
    layout = cute.make_ordered_layout(
        (1, (num_warps, cluster_n), stage), order=(1, 0, 2)
    )
    reduction_buffer = smem.allocate_tensor(Float32, layout, byte_alignment=8)
    mbar_ptr = smem.allocate_array(Int64, num_elems=2 * stage)
    return reduction_buffer, mbar_ptr


@cute.jit
def initialize_cluster(
    tidx: Int32, mbar_ptr: cute.Pointer, num_warps: int, cluster_n: int, stage: int
):
    """ReductionBase._initialize_cluster (persistent): full barriers count 1 (+ tx bytes), empty barriers count
    num_warps * cluster_n (one arrive per warp of every peer)."""
    if tidx < stage:
        cute.arch.mbarrier_init(mbar_ptr + tidx, 1)
        cute.arch.mbarrier_init(mbar_ptr + stage + tidx, num_warps * cluster_n)
    cute.arch.mbarrier_init_fence()
    cute.arch.cluster_arrive_relaxed()
