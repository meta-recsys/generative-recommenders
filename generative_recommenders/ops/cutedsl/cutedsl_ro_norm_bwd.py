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

"""CuTeDSL kernel for the RO-norm backward, for Blackwell (sm_100a); see generative_recommenders/ops/ro_ffn_inputs.py
for the op, reached through `HammerKernel.CUTEDSL`.

Grid (ceil(M / R), cluster_n): a cluster of cluster_n CTAs owns R consecutive rows and splits each row's N columns
(16 bf16 per thread at the default 4 x 256). Per row: a cp.async smem ring for x / dy / dxg, the row dot
sum(xhat * dy * w) reduced over the CTA (warp shuffle) and the cluster (DSMEM st.async + mbarrier), then dx, y, xg
written with 16-byte stores; the dw / dg column partials stay in registers over the R rows and go to the row block's
workspace slot, which `colsum_finalize` reduces in a fixed order (bitwise deterministic).

The cluster reduction is software-pipelined by one row: iteration i publishes row i's partial dot, then collects row
i - 1's sum and finishes row i - 1 from the ring, so the DSMEM round trip overlaps a row of work. Row blocks are
not persistent: when other kernels (NCCL) hold SMs, the hardware scheduler gives the free SMs more blocks.

B200, M=2048, N=16384: 87 us alone (4.6 TB/s of the 403 MB minimum traffic), 108 us under a 32-CTA NCCL all-reduce;
the Inductor kernel it replaces takes 930 / 1424 us.
"""

import math
import operator
from typing import Dict, Optional, Tuple, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import const_expr, Float32, Int32
from cutlass.cute.runtime import make_ptr
from generative_recommenders.ops.cutedsl import cutedsl_ro_norm_bwd_utils as h
from generative_recommenders.ops.triton.triton_colsum_finalize import colsum_finalize

# Tuned on B200 at M=2048, N=16384 under NCCL interference (R=32 is faster alone but has too few clusters).
DEFAULT_CONFIG: Dict[str, int] = {
    "R": 16,
    "cluster_n": 4,
    "num_threads": 256,
    "stages": 3,
}
_RED_STAGES = 2  # reduction-buffer stages (row i and row i - 1 in flight)


class _RoNormBwd:
    def __init__(
        self, N: int, R: int, cluster_n: int, num_threads: int, stages: int
    ) -> None:
        assert cluster_n > 1 and stages >= 3, (
            "the pipelined reduction needs a cluster and a ring of >= 3 rows"
        )
        self.N = N
        self.R = R
        self.cluster_n = cluster_n
        self.num_threads = num_threads
        self.stages = stages

    @cute.jit
    def __call__(
        self,
        pX: cute.Pointer,
        pdY: cute.Pointer,
        pdP: cute.Pointer,
        pRstd: cute.Pointer,
        pDsq: cute.Pointer,
        pW: cute.Pointer,
        pG: cute.Pointer,
        pXG: cute.Pointer,
        pY: cute.Pointer,
        pDX: cute.Pointer,
        pPdw: cute.Pointer,
        pPdg: cute.Pointer,
        M: Int32,
        stream: cuda.CUstream,
    ) -> None:
        # Raw pointers + a dynamic row count keep the per-call host cost low (no DLPack conversions); every
        # tensor is contiguous, so only M is dynamic.
        N = self.N
        nblk = cute.ceil_div(M, self.R)
        row_major = cute.make_layout((M, N), stride=(N, 1))
        mX, mdY, mdP, mXG, mY, mDX = [
            cute.make_tensor(p, row_major) for p in (pX, pdY, pdP, pXG, pY, pDX)
        ]
        mRstd = cute.make_tensor(pRstd, cute.make_layout((M,), stride=(1,)))
        mDsq = cute.make_tensor(pDsq, cute.make_layout((M,), stride=(1,)))
        mW = cute.make_tensor(pW, cute.make_layout((N,), stride=(1,)))
        mG = cute.make_tensor(pG, cute.make_layout((N,), stride=(1,)))
        partial_layout = cute.make_layout((nblk, N), stride=(N, 1))
        mPdw = cute.make_tensor(pPdw, partial_layout)
        mPdg = cute.make_tensor(pPdg, partial_layout)
        vecsize = math.gcd(N, 128 // mX.element_type.width)
        tiled_copy, tiler_mn = h.row_tiled_copy(
            mX.element_type, N, self.num_threads, self.cluster_n, vecsize
        )
        assert N == tiler_mn[1] * self.cluster_n, "N must split evenly over the cluster"
        mW = h.expand(mW, dim=0, size=tiler_mn[0])
        mG = h.expand(mG, dim=0, size=tiler_mn[0])
        self.kernel(
            mX,
            mdY,
            mdP,
            mRstd,
            mDsq,
            mW,
            mG,
            mXG,
            mY,
            mDX,
            mPdw,
            mPdg,
            tiler_mn,
            tiled_copy,
        ).launch(
            grid=[nblk, self.cluster_n, 1],
            block=[self.num_threads, 1, 1],
            cluster=[1, self.cluster_n, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(  # noqa: C901
        self,
        mX: cute.Tensor,
        mdY: cute.Tensor,
        mdP: cute.Tensor,
        mRstd: cute.Tensor,
        mDsq: cute.Tensor,
        mW: cute.Tensor,
        mG: cute.Tensor,
        mXG: cute.Tensor,
        mY: cute.Tensor,
        mDX: cute.Tensor,
        mPdw: cute.Tensor,
        mPdg: cute.Tensor,
        tiler_mn: cute.Shape,
        tiled_copy: cute.TiledCopy,
    ) -> None:
        """Iteration i: (A) row i: load from smem, partial dot, publish to every peer's reduction slot i % 2;
        (B) row i - 1: collect its dot (full barrier), release the slot, re-read row i - 1 from the ring, write outputs,
        accumulate dw / dg. The ring of S slots holds rows i - 1 .. i + S - 2 (prefetch distance S - 2).
        Barrier parities for row j: full (consumer) (j >> 1) & 1; empty (producer) ((j >> 1) & 1) ^ 1."""
        tidx, _, _ = cute.arch.thread_idx()
        rb, cluster_y, _ = cute.arch.block_idx()
        M = mX.shape[0]
        S = const_expr(self.stages)
        PF = const_expr(self.stages - 2)
        CN = const_expr(self.cluster_n)
        num_warps = const_expr(self.num_threads // cute.arch.WARP_SIZE)
        n_slots = const_expr(num_warps * CN)

        smem = cutlass.utils.SmemAllocator()
        smem_layout = cute.make_ordered_layout(
            (tiler_mn[0], tiler_mn[1], S), order=(1, 0, 2)
        )
        sX = smem.allocate_tensor(mX.element_type, smem_layout, byte_alignment=16)
        sdY = smem.allocate_tensor(mdY.element_type, smem_layout, byte_alignment=16)
        sdP = smem.allocate_tensor(mdP.element_type, smem_layout, byte_alignment=16)
        reduction_buffer, mbar_ptr = h.allocate_reduction_buffer_and_mbar(
            smem, num_warps, CN, _RED_STAGES
        )
        mbar_full_ptr, mbar_empty_ptr = mbar_ptr, mbar_ptr + _RED_STAGES

        thr = tiled_copy.get_slice(tidx)
        gX, gdY, gdP, gXG, gY, gDX = [
            cute.local_tile(mT, tiler_mn, (None, cluster_y))
            for mT in (mX, mdY, mdP, mXG, mY, mDX)
        ]
        gW = cute.local_tile(mW, tiler_mn, (0, cluster_y))
        gG = cute.local_tile(mG, tiler_mn, (0, cluster_y))
        gPdw = cute.local_tile(mPdw, (1, tiler_mn[1]), (rb, cluster_y))
        gPdg = cute.local_tile(mPdg, (1, tiler_mn[1]), (rb, cluster_y))

        tXgX, tXgdY, tXgdP = [thr.partition_S(g) for g in (gX, gdY, gdP)]
        tXsX, tXsdY, tXsdP = [thr.partition_D(s) for s in (sX, sdY, sdP)]
        tXgXG, tXgY, tXgDX = [thr.partition_D(g) for g in (gXG, gY, gDX)]
        tXrX, tXrdY, tXrdP = [
            cute.make_rmem_tensor_like(t[None, None, None, 0])
            for t in (tXgX, tXgdY, tXgdP)
        ]
        tXrXG, tXrY, tXrDX = [
            cute.make_rmem_tensor_like(t[None, None, None, 0])
            for t in (tXgXG, tXgY, tXgDX)
        ]
        tXgPdw, tXgPdg = thr.partition_S(gPdw), thr.partition_S(gPdg)
        tXrPdw = cute.make_rmem_tensor_like(tXgPdw, Float32)
        tXrPdg = cute.make_rmem_tensor_like(tXgPdg, Float32)

        h.initialize_cluster(tidx, mbar_ptr, num_warps, CN, _RED_STAGES)

        tXgW, tXgG = thr.partition_S(gW), thr.partition_S(gG)
        tXrW, tXrG = cute.make_rmem_tensor_like(tXgW), cute.make_rmem_tensor_like(tXgG)
        h.copy(tXgW, tXrW)
        h.copy(tXgG, tXrG)

        row0 = rb * self.R
        nrows = M - row0
        if nrows > self.R:
            nrows = Int32(self.R)

        for p in cutlass.range_constexpr(PF):
            if p < nrows:
                h.copy(
                    tXgX[None, None, None, row0 + p],
                    tXsX[None, None, None, p],
                    is_async=True,
                )
                h.copy(
                    tXgdY[None, None, None, row0 + p],
                    tXsdY[None, None, None, p],
                    is_async=True,
                )
                h.copy(
                    tXgdP[None, None, None, row0 + p],
                    tXsdP[None, None, None, p],
                    is_async=True,
                )
            cute.arch.cp_async_commit_group()

        cute.arch.cluster_wait()

        tXrPdw.fill(0.0)
        tXrPdg.fill(0.0)
        inv_n = Float32(1.0 / self.N)
        lane_idx = cute.arch.lane_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_rank = cute.arch.block_idx_in_cluster()
        slot = Int32(0)  # ring slot of row i
        prev_slot = Int32(S - 1)  # ring slot of row i - 1
        pf_slot = Int32(PF)  # ring slot for row i + PF
        for i in cutlass.range(0, nrows + 1):
            if i < nrows:  # (A) row i: partial dot -> publish
                row = row0 + i
                if i + PF < nrows:
                    h.copy(
                        tXgX[None, None, None, row + PF],
                        tXsX[None, None, None, pf_slot],
                        is_async=True,
                    )
                    h.copy(
                        tXgdY[None, None, None, row + PF],
                        tXsdY[None, None, None, pf_slot],
                        is_async=True,
                    )
                    h.copy(
                        tXgdP[None, None, None, row + PF],
                        tXsdP[None, None, None, pf_slot],
                        is_async=True,
                    )
                cute.arch.cp_async_commit_group()
                rstd = mRstd[row]
                cute.arch.cp_async_wait_group(PF)
                cute.autovec_copy(tXsX[None, None, None, slot], tXrX)
                cute.autovec_copy(tXsdY[None, None, None, slot], tXrdY)
                xa = tXrX.load().to(Float32)
                dya = tXrdY.load().to(Float32)
                part = ((xa * rstd) * (dya * tXrW.load().to(Float32))).reduce(
                    cute.ReductionOp.ADD, init_val=0.0, reduction_profile=0
                )
                val = cute.arch.warp_reduction(
                    part, operator.add, threads_in_group=cute.arch.WARP_SIZE
                )
                st_a = i & 1
                cute.arch.mbarrier_wait(mbar_empty_ptr + st_a, ((i >> 1) & 1) ^ 1)
                buf_a = reduction_buffer[None, None, st_a]
                if warp_idx == 0:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mbar_full_ptr + st_a, n_slots * 4
                        )
                if lane_idx < CN:
                    h.store_shared_remote(
                        val,
                        h.elem_pointer(buf_a, (0, (warp_idx, cta_rank))),
                        mbar_full_ptr + st_a,
                        peer_cta_rank_in_cluster=lane_idx,
                    )
            if i >= 1:  # (B) row i - 1: collect, release, finish
                j = i - 1
                row = row0 + j
                st_b = j & 1
                buf_b = reduction_buffer[None, None, st_b]
                cute.arch.mbarrier_wait(mbar_full_ptr + st_b, (j >> 1) & 1)
                bv = Float32(0.0)
                for k in cutlass.range_constexpr(
                    cute.ceil_div(n_slots, cute.arch.WARP_SIZE)
                ):
                    idx = lane_idx + k * cute.arch.WARP_SIZE
                    if idx < n_slots:
                        bv = bv + buf_b[0, idx]
                s = cute.arch.warp_reduction(bv, operator.add)
                # The peers' st.async stores used the async proxy; then release this slot on every peer.
                cute.arch.fence_view_async_shared()
                cute.arch.sync_warp()
                if lane_idx < CN:
                    cute.arch.mbarrier_arrive(
                        mbar_empty_ptr + st_b, peer_cta_rank_in_cluster=lane_idx
                    )
                rstd = mRstd[row]
                dsq = mDsq[row]
                cute.autovec_copy(tXsX[None, None, None, prev_slot], tXrX)
                cute.autovec_copy(tXsdY[None, None, None, prev_slot], tXrdY)
                cute.autovec_copy(tXsdP[None, None, None, prev_slot], tXrdP)
                x = tXrX.load().to(Float32)
                dy = tXrdY.load().to(Float32)
                dp = tXrdP.load().to(Float32)
                w = tXrW.load().to(Float32)
                g = tXrG.load().to(Float32)
                x_hat = x * rstd
                dyw = dy * w
                dxn = (dyw - (x_hat * inv_n) * s) * rstd
                dx = dxn + (dsq * (x * 2.0) + dp * g)
                tXrXG.store((x * g).to(mXG.element_type))
                h.copy(tXrXG, tXgXG[None, None, None, row])
                tXrY.store((x_hat * w).to(mY.element_type))
                h.copy(tXrY, tXgY[None, None, None, row])
                tXrDX.store(dx.to(mDX.element_type))
                h.copy(tXrDX, tXgDX[None, None, None, row])
                tXrPdw.store(tXrPdw.load() + dy * x_hat)
                tXrPdg.store(tXrPdg.load() + dp * x)
            prev_slot = slot
            slot += 1
            if slot == S:
                slot = Int32(0)
            pf_slot += 1
            if pf_slot == S:
                pf_slot = Int32(0)

        h.copy(tXrPdw, tXgPdw)
        h.copy(tXrPdg, tXgPdg)
        # Don't exit while peers can still arrive on this CTA's smem barriers.
        last = nrows - 1
        cute.arch.mbarrier_wait(mbar_empty_ptr + (last & 1), (last >> 1) & 1)


_compiled: Dict[Tuple[int, int, int, int, int, int], object] = {}


def _stream() -> cuda.CUstream:
    """The caller's current stream, resolved per call (CUDA graphs, side streams)."""
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def _ptr(t: torch.Tensor, dtype: Type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)


def workspace_numel(M: int, N: int, config: Dict[str, int] = DEFAULT_CONFIG) -> int:
    return 2 * ((M + config["R"] - 1) // config["R"]) * N


def supports(N: int, config: Dict[str, int] = DEFAULT_CONFIG) -> bool:
    """Whether N splits evenly into the config's cluster of 16-byte bf16 vectors."""
    return N % (8 * config["num_threads"] * config["cluster_n"]) == 0


def ro_norm_bwd_cutedsl(
    x: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    dsq: torch.Tensor,
    dxg: torch.Tensor,
    config: Dict[str, int] = DEFAULT_CONFIG,
    out: Optional[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ] = None,
    ws: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dx, y, xg, dw, dg); shapes and dtypes as in pytorch/pt_ro_norm_bwd.pytorch_ro_norm_bwd. Tensors must be contiguous.
    `out` / `ws` (>= workspace_numel(M, N) fp32) are preallocated outputs / workspace (benchmarks)."""
    M, N = x.shape
    assert supports(N, config), f"N={N} does not split over the cluster"
    assert M * N < 2**31, f"M * N = {M * N} overflows the kernel's int32 indexing"
    R = config["R"]
    nblk = (M + R - 1) // R
    if out is None:
        dx, y, xg = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
        dw = torch.empty(N, dtype=torch.float32, device=x.device)
        dg = torch.empty(N, dtype=torch.float32, device=x.device)
    else:
        dx, y, xg, dw, dg = out
    if M == 0:
        return dx, y, xg, dw.zero_(), dg.zero_()
    if ws is None:
        ws = torch.empty(2 * nblk * N, dtype=torch.float32, device=x.device)
    for name, t, numel, dtype in (
        ("x", x, M * N, torch.bfloat16),
        ("dy", dy, M * N, torch.bfloat16),
        ("dxg", dxg, M * N, torch.bfloat16),
        ("dx", dx, M * N, torch.bfloat16),
        ("y", y, M * N, torch.bfloat16),
        ("xg", xg, M * N, torch.bfloat16),
        ("rstd", rstd, M, torch.float32),
        ("dsq", dsq, M, torch.float32),
        ("w", w, N, torch.float32),
        ("g", g, N, torch.float32),
        ("dw", dw, N, torch.float32),
        ("dg", dg, N, torch.float32),
    ):
        assert t.dtype == dtype and t.numel() == numel, (
            f"{name}: expected {numel} {dtype} elements, got {tuple(t.shape)} {t.dtype}"
        )
    assert ws.dtype == torch.float32 and ws.numel() >= 2 * nblk * N, (
        f"ws: expected >= {2 * nblk * N} float32 elements, got {ws.numel()} {ws.dtype}"
    )
    assert x.is_cuda, f"x must be a CUDA tensor, got {x.device}"
    for t in (x, dy, dxg, rstd, dsq, w, g, dx, y, xg, dw, dg, ws):
        assert t.device == x.device and t.is_contiguous() and t.data_ptr() % 16 == 0, (
            f"tensors must be on {x.device}, contiguous and 16-byte aligned"
        )
    bf16, f32 = cutlass.BFloat16, cutlass.Float32
    args = [
        _ptr(x, bf16),
        _ptr(dy, bf16),
        _ptr(dxg, bf16),
        _ptr(rstd, f32),
        _ptr(dsq, f32),
        _ptr(w, f32),
    ]
    args += [
        _ptr(g, f32),
        _ptr(xg, bf16),
        _ptr(y, bf16),
        _ptr(dx, bf16),
        _ptr(ws, f32),
        _ptr(ws[nblk * N :], f32),
    ]
    args.append(Int32(M))
    with torch.cuda.device(x.device):
        key = (
            torch.cuda.current_device(),
            N,
            R,
            config["cluster_n"],
            config["num_threads"],
            config["stages"],
        )
        if key not in _compiled:
            op = _RoNormBwd(
                N, R, config["cluster_n"], config["num_threads"], config["stages"]
            )
            _compiled[key] = cute.compile(op, *args, _stream())
        _compiled[key](*args, _stream())
        colsum_finalize(ws, nblk, N, [dw, dg])
    return dx, y, xg, dw, dg
