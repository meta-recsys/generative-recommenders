"""CuTeDSL banded local attention for HSTU on Blackwell (sm_100a): window 32 + global last row, softmax heads.

Row i of a length-L sequence attends key j iff j <= i and (i - j <= W or i == L - 1), W = 32;
P = softmax(alpha * q.k), out = P v, lse = ln sum exp(alpha * q.k).

Forward: a unit is one 128-query tile of one head with its 160-key band [m0 - 32, m0 + 128): one S and one O MMA
per unit and a single-pass softmax. Each unit also emits a split-K partial of its sequence's last query over its
own 128 keys; _HstuGlobalCombine merges them.

Backward: a unit owns 96 keys of one head (see the comment above BWD_OWN); deterministic, no atomics.

Plans come from two Triton kernels (build_plans); unit counts stay on the device, so there is no host sync.
SW128 swizzle throughout: 16-byte chunk c of row n is stored at chunk c ^ (n % 8).
"""

import functools
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cute.typing import Float32, Int32, Int64

WINDOW = 32  # max_attn_len; the per-warp window assumes 32
TILE_M = 128
KV_N = TILE_M + WINDOW
WARP_COLS = 64  # S columns per softmax warp: [32w, 32w + 64)

SOFTMAX0_WARPS = (0, 1, 2, 3)
SOFTMAX1_WARPS = (4, 5, 6, 7)
MMA_WARP = 8
LOAD_WARP = 9
THREADS = 32 * 10
WG_THREADS = 128

TMEM_ALLOC_COLS = 512
TMEM_S_OFF = (0, KV_N)
TMEM_O_OFF = (2 * KV_N, 2 * KV_N + 64)
# Global-row scores s_j = k_j . q_g: one M=128 x N=16 MMA per unit, q_g in row 0 of its B tile.
G_N = 16
TMEM_SG_OFF = (2 * KV_N + 128, 2 * KV_N + 128 + G_N)

TMEM_ALLOC_BAR_ID = 2
TMEM_DEALLOC_BAR_ID = 3
CTA_SYNC_BAR_ID = 1
WG_BAR_ID = (4, 5)

# Per-WG fp32 global-row scratch: o [4 x 64] | max [4] | sum [4].
SCR_O = 0
SCR_MAX = 256
SCR_SUM = 260
SCR_SIZE = 264
OX_ROWS = 16

# No setmaxregister: raising it beyond the launch pool hangs the kernel.

LN2 = math.log(2.0)
LOG2E = 1.0 / LN2

# Unit info word: nvalid (8 bits) | first tile of its sequence << 8 | head << 9.
INFO_NVALID_MASK = 0xFF
INFO_FIRST_SHIFT = 8
INFO_HEAD_SHIFT = 9


def _group(n: int) -> pipeline.CooperativeGroup:
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, n)


def _compact_view(m: cute.Tensor, num_heads: int, head_dim: int) -> cute.Tensor:
    """[T, H, D] view with static strides (tensors this module allocates)."""
    return cute.make_tensor(
        m.iterator,
        cute.make_layout(
            (m.shape[0], num_heads, head_dim),
            stride=(num_heads * head_dim, head_dim, 1),
        ),
    )


def _rows_view(m: cute.Tensor, num_heads: int, head_dim: int) -> cute.Tensor:
    """[T, H, D] view with strides (row, D, 1), row stride a multiple of 8 (16-byte-aligned row bases)."""
    return cute.make_tensor(
        m.iterator,
        cute.make_layout(
            (m.shape[0], num_heads, head_dim),
            stride=(cute.assume(m.stride[0], divby=8), head_dim, 1),
        ),
    )


class _HstuLocalAttnFwd:
    def __init__(self, head_dim: int, num_heads: int, grid: int) -> None:
        assert head_dim == 64, "head_dim 64 only (tensor memory column plan)"
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.grid = grid
        self.qk_tiler = (TILE_M, KV_N, head_dim)
        self.pv_tiler = (TILE_M, head_dim, KV_N)
        self.q_stage = 2
        self.kv_stage = 4

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mRow0: cute.Tensor,
        mInfo: cute.Tensor,
        mGrow: cute.Tensor,
        mPartO: cute.Tensor,
        mPartML: cute.Tensor,
        mTab: cute.Tensor,
        mCount: cute.Tensor,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ):
        mQ, mK, mV = (
            _rows_view(m, self.num_heads, self.head_dim) for m in (mQ, mK, mV)
        )
        # out is always our own contiguous tensor: static strides keep the row-store address math 32-bit.
        mO = _compact_view(mO, self.num_heads, self.head_dim)
        q = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[0, 2, 1]))
        k = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[0, 2, 1]))
        v = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[2, 0, 1]))

        cta_group = tcgen05.CtaGroup.ONE
        qk_mma = sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            cta_group,
            self.qk_tiler[:2],
        )
        pv_mma = sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.MN,
            Float32,
            cta_group,
            self.pv_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        # Separate TiledMma for the peeled last pair: an accumulate field set inside a loop can't be used after it.
        pv_mma_tail = sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.MN,
            Float32,
            cta_group,
            self.pv_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (qk_mma.thr_id.shape,)
        )

        q_sl = sm100_utils.make_smem_layout_a(
            qk_mma, self.qk_tiler, cutlass.BFloat16, self.q_stage
        )
        k_sl = sm100_utils.make_smem_layout_b(
            qk_mma, self.qk_tiler, cutlass.BFloat16, self.kv_stage
        )
        v_sl = sm100_utils.make_smem_layout_b(
            pv_mma, self.pv_tiler, cutlass.BFloat16, self.kv_stage
        )
        p_tl = sm100_utils.make_smem_layout_a(
            pv_mma, self.pv_tiler, cutlass.BFloat16, 1
        )
        g_tiler = (TILE_M, G_N, self.head_dim)
        g_mma = sm100_utils.make_trivial_tiled_mma(
            cutlass.BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            cta_group,
            g_tiler[:2],
        )
        # A: K rows [W, W + 128) of each K stage in place (W * D * 2 = 4 KB keeps the swizzle phase).
        ga_sl = sm100_utils.make_smem_layout_a(g_mma, g_tiler, cutlass.BFloat16, 1)
        ga_outer = cute.append(
            cute.select(ga_sl.outer, mode=[0, 1, 2]),
            cute.make_layout(self.kv_stage, stride=KV_N * self.head_dim),
        )
        gb_sl = sm100_utils.make_smem_layout_b(
            g_mma, g_tiler, cutlass.BFloat16, self.kv_stage
        )

        tma_op = cpasync.CopyBulkTensorTileG2SOp(cta_group)
        q_sl0 = cute.select(q_sl, mode=[0, 1, 2])
        k_sl0 = cute.select(k_sl, mode=[0, 1, 2])
        v_sl0 = cute.select(v_sl, mode=[0, 1, 2])
        tma_atom_q, tma_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, q, q_sl0, self.qk_tiler, qk_mma, cluster_layout_vmnk.shape
        )
        tma_atom_k, tma_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, k, k_sl0, self.qk_tiler, qk_mma, cluster_layout_vmnk.shape
        )
        tma_atom_v, tma_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, v, v_sl0, self.pv_tiler, pv_mma, cluster_layout_vmnk.shape
        )
        self.q_bytes = cute.size_in_bytes(cutlass.BFloat16, q_sl0)
        self.k_bytes = cute.size_in_bytes(cutlass.BFloat16, k_sl0)
        self.v_bytes = cute.size_in_bytes(cutlass.BFloat16, v_sl0)
        # The unit-table entry and q_g ride in the K stage, which the softmax WG holds until its global-row partial.
        plain_op = cpasync.CopyBulkTensorTileG2SOp()
        D = self.head_dim
        tab_v = cute.make_tensor(mTab.iterator, cute.select(mTab.layout, mode=[1, 0]))
        qg_v = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 0, 1]))
        tma_atom_tab, tma_tab = cpasync.make_tiled_tma_atom(
            plain_op, tab_v, cute.make_layout((4, 1)), (4, 1)
        )
        tma_atom_qg, tma_qg = cpasync.make_tiled_tma_atom(
            plain_op, qg_v, cute.make_layout((D, 1, 1)), (D, 1, 1)
        )
        self.k_tx_bytes = self.k_bytes + 4 * 4 + D * 2

        @cute.struct
        class SharedStorage:
            load_q_mbar: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_k_mbar: cute.struct.MemRange[Int64, self.kv_stage * 2]
            load_v_mbar: cute.struct.MemRange[Int64, self.kv_stage * 2]
            # TMA barriers of boundary V stages, one per unit of a pair (see the TMA warp).
            aux_mbar: cute.struct.MemRange[Int64, 2]
            # (full, empty) per softmax WG: WG s uses entries 2s, 2s + 1.
            mma_s_mbar: cute.struct.MemRange[Int64, 4]
            mma_o_mbar: cute.struct.MemRange[Int64, 4]
            tmem_holding_buf: cute.struct.MemRange[Int32, 1]
            g_scratch: cute.struct.Align[
                cute.struct.MemRange[Float32, 2 * SCR_SIZE], 16
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(q_sl)], 1024
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(k_sl)], 1024
            ]
            sV: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, cute.cosize(v_sl)], 1024
            ]
            sTab: cute.struct.Align[
                cute.struct.MemRange[Int32, 32 * self.kv_stage], 128
            ]
            sQg: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, G_N * D * self.kv_stage], 1024
            ]
            sOx: cute.struct.Align[
                cute.struct.MemRange[cutlass.BFloat16, 8 * OX_ROWS * D], 128
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            qk_mma,
            pv_mma,
            tma_atom_q,
            tma_q,
            tma_atom_k,
            tma_k,
            tma_atom_v,
            tma_v,
            mQ,
            mO,
            mLSE,
            mRow0,
            mInfo,
            mGrow,
            mPartO,
            mPartML,
            mCount,
            scale_log2,
            q_sl,
            k_sl,
            v_sl,
            p_tl,
            tma_atom_tab,
            tma_tab,
            tma_atom_qg,
            tma_qg,
            g_mma,
            ga_outer,
            gb_sl,
            pv_mma_tail,
        ).launch(
            grid=[self.grid, 1, 1],
            block=[THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(  # noqa: C901
        self,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ_t: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK_t: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mV_t: cute.Tensor,
        mQ: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mRow0: cute.Tensor,
        mInfo: cute.Tensor,
        mGrow: cute.Tensor,
        mPartO: cute.Tensor,
        mPartML: cute.Tensor,
        mCount: cute.Tensor,
        scale_log2: Float32,
        q_sl: cute.ComposedLayout,
        k_sl: cute.ComposedLayout,
        v_sl: cute.ComposedLayout,
        p_tl: cute.ComposedLayout,
        tma_atom_tab: cute.CopyAtom,
        mTab_t: cute.Tensor,
        tma_atom_qg: cute.CopyAtom,
        mQg_t: cute.Tensor,
        g_mma: cute.TiledMma,
        ga_outer: cute.Layout,
        gb_sl: cute.ComposedLayout,
        pv_mma_tail: cute.TiledMma,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        n_pairs = mCount[0]  # read on device: no host sync

        if warp_idx == LOAD_WARP:
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)
            cpasync.prefetch_descriptor(tma_atom_tab)
            cpasync.prefetch_descriptor(tma_atom_qg)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=_group(1),
            consumer_group=_group(1),
            tx_count=self.q_bytes,
            barrier_storage=storage.load_q_mbar.data_ptr(),
        ).make_participants()
        # K / V stages are freed by the MMA commit (1 arrival) and the softmax WG (128 arrivals).
        load_k_producer, load_k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=_group(1),
            consumer_group=_group(1 + WG_THREADS),
            tx_count=self.k_tx_bytes,
            barrier_storage=storage.load_k_mbar.data_ptr(),
        ).make_participants()
        _, load_v_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=_group(1),
            consumer_group=_group(1 + WG_THREADS),
            tx_count=self.v_bytes,
            barrier_storage=storage.load_v_mbar.data_ptr(),
        ).make_participants()
        mma_s0_producer, _ = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(WG_THREADS),
            barrier_storage=storage.mma_s_mbar.data_ptr(),
        ).make_participants()
        mma_s1_producer, _ = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(WG_THREADS),
            barrier_storage=storage.mma_s_mbar.data_ptr() + 2,
        ).make_participants()
        mma_o0_producer, _ = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(WG_THREADS),
            barrier_storage=storage.mma_o_mbar.data_ptr(),
        ).make_participants()
        mma_o1_producer, _ = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(WG_THREADS),
            barrier_storage=storage.mma_o_mbar.data_ptr() + 2,
        ).make_participants()

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.data_ptr(),
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=TMEM_ALLOC_BAR_ID, num_threads=2 * WG_THREADS + 32
            ),
            allocator_warp_id=SOFTMAX0_WARPS[0],
        )
        aux_bar = storage.aux_mbar.data_ptr()
        if warp_idx == LOAD_WARP:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(aux_bar, 1)
                cute.arch.mbarrier_init(aux_bar + 1, 1)

        cute.arch.mbarrier_init_fence()
        pipeline.NamedBarrier(
            barrier_id=CTA_SYNC_BAR_ID, num_threads=THREADS
        ).arrive_and_wait()

        sQ = storage.sQ.get_tensor(q_sl.outer, swizzle=q_sl.inner)
        sK = storage.sK.get_tensor(k_sl.outer, swizzle=k_sl.inner)
        sV = storage.sV.get_tensor(v_sl.outer, swizzle=v_sl.inner)
        # Raw view of the staged V tiles for the global-row reads (SW128 permutes 16-byte chunks within a key row).
        D = self.head_dim
        assert D == 64
        assert cute.cosize(k_sl.outer) == self.kv_stage * KV_N * D
        assert cute.cosize(v_sl.outer) == self.kv_stage * KV_N * D
        sV_pairs = cute.make_tensor(
            storage.sV.data_ptr(),
            cute.make_layout((self.kv_stage * KV_N * 32, 2), stride=(2, 1)),
        )
        sV_chunks = cute.make_tensor(
            storage.sV.data_ptr(),
            cute.make_layout((self.kv_stage * KV_N * 8, 8), stride=(8, 1)),
        )
        scratch = storage.g_scratch.get_tensor(cute.make_layout(2 * SCR_SIZE))
        sOx_chunks = cute.make_tensor(
            storage.sOx.data_ptr(),
            cute.make_layout((8 * OX_ROWS * 8, 8), stride=(8, 1)),
        )
        sTab = storage.sTab.get_tensor(
            cute.make_layout((4, 1, self.kv_stage), stride=(1, 4, 32))
        )
        # q_g goes in row 0 of the 16-row B tile (row 0 is unswizzled).
        sQg = storage.sQg.get_tensor(
            cute.make_layout((D, 1, 1, self.kv_stage), stride=(1, D, D, G_N * D))
        )
        k_empty = storage.load_k_mbar.data_ptr() + self.kv_stage
        v_full = storage.load_v_mbar.data_ptr()
        v_empty = v_full + self.kv_stage

        qk_thr = qk_mma.get_slice(0)
        pv_thr = pv_mma.get_slice(0)
        tSrQ = qk_thr.make_fragment_A(sQ)
        tSrK = qk_thr.make_fragment_B(sK)
        tOrV = pv_thr.make_fragment_B(sV)
        tStS_fake = qk_thr.make_fragment_C(
            qk_thr.partition_shape_C((self.qk_tiler[0], self.qk_tiler[1]))
        )
        tOtO_fake = pv_thr.make_fragment_C(
            pv_thr.partition_shape_C((self.pv_tiler[0], self.pv_tiler[1]))
        )
        g_thr = g_mma.get_slice(0)
        tGrK = g_thr.make_fragment_A(
            cute.make_tensor(sK.iterator + WINDOW * D, ga_outer)
        )
        tGrQg = g_thr.make_fragment_B(
            storage.sQg.get_tensor(gb_sl.outer, swizzle=gb_sl.inner)
        )
        tSg_fake = g_thr.make_fragment_C(g_thr.partition_shape_C((TILE_M, G_N)))

        # ---- TMA warp
        if warp_idx == LOAD_WARP:
            lane = cute.arch.lane_idx()
            zero8 = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            zero8.fill(0.0)
            vcnt = Int32(0)
            aux_phase = Int32(0)  # bit s: phase of aux barrier s
            prev = Int32(-1)
            # V rows of other sequences (before a first tile, past the last valid row) are zeroed here, so inf / NaN
            # there cannot reach a unit through 0 * x. Such a stage lands on aux barrier s instead of its full
            # barrier and is zeroed and released after the next pair's Q / K loads are issued: the MMA warp reads
            # those only after this pair's V, and the V TMA has landed by then. One extra iteration drains the last
            # pair.
            for p in cutlass.range(bid, n_pairs + nblk, nblk, unroll=1):
                if p < n_pairs:
                    for s in cutlass.range_constexpr(2):
                        u = 2 * p + s
                        row0 = mRow0[u]
                        h = mInfo[u] >> INFO_HEAD_SHIFT
                        gQ = cute.flat_divide(
                            cute.domain_offset((row0, 0, 0), mQ_t),
                            cute.select(self.qk_tiler, mode=[0, 2]),
                        )
                        tQsQ, tQgQ = cpasync.tma_partition(
                            tma_atom_q,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sQ, 0, 3),
                            cute.group_modes(qk_thr.partition_A(gQ), 0, 3),
                        )
                        qh = load_q_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_q,
                            tQgQ[None, 0, 0, h],
                            tQsQ[None, qh.index],
                            tma_bar_ptr=qh.barrier,
                        )
                        gK = cute.flat_divide(
                            cute.domain_offset((row0 - WINDOW, 0, 0), mK_t),
                            cute.select(self.qk_tiler, mode=[1, 2]),
                        )
                        tKsK, tKgK = cpasync.tma_partition(
                            tma_atom_k,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sK, 0, 3),
                            cute.group_modes(qk_thr.partition_B(gK), 0, 3),
                        )
                        kh = load_k_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_k,
                            tKgK[None, 0, 0, h],
                            tKsK[None, kh.index],
                            tma_bar_ptr=kh.barrier,
                        )
                        # Same K stage (counted in its tx bytes).
                        gT = cute.flat_divide(mTab_t, (4, 1))
                        tsT, tgT = cpasync.tma_partition(
                            tma_atom_tab,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sTab, 0, 2),
                            cute.group_modes(gT, 0, 2),
                        )
                        cute.copy(
                            tma_atom_tab,
                            tgT[None, 0, u],
                            tsT[None, kh.index],
                            tma_bar_ptr=kh.barrier,
                        )
                        gG = cute.flat_divide(mQg_t, (D, 1, 1))
                        tsG, tgG = cpasync.tma_partition(
                            tma_atom_qg,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sQg, 0, 3),
                            cute.group_modes(gG, 0, 3),
                        )
                        cute.copy(
                            tma_atom_qg,
                            tgG[None, 0, mGrow[u], h],
                            tsG[None, kh.index],
                            tma_bar_ptr=kh.barrier,
                        )
                if prev >= 0:
                    for s in cutlass.range_constexpr(2):
                        info = mInfo[2 * prev + s]
                        vlo = Int32(0)
                        if (info >> INFO_FIRST_SHIFT) & 1 == 1:
                            vlo = Int32(WINDOW)
                        vhi = WINDOW + (info & INFO_NVALID_MASK)
                        if vlo > 0 or vhi < KV_N:
                            vi = (vcnt - 2 + s) % self.kv_stage
                            cute.arch.mbarrier_wait(
                                v_full + 2 * self.kv_stage + s, (aux_phase >> s) & 1
                            )
                            aux_phase = aux_phase ^ (1 << s)
                            for ch in cutlass.range(lane, vlo * 8, 32, unroll=1):
                                cute.autovec_copy(
                                    zero8, sV_chunks[vi * (KV_N * 8) + ch, None]
                                )
                            for ch in cutlass.range(
                                vhi * 8 + lane, KV_N * 8, 32, unroll=1
                            ):
                                cute.autovec_copy(
                                    zero8, sV_chunks[vi * (KV_N * 8) + ch, None]
                                )
                            cute.arch.fence_proxy("async.shared", space="cta")
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(v_full + vi)
                if p < n_pairs:
                    for s in cutlass.range_constexpr(2):
                        u = 2 * p + s
                        row0 = mRow0[u]
                        info = mInfo[u]
                        h = info >> INFO_HEAD_SHIFT
                        gV = cute.flat_divide(
                            cute.domain_offset((0, row0 - WINDOW, 0), mV_t),
                            cute.select(self.pv_tiler, mode=[1, 2]),
                        )
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_atom_v,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sV, 0, 3),
                            cute.group_modes(pv_thr.partition_B(gV), 0, 3),
                        )
                        vi = vcnt % self.kv_stage
                        cute.arch.mbarrier_wait(
                            v_empty + vi, ((vcnt // self.kv_stage) % 2) ^ 1
                        )
                        vlo = Int32(0)
                        if (info >> INFO_FIRST_SHIFT) & 1 == 1:
                            vlo = Int32(WINDOW)
                        vhi = WINDOW + (info & INFO_NVALID_MASK)
                        bar_i = vi
                        if vlo > 0 or vhi < KV_N:
                            bar_i = Int32(2 * self.kv_stage + s)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                v_full + bar_i, self.v_bytes
                            )
                        cute.copy(
                            tma_atom_v,
                            tVgV[None, 0, 0, h],
                            tVsV[None, vi],
                            tma_bar_ptr=v_full + bar_i,
                        )
                        vcnt += 1
                    prev = p
            load_q_producer.tail()
            load_k_producer.tail()
            # Wait for the consumers to release the last V stage.
            vlast = vcnt + self.kv_stage - 1
            cute.arch.mbarrier_wait(
                v_empty + vlast % self.kv_stage, ((vlast // self.kv_stage) % 2) ^ 1
            )

        # ---- MMA warp
        if warp_idx == MMA_WARP:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            tStS = cute.make_tensor(tmem_ptr, tStS_fake.layout)
            tStS0 = cute.make_tensor(tStS.iterator + TMEM_S_OFF[0], tStS.layout)
            tStS1 = cute.make_tensor(tStS.iterator + TMEM_S_OFF[1], tStS.layout)
            tOtO0 = cute.make_tensor(tStS.iterator + TMEM_O_OFF[0], tOtO_fake.layout)
            tOtO1 = cute.make_tensor(tStS.iterator + TMEM_O_OFF[1], tOtO_fake.layout)
            tSg0 = cute.make_tensor(tStS.iterator + TMEM_SG_OFF[0], tSg_fake.layout)
            tSg1 = cute.make_tensor(tStS.iterator + TMEM_SG_OFF[1], tSg_fake.layout)
            tP = cute.make_tensor(tStS.iterator, p_tl.outer)
            tOrP = pv_thr.make_fragment_A(tP)[None, None, None, 0]
            tOrP0 = cute.make_tensor(tOrP.iterator + 2 * TMEM_S_OFF[0], tOrP.layout)
            tOrP1 = cute.make_tensor(tOrP.iterator + 2 * TMEM_S_OFF[1], tOrP.layout)
            n_kb_qk = cute.size(tSrQ, mode=[2])
            n_kb_pv = cute.size(tOrP0, mode=[2])

            if bid < n_pairs:
                # Issue order O0(p), S0(p + 1), O1(p), S1(p + 1): each WG's next S waits only on its own P.
                # The last pair is peeled.
                s0h = mma_s0_producer.acquire_and_advance()
                s1h = mma_s1_producer.acquire_and_advance()
                q0h = load_q_consumer.wait_and_advance()
                k0h = load_k_consumer.wait_and_advance()
                self.mma_s(
                    qk_mma,
                    g_mma,
                    tStS0,
                    tSg0,
                    tSrQ,
                    tSrK,
                    tGrK,
                    tGrQg,
                    q0h.index,
                    k0h.index,
                    n_kb_qk,
                )
                s0h.commit()
                q0h.release()
                k0h.release()
                q1h = load_q_consumer.wait_and_advance()
                k1h = load_k_consumer.wait_and_advance()
                self.mma_s(
                    qk_mma,
                    g_mma,
                    tStS1,
                    tSg1,
                    tSrQ,
                    tSrK,
                    tGrK,
                    tGrQg,
                    q1h.index,
                    k1h.index,
                    n_kb_qk,
                )
                s1h.commit()
                q1h.release()
                k1h.release()
                for _p in cutlass.range(bid, n_pairs - nblk, nblk, unroll=1):
                    v0h = load_v_consumer.wait_and_advance()
                    o0h = mma_o0_producer.acquire_and_advance()
                    s0h = mma_s0_producer.acquire_and_advance()
                    self.mma_o(pv_mma, tOtO0, tOrP0, tOrV, v0h.index, n_kb_pv)
                    o0h.commit()
                    v0h.release()
                    q0h = load_q_consumer.wait_and_advance()
                    k0h = load_k_consumer.wait_and_advance()
                    self.mma_s(
                        qk_mma,
                        g_mma,
                        tStS0,
                        tSg0,
                        tSrQ,
                        tSrK,
                        tGrK,
                        tGrQg,
                        q0h.index,
                        k0h.index,
                        n_kb_qk,
                    )
                    s0h.commit()
                    q0h.release()
                    k0h.release()
                    v1h = load_v_consumer.wait_and_advance()
                    o1h = mma_o1_producer.acquire_and_advance()
                    s1h = mma_s1_producer.acquire_and_advance()
                    self.mma_o(pv_mma, tOtO1, tOrP1, tOrV, v1h.index, n_kb_pv)
                    o1h.commit()
                    v1h.release()
                    q1h = load_q_consumer.wait_and_advance()
                    k1h = load_k_consumer.wait_and_advance()
                    self.mma_s(
                        qk_mma,
                        g_mma,
                        tStS1,
                        tSg1,
                        tSrQ,
                        tSrK,
                        tGrK,
                        tGrQg,
                        q1h.index,
                        k1h.index,
                        n_kb_qk,
                    )
                    s1h.commit()
                    q1h.release()
                    k1h.release()
                v0h = load_v_consumer.wait_and_advance()
                o0h = mma_o0_producer.acquire_and_advance()
                s0h = mma_s0_producer.acquire_and_advance()
                self.mma_o(pv_mma_tail, tOtO0, tOrP0, tOrV, v0h.index, n_kb_pv)
                o0h.commit()
                v0h.release()
                v1h = load_v_consumer.wait_and_advance()
                o1h = mma_o1_producer.acquire_and_advance()
                s1h = mma_s1_producer.acquire_and_advance()
                self.mma_o(pv_mma_tail, tOtO1, tOrP1, tOrV, v1h.index, n_kb_pv)
                o1h.commit()
                v1h.release()

        # ---- softmax WGs: both run one code copy, with the stage a runtime value
        s_bar0 = storage.mma_s_mbar.data_ptr()
        o_bar0 = storage.mma_o_mbar.data_ptr()
        if warp_idx < MMA_WARP:
            stage = cute.arch.make_warp_uniform(warp_idx // 4)
            tmem.allocate(TMEM_ALLOC_COLS)  # by warp SOFTMAX0_WARPS[0] only
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(Float32)
            self.softmax_wg(
                stage,
                tmem_ptr,
                tStS_fake,
                tOtO_fake,
                s_bar0 + 2 * stage,
                o_bar0 + 2 * stage,
                mQ,
                mO,
                mLSE,
                mPartO,
                mPartML,
                n_pairs,
                scale_log2,
                sV_pairs,
                scratch,
                k_empty,
                v_empty,
                sTab,
                tSg_fake,
                sOx_chunks,
            )
            pipeline.NamedBarrier(
                barrier_id=TMEM_DEALLOC_BAR_ID, num_threads=2 * WG_THREADS
            ).arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)
        return

    @cute.jit
    def mma_s(
        self,
        qk_mma: cute.TiledMma,
        g_mma: cute.TiledMma,
        tStS: cute.Tensor,
        tSg: cute.Tensor,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        tGrK: cute.Tensor,
        tGrQg: cute.Tensor,
        qi: Int32,
        ki: Int32,
        n_kb: cutlass.Constexpr,
    ):
        """S = Q K^T plus the global-row scores of the unit's own keys."""
        for kb in cutlass.range_constexpr(n_kb):
            qk_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
            cute.gemm(
                qk_mma, tStS, tSrQ[None, None, kb, qi], tSrK[None, None, kb, ki], tStS
            )
        for kb in cutlass.range_constexpr(n_kb):
            g_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
            cute.gemm(
                g_mma, tSg, tGrK[None, None, kb, ki], tGrQg[None, None, kb, ki], tSg
            )

    @cute.jit
    def mma_o(
        self,
        pv_mma: cute.TiledMma,
        tOtO: cute.Tensor,
        tOrP: cute.Tensor,
        tOrV: cute.Tensor,
        vi: Int32,
        n_kb: cutlass.Constexpr,
    ):
        for kb in cutlass.range_constexpr(n_kb):
            pv_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
            cute.gemm(
                pv_mma, tOtO, tOrP[None, None, kb], tOrV[None, None, kb, vi], tOtO
            )

    @cute.jit
    def softmax_wg(  # noqa: C901
        self,
        stage: Int32,
        tmem_ptr: cute.Pointer,
        tStS_fake: cute.Tensor,
        tOtO_fake: cute.Tensor,
        s_bar: cute.Pointer,
        o_bar: cute.Pointer,
        mQ: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        mPartO: cute.Tensor,
        mPartML: cute.Tensor,
        n_pairs: Int32,
        scale_log2: Float32,
        sV_pairs: cute.Tensor,
        scratch: cute.Tensor,
        k_empty: cute.Pointer,
        v_empty: cute.Pointer,
        sTab: cute.Tensor,
        tSg_fake: cute.Tensor,
        sOx_chunks: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        thr = tidx % WG_THREADS
        warp = cute.arch.make_warp_uniform((tidx // 32) % 4)
        lane = tidx % 32
        D = self.head_dim

        tStS = cute.make_tensor(
            tmem_ptr + (TMEM_S_OFF[0] + stage * (TMEM_S_OFF[1] - TMEM_S_OFF[0])),
            tStS_fake.layout,
        )
        tOtO = cute.make_tensor(
            tmem_ptr + (TMEM_O_OFF[0] + stage * (TMEM_O_OFF[1] - TMEM_O_OFF[0])),
            tOtO_fake.layout,
        )

        # Warp window: rows [32w, 32w + 32) x columns [32w, 32w + 64), as two 32-column halves (64 does not divide 160).
        half = WARP_COLS // 2
        win_layout = cute.composition(tStS.layout, cute.make_layout((TILE_M, half)))
        tSwin0 = cute.make_tensor(tStS.iterator + 32 * warp, win_layout)
        tSwin1 = cute.make_tensor(tStS.iterator + 32 * warp + half, win_layout)
        ld_s = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(half)), Float32
            ),
            tSwin0,
        )
        thr_ld_s = ld_s.get_slice(thr)
        tLDtS0 = thr_ld_s.partition_S(tSwin0)
        tLDtS1 = thr_ld_s.partition_S(tSwin1)
        tLDcS = thr_ld_s.partition_D(cute.make_identity_tensor((TILE_M, half)))

        # P (bf16) over S's first 80 columns in five 16-column blocks: blocks w, w + 1 hold the window, the rest zeros.
        pv_l = cute.composition(tStS.layout, cute.make_layout((TILE_M, WARP_COLS // 2)))
        pz_l = cute.composition(tStS.layout, cute.make_layout((TILE_M, 16)))
        st_pv = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(WARP_COLS // 2)),
                Float32,
            ),
            cute.make_tensor(tStS.iterator, pv_l),
        )
        st_pz = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(16)), Float32
            ),
            cute.make_tensor(tStS.iterator, pz_l),
        )
        thr_st_pv = st_pv.get_slice(thr)
        thr_st_pz = st_pz.get_slice(thr)
        tSTtPv = thr_st_pv.partition_D(
            cute.make_tensor(tStS.iterator + 16 * warp, pv_l)
        )
        tSTcPv = thr_st_pv.partition_S(
            cute.make_identity_tensor((TILE_M, WARP_COLS // 2))
        )
        zb0 = Int32(0)
        zb1 = Int32(1)
        zb2 = Int32(2)
        if warp <= 0:
            zb0 = Int32(2)
        if warp <= 1:
            zb1 = Int32(3)
        if warp <= 2:
            zb2 = Int32(4)
        tSTtPz0 = thr_st_pz.partition_D(
            cute.make_tensor(tStS.iterator + 16 * zb0, pz_l)
        )
        tSTtPz1 = thr_st_pz.partition_D(
            cute.make_tensor(tStS.iterator + 16 * zb1, pz_l)
        )
        tSTtPz2 = thr_st_pz.partition_D(
            cute.make_tensor(tStS.iterator + 16 * zb2, pz_l)
        )
        rPz = cute.make_rmem_tensor(
            thr_st_pz.partition_S(cute.make_identity_tensor((TILE_M, 16))).shape,
            Float32,
        )
        rPz.fill(0.0)

        tOld = cute.make_tensor(
            tOtO.iterator, cute.composition(tOtO.layout, cute.make_layout((TILE_M, D)))
        )
        ld_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(D)), Float32
            ),
            tOld,
        )
        thr_ld_o = ld_o.get_slice(thr)
        tLDtO = thr_ld_o.partition_S(tOld)
        tLDcO = thr_ld_o.partition_D(cute.make_identity_tensor((TILE_M, D)))

        gcol_l = cute.composition(tSg_fake.layout, cute.make_layout((TILE_M, 1)))
        tSg = cute.make_tensor(
            tmem_ptr + (TMEM_SG_OFF[0] + stage * (TMEM_SG_OFF[1] - TMEM_SG_OFF[0])),
            gcol_l,
        )
        ld_g = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(1)), Float32
            ),
            tSg,
        )
        thr_ld_g = ld_g.get_slice(thr)
        tLDtSg = thr_ld_g.partition_S(tSg)
        tLDcSg = thr_ld_g.partition_D(cute.make_identity_tensor((TILE_M, 1)))

        wg_bar_id = WG_BAR_ID[0] + stage * (WG_BAR_ID[1] - WG_BAR_ID[0])
        sb = stage * SCR_SIZE
        c = Int32(0)
        for p in cutlass.range(bid, n_pairs, nblk, unroll=1):
            u = 2 * p + stage
            kvi = (2 * c + stage) % self.kv_stage
            # S ready implies this unit's K stage (table entry, q_g) has landed.
            cute.arch.mbarrier_wait(s_bar, c % 2)
            row0 = sTab[0, 0, kvi]
            info = sTab[1, 0, kvi]
            nvalid = info & INFO_NVALID_MASK
            first = (info >> INFO_FIRST_SHIFT) & 1
            h = info >> INFO_HEAD_SHIFT
            # Last read of this unit's K stage.
            cute.arch.mbarrier_arrive(k_empty + kvi)
            # Valid window columns: [lane, lane + W]; warp 0 of a sequence's first tile starts at W.
            kmin = lane
            if first == 1 and warp == 0:
                kmin = Int32(WINDOW)
            kmax = lane + WINDOW

            rS0 = cute.make_rmem_tensor(tLDcS.shape, Float32)
            rS1 = cute.make_rmem_tensor(tLDcS.shape, Float32)
            rSg = cute.make_rmem_tensor(tLDcSg.shape, Float32)
            cute.copy(ld_s, tLDtS0, rS0)
            cute.copy(ld_s, tLDtS1, rS1)
            cute.copy(
                ld_g, tLDtSg, rSg
            )  # read before releasing S: the next MMA overwrites it
            rS0f = cute.make_tensor(rS0.iterator, cute.make_layout(half))
            rS1f = cute.make_tensor(rS1.iterator, cute.make_layout(half))
            rSf = cute.make_rmem_tensor((WARP_COLS,), Float32)
            for kk in cutlass.range_constexpr(half):
                rSf[kk] = rS0f[kk]
                rSf[half + kk] = rS1f[kk]
            # Mask on a scalar: a dynamic `if` on a register-tensor element selects over the whole tensor.
            for kk in cutlass.range_constexpr(WARP_COLS):
                sv = rSf[kk]
                if kk < kmin or kk > kmax:
                    sv = -Float32.inf
                rSf[kk] = sv
            row_max = Float32(rSf.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0))
            m2 = row_max * scale_log2
            rWin = cute.make_rmem_tensor(tSTcPv.shape, Float32)
            rWinb = cute.make_tensor(
                cute.recast_ptr(rWin.iterator, dtype=cutlass.BFloat16),
                cute.make_layout(WARP_COLS),
            )
            nm2 = -m2
            sum0 = Float32(0.0)
            sum1 = Float32(0.0)
            for kk in cutlass.range_constexpr(0, WARP_COLS, 2):
                t0, t1 = cute.arch.fma_packed_f32x2(
                    (rSf[kk], rSf[kk + 1]), (scale_log2, scale_log2), (nm2, nm2)
                )
                p0 = Float32(cute.math.exp2(t0, fastmath=True))
                p1 = Float32(cute.math.exp2(t1, fastmath=True))
                rSf[kk] = p0
                rSf[kk + 1] = p1
                sum0, sum1 = cute.arch.add_packed_f32x2((sum0, sum1), (p0, p1))
            row_sum = sum0 + sum1
            rWinb.store(rSf.load().to(cutlass.BFloat16))
            cute.copy(st_pv, rWin, tSTtPv)
            cute.copy(st_pz, rPz, tSTtPz0)
            cute.copy(st_pz, rPz, tSTtPz1)
            cute.copy(st_pz, rPz, tSTtPz2)
            cute.arch.fence_view_async_tmem_store()
            cute.arch.mbarrier_arrive(s_bar + 1)
            # Normalize O by the sum of the bf16 P the MMA used (more accurate); lse keeps the fp32 sum. bf16 -> f32 via
            # integer ops: scalar conversions compete with the exp2s.
            rWinI = cute.make_tensor(
                cute.recast_ptr(rWin.iterator, dtype=Int32),
                cute.make_layout(WARP_COLS // 2),
            )
            rWideI = cute.make_rmem_tensor((WARP_COLS,), Int32)
            rWideF = cute.make_tensor(
                cute.recast_ptr(rWideI.iterator, dtype=Float32),
                cute.make_layout(WARP_COLS),
            )
            for i in cutlass.range_constexpr(WARP_COLS // 2):
                w = rWinI[i]
                rWideI[2 * i] = w << 16
                rWideI[2 * i + 1] = w & Int32(-65536)
            psum0 = Float32(0.0)
            psum1 = Float32(0.0)
            for kk in cutlass.range_constexpr(0, WARP_COLS, 2):
                psum0, psum1 = cute.arch.add_packed_f32x2(
                    (psum0, psum1), (rWideF[kk], rWideF[kk + 1])
                )
            p_sum = psum0 + psum1

            cute.arch.mbarrier_wait(o_bar, c % 2)
            rO = cute.make_rmem_tensor(tLDcO.shape, Float32)
            cute.copy(ld_o, tLDtO, rO)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.mbarrier_arrive(o_bar + 1)
            rOf = cute.make_tensor(rO.iterator, cute.make_layout(D))
            inv = Float32(1.0) / p_sum
            rOb = cute.make_rmem_tensor((D,), cutlass.BFloat16)
            for d in cutlass.range_constexpr(0, D, 2):
                o0, o1 = cute.arch.mul_packed_f32x2((rOf[d], rOf[d + 1]), (inv, inv))
                rOf[d] = o0
                rOf[d + 1] = o1
            rOb.store(rOf.load().to(cutlass.BFloat16))
            if thr < nvalid:
                mLSE[h, row0 + thr] = cute.math.log(row_sum, fastmath=True) + m2 * LN2
            # O rows via a per-warp smem transpose: whole 128-byte rows per store; rows >= nvalid are not written.
            rOb8 = cute.make_tensor(
                rOb.iterator, cute.make_layout((8, 8), stride=(8, 1))
            )
            ob = (stage * 4 + warp) * (OX_ROWS * 8)
            rx = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            xc = lane % 8
            for rd in cutlass.range_constexpr(32 // OX_ROWS):
                if lane // OX_ROWS == rd:
                    xr = lane % OX_ROWS
                    for cc in cutlass.range_constexpr(8):
                        cute.autovec_copy(
                            rOb8[cc, None],
                            sOx_chunks[ob + xr * 8 + (cc ^ (xr % 8)), None],
                        )
                cute.arch.sync_warp()
                for i in cutlass.range_constexpr(OX_ROWS * 8 // 32):
                    xr = lane // 8 + 4 * i
                    cute.autovec_copy(
                        sOx_chunks[ob + xr * 8 + (xc ^ (xr % 8)), None], rx
                    )
                    trow = 32 * warp + OX_ROWS * rd + xr
                    if trow < nvalid:
                        cute.autovec_copy(
                            rx,
                            cute.make_tensor(
                                mO[row0 + trow, h, None].iterator
                                + cute.assume(8 * xc, divby=8),
                                cute.make_layout(8),
                            ),
                        )
                cute.arch.sync_warp()

            # Global-row partial over this unit's own keys (K / V rows [W, W + nvalid)).
            sg2 = rSg[0] * scale_log2
            if thr >= nvalid:
                sg2 = -Float32.inf
            mw = sg2
            for off in cutlass.range_constexpr(5):
                mw = cute.arch.fmax(
                    mw, cute.arch.shuffle_sync_bfly(mw, offset=1 << off)
                )
            mw_safe = mw
            if mw == -Float32.inf:
                mw_safe = Float32(0.0)
            pj = cute.math.exp2(sg2 - mw_safe, fastmath=True)
            lw = pj
            for off in cutlass.range_constexpr(5):
                lw = lw + cute.arch.shuffle_sync_bfly(lw, offset=1 << off)
            v_row0 = kvi * KV_N + WINDOW + 32 * warp
            o0 = Float32(0.0)
            o1 = Float32(0.0)
            rv = cute.make_rmem_tensor((2,), cutlass.BFloat16)
            for kk in cutlass.range_constexpr(32):
                pk = cute.arch.shuffle_sync(pj, kk)
                cute.autovec_copy(
                    sV_pairs[
                        (v_row0 + kk) * 32 + (((lane // 4) ^ (kk % 8)) * 4) + lane % 4,
                        None,
                    ],
                    rv,
                )
                o0 += pk * Float32(rv[0])
                o1 += pk * Float32(rv[1])
            cute.arch.mbarrier_arrive(v_empty + kvi)
            scratch[sb + SCR_O + warp * D + 2 * lane] = o0
            scratch[sb + SCR_O + warp * D + 2 * lane + 1] = o1
            if lane == 0:
                scratch[sb + SCR_MAX + warp] = mw
                scratch[sb + SCR_SUM + warp] = lw
            cute.arch.barrier(barrier_id=wg_bar_id, number_of_threads=WG_THREADS)
            if thr < D:
                gm = cute.arch.fmax(
                    cute.arch.fmax(
                        scratch[sb + SCR_MAX + 0], scratch[sb + SCR_MAX + 1]
                    ),
                    cute.arch.fmax(
                        scratch[sb + SCR_MAX + 2], scratch[sb + SCR_MAX + 3]
                    ),
                )
                gm_safe = gm
                if gm == -Float32.inf:
                    gm_safe = Float32(0.0)
                gl = Float32(0.0)
                go = Float32(0.0)
                for w in cutlass.range_constexpr(4):
                    sc = cute.math.exp2(
                        scratch[sb + SCR_MAX + w] - gm_safe, fastmath=True
                    )
                    gl += scratch[sb + SCR_SUM + w] * sc
                    go += scratch[sb + SCR_O + w * D + thr] * sc
                mPartO[u * D + thr] = go
                if thr == 0:
                    mPartML[2 * u] = gm
                    mPartML[2 * u + 1] = gl
            c += 1


class _HstuGlobalCombine:
    """Merges the per-unit global-row partials (log2 units) into each last row's out and lse."""

    def __init__(self, head_dim: int, num_heads: int) -> None:
        self.head_dim = head_dim
        self.num_heads = num_heads

    @cute.jit
    def __call__(
        self,
        mPartO: cute.Tensor,
        mPartML: cute.Tensor,
        mSeqQt0: cute.Tensor,
        mSeqNq: cute.Tensor,
        mSeqG: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
        stream: cuda.CUstream,
    ):
        n_seq = cute.size(mSeqG, mode=[0])
        mO = _compact_view(mO, self.num_heads, self.head_dim)
        self.kernel(mPartO, mPartML, mSeqQt0, mSeqNq, mSeqG, mO, mLSE).launch(
            grid=[n_seq * self.num_heads, 1, 1],
            block=[self.head_dim, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mPartO: cute.Tensor,
        mPartML: cute.Tensor,
        mSeqQt0: cute.Tensor,
        mSeqNq: cute.Tensor,
        mSeqG: cute.Tensor,
        mO: cute.Tensor,
        mLSE: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        H = self.num_heads
        D = self.head_dim
        b = bid // H
        h = bid % H
        qt0 = mSeqQt0[b]
        nq = mSeqNq[b]
        g = mSeqG[b]
        gmax = -Float32.inf
        for kq in cutlass.range(nq, unroll=1):
            gmax = cute.arch.fmax(gmax, mPartML[2 * ((qt0 + kq) * H + h)])
        gsum = Float32(0.0)
        acc = Float32(0.0)
        for kq in cutlass.range(nq, unroll=1):
            u = (qt0 + kq) * H + h
            w = cute.math.exp2(mPartML[2 * u] - gmax, fastmath=True)
            gsum += mPartML[2 * u + 1] * w
            acc += mPartO[u * D + tidx] * w
        if nq > 0:
            mO[g, h, tidx] = (acc / gsum).to(cutlass.BFloat16)
            if tidx == 0:
                mLSE[h, g] = (gmax + cute.math.log2(gsum, fastmath=True)) * LN2


# ---- backward
# Unit = 96 owned keys [n0, n0 + 96) of one head: one 128 x 128 keys-as-rows block, keys [n0 - 32, n0 + 96) x
# queries [n0, n0 + 128), so every dq / dk / dv row has one owner (deterministic, no atomics).
# Global row g: dv_j += p_j dO_g and dk_j += alpha ds_j q_g in the epilogue; ds_j goes into the unused dS row 127, so
# the dQ MMA yields the per-unit partial sum_j ds_j k_j, summed by _HstuBwdGlobalCombine. The band masks g (lse = +inf).
BWD_OWN = 96
BWD_T = BWD_OWN + WINDOW
BWD_WARP_COLS = 64
BWD_COMPUTE_WARPS = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
)
BWD_COMPUTE_THREADS = 32 * len(BWD_COMPUTE_WARPS)
BWD_MMA_WARP = 8
BWD_LOAD_WARP = 9
BWD_THREADS = 32 * 10
BWD_TMEM_S = 0
BWD_TMEM_DP = 128
BWD_TMEM_DV = 256
BWD_TMEM_DK = 320
BWD_TMEM_DQ = 384
BWD_LO_OFF = 64  # P^T / dS^T bf16 lo parts
# Global-row scores k_j . q_g and v_j . dO_g: two M=128 x N=16 MMAs (q_g / dO_g in row 0 of their B tiles).
BWD_G_N = 16
BWD_TMEM_SG = 448
BWD_TMEM_DPG = 464
BWD_BAR_WG = 4
BWD_GX_ROWS = 16
# Compute-WG fp32 scratch, double buffered: lse * log2e [128] | D [128].
BWD_SCR = 2 * BWD_T
# The lse TMA box start must be 16-byte aligned: start at h * T + n0 rounded down to a multiple of 4, load 4 extra.
BWD_LSE_BOX = BWD_T + 4
BWD_LSE_STAGE = 160


class _HstuLocalAttnBwdWin:
    def __init__(
        self, head_dim: int, num_heads: int, grid: int, global_row: bool = False
    ) -> None:
        assert head_dim == 64
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.grid = grid
        self.stages = 2
        self.global_row = global_row
        self.g_rows = BWD_G_N if global_row else 1

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdQ: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mRow0: cute.Tensor,
        mInfo: cute.Tensor,
        mTab: cute.Tensor,
        mCount: cute.Tensor,
        scale_log2: Float32,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            mQ,
            mK,
            mV,
            mO,
            mdO,
            mLSE,
            mdQ,
            mdK,
            mdV,
            mRow0,
            mInfo,
            mTab,
            mCount,
            scale_log2,
            alpha,
            stream,
            None,
            None,
        )

    @cute.jit
    def _launch(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdQ: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mRow0: cute.Tensor,
        mInfo: cute.Tensor,
        mTab: cute.Tensor,
        mCount: cute.Tensor,
        scale_log2: Float32,
        alpha: Float32,
        stream: cuda.CUstream,
        mGrow: Optional[cute.Tensor],
        mPartDQ: Optional[cute.Tensor],
    ):
        D = self.head_dim
        bf16 = cutlass.BFloat16
        one = tcgen05.CtaGroup.ONE
        KM = tcgen05.OperandMajorMode.K
        MN = tcgen05.OperandMajorMode.MN
        mQ, mK, mV, mO, mdO, mdQ, mdK, mdV = (
            _rows_view(m, self.num_heads, D)
            for m in (mQ, mK, mV, mO, mdO, mdQ, mdK, mdV)
        )
        q = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[0, 2, 1]))
        k = cute.make_tensor(mK.iterator, cute.select(mK.layout, mode=[0, 2, 1]))
        v = cute.make_tensor(mV.iterator, cute.select(mV.layout, mode=[0, 2, 1]))
        do = cute.make_tensor(mdO.iterator, cute.select(mdO.layout, mode=[0, 2, 1]))
        o = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[0, 2, 1]))

        s_tiler = (BWD_T, BWD_T, D)
        g_tiler = (BWD_T, D, BWD_T)
        s_mma = sm100_utils.make_trivial_tiled_mma(
            bf16, KM, KM, Float32, one, s_tiler[:2]
        )
        kv_mma = sm100_utils.make_trivial_tiled_mma(
            bf16, KM, MN, Float32, one, g_tiler[:2], tcgen05.OperandSource.TMEM
        )
        dq_mma = sm100_utils.make_trivial_tiled_mma(
            bf16, MN, MN, Float32, one, g_tiler[:2]
        )
        vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (s_mma.thr_id.shape,))
        g16_mma, g16_sl = None, None
        if cutlass.const_expr(self.global_row):
            g16_tiler = (BWD_T, BWD_G_N, D)
            g16_mma = sm100_utils.make_trivial_tiled_mma(
                bf16, KM, KM, Float32, one, g16_tiler[:2]
            )
            g16_sl = sm100_utils.make_smem_layout_b(
                g16_mma, g16_tiler, bf16, self.stages
            )

        a_sl = sm100_utils.make_smem_layout_a(s_mma, s_tiler, bf16, self.stages)
        b_sl = sm100_utils.make_smem_layout_b(s_mma, s_tiler, bf16, self.stages)
        bmn_sl = sm100_utils.make_smem_layout_b(kv_mma, g_tiler, bf16, self.stages)
        ds_sl = sm100_utils.make_smem_layout_a(dq_mma, g_tiler, bf16, 1)
        p_tl = sm100_utils.make_smem_layout_a(kv_mma, g_tiler, bf16, 1)

        tma_op = cpasync.CopyBulkTensorTileG2SOp(one)
        a_sl0 = cute.select(a_sl, mode=[0, 1, 2])
        b_sl0 = cute.select(b_sl, mode=[0, 1, 2])
        tma_atom_k, tma_k = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, k, a_sl0, s_tiler, s_mma, vmnk.shape
        )
        tma_atom_v, tma_v = cute.nvgpu.make_tiled_tma_atom_A(
            tma_op, v, a_sl0, s_tiler, s_mma, vmnk.shape
        )
        tma_atom_q, tma_q = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, q, b_sl0, s_tiler, s_mma, vmnk.shape
        )
        tma_atom_do, tma_do = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, do, b_sl0, s_tiler, s_mma, vmnk.shape
        )
        tma_atom_o, tma_o = cute.nvgpu.make_tiled_tma_atom_B(
            tma_op, o, b_sl0, s_tiler, s_mma, vmnk.shape
        )
        plain_op = cpasync.CopyBulkTensorTileG2SOp()
        tab = cute.make_tensor(mTab.iterator, cute.select(mTab.layout, mode=[1, 0]))
        # lse as a flat (H * T, 1) tensor: a (T, H) view's T * 4-byte stride is not 16-byte aligned in general.
        lse_n = mLSE.shape[0] * mLSE.shape[1]
        lse_v = cute.make_tensor(
            mLSE.iterator,
            cute.make_layout((lse_n, 1), stride=(1, (lse_n + 3) // 4 * 4)),
        )
        tma_atom_tab, tma_tab = cpasync.make_tiled_tma_atom(
            plain_op, tab, cute.make_layout((4, 1)), (4, 1)
        )
        tma_atom_lse, tma_lse = cpasync.make_tiled_tma_atom(
            plain_op, lse_v, cute.make_layout((BWD_LSE_BOX, 1)), (BWD_LSE_BOX, 1)
        )
        self.tile_bytes = cute.size_in_bytes(bf16, a_sl0)
        self.tx_bytes = 5 * self.tile_bytes + 4 * 4 + BWD_LSE_BOX * 4
        tma_atom_qg, tma_qg, tma_atom_dog, tma_dog, tma_atom_og, tma_og = (
            None,
            None,
            None,
            None,
            None,
            None,
        )
        tma_atom_lseg, tma_lseg = None, None
        if cutlass.const_expr(self.global_row):
            row_l = cute.make_layout((D, 1, 1))
            qg_v = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, mode=[2, 0, 1]))
            dog_v = cute.make_tensor(
                mdO.iterator, cute.select(mdO.layout, mode=[2, 0, 1])
            )
            og_v = cute.make_tensor(mO.iterator, cute.select(mO.layout, mode=[2, 0, 1]))
            tma_atom_qg, tma_qg = cpasync.make_tiled_tma_atom(
                plain_op, qg_v, row_l, (D, 1, 1)
            )
            tma_atom_dog, tma_dog = cpasync.make_tiled_tma_atom(
                plain_op, dog_v, row_l, (D, 1, 1)
            )
            tma_atom_og, tma_og = cpasync.make_tiled_tma_atom(
                plain_op, og_v, row_l, (D, 1, 1)
            )
            tma_atom_lseg, tma_lseg = cpasync.make_tiled_tma_atom(
                plain_op, lse_v, cute.make_layout((4, 1)), (4, 1)
            )
            self.tx_bytes = self.tx_bytes + 3 * D * 2 + 4 * 4

        @cute.struct
        class SharedStorage:
            load_mbar: cute.struct.MemRange[Int64, self.stages * 2]
            # The load warp's own TMA barrier for boundary stages (see the TMA warp).
            aux_mbar: cute.struct.MemRange[Int64, 1]
            mma_s_mbar: cute.struct.MemRange[Int64, 2]
            mma_g_mbar: cute.struct.MemRange[Int64, 2]
            mma_d_mbar: cute.struct.MemRange[Int64, 2]
            mma_q_mbar: cute.struct.MemRange[Int64, 2]
            tmem_holding_buf: cute.struct.MemRange[Int32, 1]
            scr: cute.struct.Align[cute.struct.MemRange[Float32, 2 * BWD_SCR], 16]
            sK: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(a_sl)], 1024]
            sV: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(a_sl)], 1024]
            sQ: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(b_sl)], 1024]
            sdO: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(b_sl)], 1024]
            sO: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(b_sl)], 1024]
            sTab: cute.struct.Align[cute.struct.MemRange[Int32, 32 * self.stages], 128]
            sLse: cute.struct.Align[
                cute.struct.MemRange[Float32, BWD_LSE_STAGE * self.stages], 128
            ]
            sdS: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(ds_sl)], 1024]
            sQg: cute.struct.Align[
                cute.struct.MemRange[bf16, self.g_rows * D * self.stages], 1024
            ]
            sdOg: cute.struct.Align[
                cute.struct.MemRange[bf16, self.g_rows * D * self.stages], 1024
            ]
            sOg: cute.struct.Align[cute.struct.MemRange[bf16, D * self.stages], 128]
            sLseG: cute.struct.Align[
                cute.struct.MemRange[Float32, 32 * self.stages], 128
            ]
            gscr: cute.struct.Align[cute.struct.MemRange[Float32, 4 * D + 2], 16]
            pdq: cute.struct.Align[cute.struct.MemRange[Float32, 2 * D], 16]
            sGx: cute.struct.Align[
                cute.struct.MemRange[bf16, 8 * BWD_GX_ROWS * (D // 2)], 128
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            s_mma,
            kv_mma,
            dq_mma,
            tma_atom_k,
            tma_k,
            tma_atom_v,
            tma_v,
            tma_atom_q,
            tma_q,
            tma_atom_do,
            tma_do,
            tma_atom_o,
            tma_o,
            tma_atom_tab,
            tma_tab,
            tma_atom_lse,
            tma_lse,
            mLSE,
            mdQ,
            mdK,
            mdV,
            mRow0,
            mInfo,
            mCount,
            scale_log2,
            alpha,
            a_sl,
            b_sl,
            bmn_sl,
            ds_sl,
            p_tl,
            tma_atom_qg,
            tma_qg,
            tma_atom_dog,
            tma_dog,
            tma_atom_og,
            tma_og,
            tma_atom_lseg,
            tma_lseg,
            mGrow,
            mPartDQ,
            g16_mma,
            g16_sl,
        ).launch(
            grid=[self.grid, 1, 1],
            block=[BWD_THREADS, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(  # noqa: C901
        self,
        s_mma: cute.TiledMma,
        kv_mma: cute.TiledMma,
        dq_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        mK_t: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mV_t: cute.Tensor,
        tma_atom_q: cute.CopyAtom,
        mQ_t: cute.Tensor,
        tma_atom_do: cute.CopyAtom,
        mdO_t: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        mO_t: cute.Tensor,
        tma_atom_tab: cute.CopyAtom,
        mTab_t: cute.Tensor,
        tma_atom_lse: cute.CopyAtom,
        mLse_t: cute.Tensor,
        mLSE: cute.Tensor,
        mdQ: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mRow0: cute.Tensor,
        mInfo: cute.Tensor,
        mCount: cute.Tensor,
        scale_log2: Float32,
        alpha: Float32,
        a_sl: cute.ComposedLayout,
        b_sl: cute.ComposedLayout,
        bmn_sl: cute.ComposedLayout,
        ds_sl: cute.ComposedLayout,
        p_tl: cute.ComposedLayout,
        tma_atom_qg: Optional[cute.CopyAtom],
        mQg_t: Optional[cute.Tensor],
        tma_atom_dog: Optional[cute.CopyAtom],
        mdOg_t: Optional[cute.Tensor],
        tma_atom_og: Optional[cute.CopyAtom],
        mOg_t: Optional[cute.Tensor],
        tma_atom_lseg: Optional[cute.CopyAtom],
        mLseG_t: Optional[cute.Tensor],
        mGrow: Optional[cute.Tensor],
        mPartDQ: Optional[cute.Tensor],
        g16_mma: Optional[cute.TiledMma],
        g16_sl: Optional[cute.ComposedLayout],
    ):
        D = self.head_dim
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        n_units = mCount[0]  # read on device: no host sync
        if warp_idx == BWD_LOAD_WARP:
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_v)
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_do)
            cpasync.prefetch_descriptor(tma_atom_o)
            cpasync.prefetch_descriptor(tma_atom_tab)
            cpasync.prefetch_descriptor(tma_atom_lse)
            if cutlass.const_expr(self.global_row):
                cpasync.prefetch_descriptor(tma_atom_qg)
                cpasync.prefetch_descriptor(tma_atom_dog)
                cpasync.prefetch_descriptor(tma_atom_og)
                cpasync.prefetch_descriptor(tma_atom_lseg)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        _, load_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.stages,
            producer_group=_group(1),
            consumer_group=_group(1),
            tx_count=self.tx_bytes,
            barrier_storage=storage.load_mbar.data_ptr(),
        ).make_participants()
        # Four MMA <-> compute hand-offs per unit: S^T, dP^T -> P^T -> dV (while dS is computed) -> dS^T, dS -> dK, dQ
        # (while dV is stored).
        mma_s_producer, mma_s_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(BWD_COMPUTE_THREADS),
            barrier_storage=storage.mma_s_mbar.data_ptr(),
        ).make_participants()
        mma_g_producer, mma_g_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(BWD_COMPUTE_THREADS),
            barrier_storage=storage.mma_g_mbar.data_ptr(),
        ).make_participants()
        mma_d_producer, mma_d_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=_group(BWD_COMPUTE_THREADS),
            consumer_group=_group(1),
            barrier_storage=storage.mma_d_mbar.data_ptr(),
        ).make_participants()
        mma_q_producer, mma_q_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=_group(1),
            consumer_group=_group(BWD_COMPUTE_THREADS),
            barrier_storage=storage.mma_q_mbar.data_ptr(),
        ).make_participants()
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.data_ptr(),
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=TMEM_ALLOC_BAR_ID, num_threads=BWD_COMPUTE_THREADS + 32
            ),
            allocator_warp_id=BWD_COMPUTE_WARPS[0],
        )
        aux_bar = storage.aux_mbar.data_ptr()
        if warp_idx == BWD_LOAD_WARP:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(aux_bar, 1)
        cute.arch.mbarrier_init_fence()
        pipeline.NamedBarrier(
            barrier_id=CTA_SYNC_BAR_ID, num_threads=BWD_THREADS
        ).arrive_and_wait()

        sK = storage.sK.get_tensor(a_sl.outer, swizzle=a_sl.inner)
        sV = storage.sV.get_tensor(a_sl.outer, swizzle=a_sl.inner)
        sQ = storage.sQ.get_tensor(b_sl.outer, swizzle=b_sl.inner)
        sdO = storage.sdO.get_tensor(b_sl.outer, swizzle=b_sl.inner)
        sO = storage.sO.get_tensor(b_sl.outer, swizzle=b_sl.inner)
        sTab = storage.sTab.get_tensor(
            cute.make_layout((4, 1, self.stages), stride=(1, 4, 32))
        )
        sLse = storage.sLse.get_tensor(
            cute.make_layout(
                (BWD_LSE_BOX, 1, self.stages), stride=(1, BWD_LSE_STAGE, BWD_LSE_STAGE)
            )
        )
        sdS = storage.sdS.get_tensor(ds_sl.outer, swizzle=ds_sl.inner)
        nst = self.stages
        gst = self.g_rows * D
        sQg = storage.sQg.get_tensor(
            cute.make_layout((D, 1, 1, nst), stride=(1, D, D, gst))
        )
        sdOg = storage.sdOg.get_tensor(
            cute.make_layout((D, 1, 1, nst), stride=(1, D, D, gst))
        )
        sOg = storage.sOg.get_tensor(
            cute.make_layout((D, 1, 1, nst), stride=(1, D, D, D))
        )
        sLseG = storage.sLseG.get_tensor(
            cute.make_layout((4, 1, nst), stride=(1, 32, 32))
        )
        # MN-major views of the same buffers (same physical layout).
        assert cute.cosize(bmn_sl.outer) == cute.cosize(a_sl.outer)
        sQ_mn = cute.make_tensor(sQ.iterator, bmn_sl.outer)
        sdO_mn = cute.make_tensor(sdO.iterator, bmn_sl.outer)
        sK_mn = cute.make_tensor(sK.iterator, bmn_sl.outer)

        # Build views here: the DSL cannot use the storage struct inside a dynamic `if`.
        bwd_scr = storage.scr.get_tensor(cute.make_layout(2 * BWD_SCR))
        sdS_chunks = cute.make_tensor(
            storage.sdS.data_ptr(), cute.make_layout((2 * BWD_T * 8, 8), stride=(8, 1))
        )
        sdO_chunks = cute.make_tensor(
            storage.sdO.data_ptr(),
            cute.make_layout((self.stages * BWD_T * 8, 8), stride=(8, 1)),
        )
        sO_chunks = cute.make_tensor(
            storage.sO.data_ptr(),
            cute.make_layout((self.stages * BWD_T * 8, 8), stride=(8, 1)),
        )
        sK_chunks, sV_chunks, sQ_chunks = (
            cute.make_tensor(
                t.data_ptr(),
                cute.make_layout((self.stages * BWD_T * 8, 8), stride=(8, 1)),
            )
            for t in (storage.sK, storage.sV, storage.sQ)
        )
        ld_full = storage.load_mbar.data_ptr()
        ld_empty = ld_full + self.stages
        sQg_chunks = cute.make_tensor(
            storage.sQg.data_ptr(),
            cute.make_layout((nst * self.g_rows * 8, 8), stride=(8, 1)),
        )
        sdOg_chunks = cute.make_tensor(
            storage.sdOg.data_ptr(),
            cute.make_layout((nst * self.g_rows * 8, 8), stride=(8, 1)),
        )
        sOg_chunks = cute.make_tensor(
            storage.sOg.data_ptr(), cute.make_layout((nst * 8, 8), stride=(8, 1))
        )
        gscr = storage.gscr.get_tensor(cute.make_layout(4 * D))
        pdq = storage.pdq.get_tensor(cute.make_layout(2 * D))
        sGx_chunks = cute.make_tensor(
            storage.sGx.data_ptr(),
            cute.make_layout((8 * BWD_GX_ROWS * 4, 8), stride=(8, 1)),
        )
        s_thr = s_mma.get_slice(0)
        kv_thr = kv_mma.get_slice(0)
        dq_thr = dq_mma.get_slice(0)
        tSrK = s_thr.make_fragment_A(sK)
        tSrV = s_thr.make_fragment_A(sV)
        tSrQ = s_thr.make_fragment_B(sQ)
        tSrdO = s_thr.make_fragment_B(sdO)
        tGrQ = kv_thr.make_fragment_B(sQ_mn)
        tGrdO = kv_thr.make_fragment_B(sdO_mn)
        tQrdS = dq_thr.make_fragment_A(sdS)
        tQrK = dq_thr.make_fragment_B(sK_mn)
        tS_fake = s_thr.make_fragment_C(s_thr.partition_shape_C((BWD_T, BWD_T)))
        tSg_fake, tGrK16, tGrV16, tGrQg, tGrdOg = None, None, None, None, None
        if cutlass.const_expr(self.global_row):
            g16_thr = g16_mma.get_slice(0)
            tGrK16 = g16_thr.make_fragment_A(sK)
            tGrV16 = g16_thr.make_fragment_A(sV)
            tGrQg = g16_thr.make_fragment_B(
                storage.sQg.get_tensor(g16_sl.outer, swizzle=g16_sl.inner)
            )
            tGrdOg = g16_thr.make_fragment_B(
                storage.sdOg.get_tensor(g16_sl.outer, swizzle=g16_sl.inner)
            )
            tSg_fake = g16_thr.make_fragment_C(
                g16_thr.partition_shape_C((BWD_T, BWD_G_N))
            )
        tG_fake = kv_thr.make_fragment_C(kv_thr.partition_shape_C((BWD_T, D)))
        tQ_fake = dq_thr.make_fragment_C(dq_thr.partition_shape_C((BWD_T, D)))

        # ---- TMA warp
        if warp_idx == BWD_LOAD_WARP:
            lane = cute.arch.lane_idx()
            zero8 = cute.make_rmem_tensor((8,), cutlass.BFloat16)
            zero8.fill(0.0)
            lcnt = Int32(0)
            aux_phase = Int32(0)
            for uu in cutlass.range(bid, n_units, nblk, unroll=1):
                n0 = mRow0[uu]
                info = mInfo[uu]
                h = info >> INFO_HEAD_SHIFT
                # Rows of other sequences (K / V before the start or past the end, Q / dO past the end) are zeroed
                # here, so inf / NaN there cannot reach this unit through 0 * x: such a stage lands on aux_mbar, gets
                # zeroed, and only then is released to the consumers. O, lse past the end are masked where read.
                li = lcnt % self.stages
                cute.arch.mbarrier_wait(ld_empty + li, ((lcnt // self.stages) % 2) ^ 1)
                rem = info & INFO_NVALID_MASK
                klo = Int32(0)
                if (info >> INFO_FIRST_SHIFT) & 1 == 1:
                    klo = Int32(WINDOW)
                bar_i = li
                if klo > 0 or rem < BWD_T:
                    bar_i = Int32(2 * self.stages)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        ld_full + bar_i, self.tx_bytes
                    )
                for which in cutlass.range_constexpr(5):
                    if cutlass.const_expr(which < 2):
                        atom = tma_atom_k if which == 0 else tma_atom_v
                        src = mK_t if which == 0 else mV_t
                        dst = sK if which == 0 else sV
                        g = cute.flat_divide(
                            cute.domain_offset((n0 - WINDOW, 0, 0), src),
                            cute.select((BWD_T, BWD_T, D), mode=[0, 2]),
                        )
                        tsS, tgS = cpasync.tma_partition(
                            atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(dst, 0, 3),
                            cute.group_modes(s_thr.partition_A(g), 0, 3),
                        )
                        cute.copy(
                            atom,
                            tgS[None, 0, 0, h],
                            tsS[None, li],
                            tma_bar_ptr=ld_full + bar_i,
                        )
                    else:
                        atom = (
                            tma_atom_q
                            if which == 2
                            else (tma_atom_do if which == 3 else tma_atom_o)
                        )
                        src = mQ_t if which == 2 else (mdO_t if which == 3 else mO_t)
                        dst = sQ if which == 2 else (sdO if which == 3 else sO)
                        g = cute.flat_divide(
                            cute.domain_offset((n0, 0, 0), src),
                            cute.select((BWD_T, BWD_T, D), mode=[1, 2]),
                        )
                        tsS, tgS = cpasync.tma_partition(
                            atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(dst, 0, 3),
                            cute.group_modes(s_thr.partition_B(g), 0, 3),
                        )
                        cute.copy(
                            atom,
                            tgS[None, 0, 0, h],
                            tsS[None, li],
                            tma_bar_ptr=ld_full + bar_i,
                        )
                gT = cute.flat_divide(mTab_t, (4, 1))
                tsT, tgT = cpasync.tma_partition(
                    tma_atom_tab,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sTab, 0, 2),
                    cute.group_modes(gT, 0, 2),
                )
                cute.copy(
                    tma_atom_tab,
                    tgT[None, 0, uu],
                    tsT[None, li],
                    tma_bar_ptr=ld_full + bar_i,
                )
                # Rows past the unit read neighbouring values; the compute WG masks them.
                lse0 = h * mLSE.shape[1] + n0
                gL = cute.flat_divide(
                    cute.domain_offset((lse0 - lse0 % 4, 0), mLse_t), (BWD_LSE_BOX, 1)
                )
                tsL, tgL = cpasync.tma_partition(
                    tma_atom_lse,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sLse, 0, 2),
                    cute.group_modes(gL, 0, 2),
                )
                cute.copy(
                    tma_atom_lse,
                    tgL[None, 0, 0],
                    tsL[None, li],
                    tma_bar_ptr=ld_full + bar_i,
                )
                if cutlass.const_expr(self.global_row):
                    gq = mGrow[uu]
                    for which in cutlass.range_constexpr(3):
                        atom = (tma_atom_qg, tma_atom_dog, tma_atom_og)[which]
                        src = (mQg_t, mdOg_t, mOg_t)[which]
                        dst = (sQg, sdOg, sOg)[which]
                        gG = cute.flat_divide(src, (D, 1, 1))
                        tsG, tgG = cpasync.tma_partition(
                            atom,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(dst, 0, 3),
                            cute.group_modes(gG, 0, 3),
                        )
                        cute.copy(
                            atom,
                            tgG[None, 0, gq, h],
                            tsG[None, li],
                            tma_bar_ptr=ld_full + bar_i,
                        )
                    lg0 = h * mLSE.shape[1] + gq
                    gLG = cute.flat_divide(
                        cute.domain_offset((lg0 - lg0 % 4, 0), mLseG_t), (4, 1)
                    )
                    tsLG, tgLG = cpasync.tma_partition(
                        tma_atom_lseg,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sLseG, 0, 2),
                        cute.group_modes(gLG, 0, 2),
                    )
                    cute.copy(
                        tma_atom_lseg,
                        tgLG[None, 0, 0],
                        tsLG[None, li],
                        tma_bar_ptr=ld_full + bar_i,
                    )
                if klo > 0 or rem < BWD_T:
                    cute.arch.mbarrier_wait(ld_full + bar_i, aux_phase)
                    aux_phase = aux_phase ^ 1
                    base = li * (BWD_T * 8)
                    for ch in cutlass.range(lane, klo * 8, 32, unroll=1):
                        cute.autovec_copy(zero8, sK_chunks[base + ch, None])
                        cute.autovec_copy(zero8, sV_chunks[base + ch, None])
                    for ch in cutlass.range(
                        (WINDOW + rem) * 8 + lane, BWD_T * 8, 32, unroll=1
                    ):
                        cute.autovec_copy(zero8, sK_chunks[base + ch, None])
                        cute.autovec_copy(zero8, sV_chunks[base + ch, None])
                    for ch in cutlass.range(rem * 8 + lane, BWD_T * 8, 32, unroll=1):
                        cute.autovec_copy(zero8, sQ_chunks[base + ch, None])
                        cute.autovec_copy(zero8, sdO_chunks[base + ch, None])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(ld_full + li)
                lcnt += 1
            # Wait for the consumers to release the last stage.
            llast = lcnt + self.stages - 1
            cute.arch.mbarrier_wait(
                ld_empty + llast % self.stages, ((llast // self.stages) % 2) ^ 1
            )

        # ---- MMA warp
        if warp_idx == BWD_MMA_WARP:
            tmem.wait_for_alloc()
            tptr = tmem.retrieve_ptr(Float32)
            tSt = cute.make_tensor(tptr + BWD_TMEM_S, tS_fake.layout)
            tdPt = cute.make_tensor(tptr + BWD_TMEM_DP, tS_fake.layout)
            tdVt = cute.make_tensor(tptr + BWD_TMEM_DV, tG_fake.layout)
            tdKt = cute.make_tensor(tptr + BWD_TMEM_DK, tG_fake.layout)
            tdQt = cute.make_tensor(tptr + BWD_TMEM_DQ, tQ_fake.layout)
            tA = kv_thr.make_fragment_A(cute.make_tensor(tptr, p_tl.outer))[
                None, None, None, 0
            ]
            tPa = cute.make_tensor(tA.iterator + 2 * BWD_TMEM_S, tA.layout)
            tdSa = cute.make_tensor(tA.iterator + 2 * BWD_TMEM_DP, tA.layout)
            tPalo = cute.make_tensor(
                tA.iterator + 2 * (BWD_TMEM_S + BWD_LO_OFF), tA.layout
            )
            tdSalo = cute.make_tensor(
                tA.iterator + 2 * (BWD_TMEM_DP + BWD_LO_OFF), tA.layout
            )
            n_kb_s = cute.size(tSrK, mode=[2])
            n_kb_g = cute.size(tPa, mode=[2])
            n_kb_q = cute.size(tQrdS, mode=[2])
            sh = mma_s_producer.acquire_and_advance()
            for _uu in cutlass.range(bid, n_units, nblk, unroll=1):
                lh = load_consumer.wait_and_advance()
                for kb in cutlass.range_constexpr(n_kb_s):
                    s_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        s_mma,
                        tSt,
                        tSrK[None, None, kb, lh.index],
                        tSrQ[None, None, kb, lh.index],
                        tSt,
                    )
                for kb in cutlass.range_constexpr(n_kb_s):
                    s_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        s_mma,
                        tdPt,
                        tSrV[None, None, kb, lh.index],
                        tSrdO[None, None, kb, lh.index],
                        tdPt,
                    )
                if cutlass.const_expr(self.global_row):
                    tSg = cute.make_tensor(tptr + BWD_TMEM_SG, tSg_fake.layout)
                    tdPg = cute.make_tensor(tptr + BWD_TMEM_DPG, tSg_fake.layout)
                    for kb in cutlass.range_constexpr(n_kb_s):
                        g16_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                        cute.gemm(
                            g16_mma,
                            tSg,
                            tGrK16[None, None, kb, lh.index],
                            tGrQg[None, None, kb, lh.index],
                            tSg,
                        )
                    for kb in cutlass.range_constexpr(n_kb_s):
                        g16_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                        cute.gemm(
                            g16_mma,
                            tdPg,
                            tGrV16[None, None, kb, lh.index],
                            tGrdOg[None, None, kb, lh.index],
                            tdPg,
                        )
                sh.commit()
                sh = mma_s_producer.acquire_and_advance()
                gh = mma_g_producer.acquire_and_advance()
                for kb in cutlass.range_constexpr(n_kb_g):
                    kv_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        kv_mma,
                        tdVt,
                        tPa[None, None, kb],
                        tGrdO[None, None, kb, lh.index],
                        tdVt,
                    )
                for kb in cutlass.range_constexpr(
                    n_kb_g
                ):  # + P_lo^T dO (P as a bf16 hi + lo pair)
                    kv_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(
                        kv_mma,
                        tdVt,
                        tPalo[None, None, kb],
                        tGrdO[None, None, kb, lh.index],
                        tdVt,
                    )
                gh.commit()
                dh = mma_d_consumer.wait_and_advance()
                qh = mma_q_producer.acquire_and_advance()
                for kb in cutlass.range_constexpr(n_kb_g):
                    kv_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        kv_mma,
                        tdKt,
                        tdSa[None, None, kb],
                        tGrQ[None, None, kb, lh.index],
                        tdKt,
                    )
                for kb in cutlass.range_constexpr(n_kb_g):  # + dS_lo^T Q
                    kv_mma.set(tcgen05.Field.ACCUMULATE, True)
                    cute.gemm(
                        kv_mma,
                        tdKt,
                        tdSalo[None, None, kb],
                        tGrQ[None, None, kb, lh.index],
                        tdKt,
                    )
                for kb in cutlass.range_constexpr(n_kb_q):
                    dq_mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                    cute.gemm(
                        dq_mma,
                        tdQt,
                        tQrdS[None, None, kb, 0],
                        tQrK[None, None, kb, lh.index],
                        tdQt,
                    )
                qh.commit()
                dh.release()
                lh.release()

        # ---- compute WGs
        if warp_idx < BWD_MMA_WARP:
            tmem.allocate(TMEM_ALLOC_COLS)
            tmem.wait_for_alloc()
            tptr = tmem.retrieve_ptr(Float32)
            self.compute_wg(
                tptr,
                tS_fake,
                tG_fake,
                tQ_fake,
                mma_s_consumer,
                mma_g_consumer,
                mma_d_producer,
                mma_q_consumer,
                mdQ,
                mdK,
                mdV,
                mLSE,
                n_units,
                scale_log2,
                alpha,
                bwd_scr,
                sdS_chunks,
                sdO_chunks,
                sO_chunks,
                sTab,
                sLse,
                sQg_chunks,
                sdOg_chunks,
                sOg_chunks,
                sLseG,
                gscr,
                pdq,
                mPartDQ,
                tSg_fake,
                sGx_chunks,
            )
            pipeline.NamedBarrier(
                barrier_id=TMEM_DEALLOC_BAR_ID, num_threads=BWD_COMPUTE_THREADS
            ).arrive_and_wait()
            tmem.relinquish_alloc_permit()
            tmem.free(tptr)
        return

    @cute.jit
    def compute_wg(  # noqa: C901
        self,
        tptr: cute.Pointer,
        tS_fake: cute.Tensor,
        tG_fake: cute.Tensor,
        tQ_fake: cute.Tensor,
        mma_s_consumer: pipeline.PipelineConsumer,
        mma_g_consumer: pipeline.PipelineConsumer,
        mma_d_producer: pipeline.PipelineProducer,
        mma_q_consumer: pipeline.PipelineConsumer,
        mdQ: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mLSE: cute.Tensor,
        n_units: Int32,
        scale_log2: Float32,
        alpha: Float32,
        scr: cute.Tensor,
        sdS_chunks: cute.Tensor,
        sdO_chunks: cute.Tensor,
        sO_chunks: cute.Tensor,
        sTab: cute.Tensor,
        sLse: cute.Tensor,
        sQg_chunks: cute.Tensor,
        sdOg_chunks: cute.Tensor,
        sOg_chunks: cute.Tensor,
        sLseG: cute.Tensor,
        gscr: cute.Tensor,
        pdq: cute.Tensor,
        mPartDQ: Optional[cute.Tensor],
        tSg_fake: Optional[cute.Tensor],
        sGx_chunks: cute.Tensor,
    ):
        # Warps q and q + 4 share TMEM lane quadrant q; half hf = warp // 4 takes S^T / dP^T columns [ws + 32 hf, +32)
        # and epilogue features [32 hf, +32).
        D = self.head_dim
        HC = BWD_WARP_COLS // 2
        HF = D // 2
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        nblk, _, _ = cute.arch.grid_dim()
        thr = tidx % WG_THREADS
        warp = cute.arch.make_warp_uniform(tidx // 32)
        q = warp % 4
        hf = warp // 4
        lane = tidx % 32
        wg_bar = pipeline.NamedBarrier(
            barrier_id=BWD_BAR_WG, num_threads=BWD_COMPUTE_THREADS
        )
        bf16 = cutlass.BFloat16

        tSt = cute.make_tensor(tptr + BWD_TMEM_S, tS_fake.layout)
        tdPt = cute.make_tensor(tptr + BWD_TMEM_DP, tS_fake.layout)
        # Visible columns of this quadrant: [ws, ws + 64); this half's: [cs, cs + 32).
        ws = Int32(0)
        if q >= 2:
            ws = 32 * (q - 1)
        cs = ws + HC * hf
        win = cute.composition(tS_fake.layout, cute.make_layout((BWD_T, HC)))
        ld32 = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(HC)), Float32
            ),
            cute.make_tensor(tSt.iterator, win),
        )
        thr_ld32 = ld32.get_slice(thr)
        tLs = thr_ld32.partition_S(cute.make_tensor(tSt.iterator + cs, win))
        tLdp = thr_ld32.partition_S(cute.make_tensor(tdPt.iterator + cs, win))
        cW = thr_ld32.partition_D(cute.make_identity_tensor((BWD_T, HC)))
        # P^T / dS^T (bf16) over the first 64 columns in four 16-column blocks: values in block vb + hf, zeros in zb.
        blk = cute.composition(tS_fake.layout, cute.make_layout((BWD_T, HC // 2)))
        st16 = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(HC // 2)), Float32
            ),
            cute.make_tensor(tSt.iterator, blk),
        )
        thr_st16 = st16.get_slice(thr)
        vb = ws // 32
        zb = Int32(0)
        if hf == 0:
            if vb == 0:
                zb = Int32(2)
        else:
            zb = Int32(3)
            if vb == 2:
                zb = Int32(1)
        tSTp_v = thr_st16.partition_D(cute.make_tensor(tSt.iterator + cs // 2, blk))
        tSTp_z = thr_st16.partition_D(cute.make_tensor(tSt.iterator + 16 * zb, blk))
        tSTds_v = thr_st16.partition_D(cute.make_tensor(tdPt.iterator + cs // 2, blk))
        tSTds_z = thr_st16.partition_D(cute.make_tensor(tdPt.iterator + 16 * zb, blk))
        # Lo parts over columns [64, 128) of S^T / dP^T (already read out).
        tSTplo_v = thr_st16.partition_D(
            cute.make_tensor(tSt.iterator + BWD_LO_OFF + cs // 2, blk)
        )
        tSTplo_z = thr_st16.partition_D(
            cute.make_tensor(tSt.iterator + BWD_LO_OFF + 16 * zb, blk)
        )
        tSTdslo_v = thr_st16.partition_D(
            cute.make_tensor(tdPt.iterator + BWD_LO_OFF + cs // 2, blk)
        )
        tSTdslo_z = thr_st16.partition_D(
            cute.make_tensor(tdPt.iterator + BWD_LO_OFF + 16 * zb, blk)
        )
        cP = thr_st16.partition_S(cute.make_identity_tensor((BWD_T, HC // 2)))
        rZ = cute.make_rmem_tensor(cP.shape, Float32)
        rZ.fill(0.0)
        grow_l = cute.composition(tG_fake.layout, cute.make_layout((BWD_T, HF)))
        ldg = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(HF)), Float32
            ),
            cute.make_tensor(tptr + BWD_TMEM_DV, grow_l),
        )
        thr_ldg = ldg.get_slice(thr)
        fo = cute.assume(
            HF * hf, divby=HF
        )  # divisibility keeps the row stores vectorized
        tLdV = thr_ldg.partition_S(cute.make_tensor(tptr + BWD_TMEM_DV + fo, grow_l))
        tLdK = thr_ldg.partition_S(cute.make_tensor(tptr + BWD_TMEM_DK + fo, grow_l))
        tLdQ = thr_ldg.partition_S(cute.make_tensor(tptr + BWD_TMEM_DQ + fo, grow_l))
        cG = thr_ldg.partition_D(cute.make_identity_tensor((BWD_T, HF)))

        zero8 = cute.make_rmem_tensor((8,), bf16)
        zero8.fill(0.0)
        tmp8 = cute.make_rmem_tensor((8,), bf16)
        rO = cute.make_rmem_tensor((D,), bf16)
        rdO = cute.make_rmem_tensor((D,), bf16)
        rO8 = cute.make_tensor(rO.iterator, cute.make_layout((8, 8), stride=(8, 1)))
        rdO8 = cute.make_tensor(rdO.iterator, cute.make_layout((8, 8), stride=(8, 1)))
        if cutlass.const_expr(self.global_row):
            gcol_l = cute.composition(tSg_fake.layout, cute.make_layout((BWD_T, 1)))
            ld1 = tcgen05.make_tmem_copy(
                cute.make_copy_atom(
                    tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(1)), Float32
                ),
                cute.make_tensor(tptr + BWD_TMEM_SG, gcol_l),
            )
            thr_ld1 = ld1.get_slice(thr)
            tLsg = thr_ld1.partition_S(cute.make_tensor(tptr + BWD_TMEM_SG, gcol_l))
            tLdpg = thr_ld1.partition_S(cute.make_tensor(tptr + BWD_TMEM_DPG, gcol_l))
            c1 = thr_ld1.partition_D(cute.make_identity_tensor((BWD_T, 1)))
        gch = self.g_rows * 8
        cnt = Int32(0)
        for uu in cutlass.range(bid, n_units, nblk, unroll=1):
            sb = (cnt % 2) * BWD_SCR
            sbg = (cnt % 2) * (2 * D)
            st = cnt % self.stages
            sh = mma_s_consumer.wait_and_advance()
            n0 = sTab[0, 0, st]
            info = sTab[1, 0, st]
            rem = info & INFO_NVALID_MASK
            first = (info >> INFO_FIRST_SHIFT) & 1
            h = info >> INFO_HEAD_SHIFT
            own = BWD_OWN
            if rem < own:
                own = rem
            key_own = Int32(0)
            if thr >= WINDOW and thr - WINDOW < own:
                key_own = Int32(1)
            # Read S^T / dP^T now: the P^T / dS^T stores below overwrite the pair's shared columns [0, 64).
            rS = cute.make_rmem_tensor(cW.shape, Float32)
            rdP = cute.make_rmem_tensor(cW.shape, Float32)
            cute.copy(ld32, tLs, rS)
            cute.copy(ld32, tLdp, rdP)
            if cutlass.const_expr(self.global_row):
                rsg = cute.make_rmem_tensor(c1.shape, Float32)
                rdpg = cute.make_rmem_tensor(c1.shape, Float32)
                cute.copy(ld1, tLsg, rsg)
                cute.copy(ld1, tLdpg, rdpg)
            cute.arch.fence_view_async_tmem_load()
            if hf == 1:
                # Columns past the unit get lse = +inf (and D = 0): other sequences' values (incl. NaN)
                # never reach P / dS.
                lsev = Float32(sLse[thr + (h * mLSE.shape[1] + n0) % 4, 0, st] * LOG2E)
                if thr >= rem:
                    lsev = Float32(float("inf"))
                if cutlass.const_expr(self.global_row):
                    if (
                        n0 + thr == sTab[2, 0, st]
                    ):  # global row: handled below, not by the band
                        lsev = Float32(float("inf"))
                scr[sb + thr] = lsev
                if cutlass.const_expr(self.global_row):
                    if thr < D:
                        gscr[sbg + thr] = sQg_chunks[st * gch + thr // 8, thr % 8].to(
                            Float32
                        )
                    else:
                        gscr[sbg + thr] = sdOg_chunks[
                            st * gch + (thr - D) // 8, (thr - D) % 8
                        ].to(Float32)
            else:
                orow = (st * BWD_T + thr) * 8
                for cc in cutlass.range_constexpr(8):
                    ci = orow + (cc ^ (lane % 8))
                    cute.autovec_copy(sO_chunks[ci, None], rO8[cc, None])
                    cute.autovec_copy(sdO_chunks[ci, None], rdO8[cc, None])
                dd = Float32(
                    (rO.load().to(Float32) * rdO.load().to(Float32)).reduce(
                        cute.ReductionOp.ADD, Float32(0.0), 0
                    )
                )
                if thr >= rem:
                    dd = Float32(0.0)
                scr[sb + BWD_T + thr] = dd
                if cutlass.const_expr(self.global_row):
                    if warp == 0:
                        d0 = 2 * lane
                        dgp = Float32(
                            sdOg_chunks[st * gch + d0 // 8, d0 % 8].to(Float32)
                            * sOg_chunks[st * 8 + d0 // 8, d0 % 8].to(Float32)
                            + sdOg_chunks[st * gch + d0 // 8, d0 % 8 + 1].to(Float32)
                            * sOg_chunks[st * 8 + d0 // 8, d0 % 8 + 1].to(Float32)
                        )
                        for off in cutlass.range_constexpr(5):
                            dgp = dgp + cute.arch.shuffle_sync_bfly(
                                dgp, offset=1 << off
                            )
                        if lane == 0:
                            gscr[4 * D + cnt % 2] = dgp
            wg_bar.arrive_and_wait()
            # Global row: p_j, ds_j of this key row (0 unless the unit owns key thr).
            pj = Float32(0.0)
            dsj = Float32(0.0)
            if cutlass.const_expr(self.global_row):
                gq = sTab[2, 0, st]
                lg = Float32(sLseG[(h * mLSE.shape[1] + gq) % 4, 0, st] * LOG2E)
                pj = Float32(cute.math.exp2(rsg[0] * scale_log2 - lg, fastmath=True))
                dsj = Float32(pj * (rdpg[0] - gscr[4 * D + cnt % 2]))
                if key_own == 0:
                    pj = Float32(0.0)
                    dsj = Float32(0.0)

            # Valid query columns of key row r: [r - 32, r] and < rem; none for keys before the sequence start.
            cmin = thr - WINDOW
            cmax = thr
            if rem - 1 < cmax:
                cmax = rem - 1
            if first == 1 and thr < WINDOW:
                cmax = Int32(-1)

            rSf = cute.make_tensor(rS.iterator, cute.make_layout(HC))
            rdPf = cute.make_tensor(rdP.iterator, cute.make_layout(HC))
            for kk in cutlass.range_constexpr(HC):
                c = cs + kk
                pv = cute.math.exp2(rSf[kk] * scale_log2 - scr[sb + c], fastmath=True)
                if c < cmin or c > cmax:
                    pv = Float32(0.0)
                rSf[kk] = pv
            # P^T first, so the MMA warp starts dV while this WG computes dS.
            rP = cute.make_rmem_tensor(cP.shape, Float32)
            cute.make_tensor(
                cute.recast_ptr(rP.iterator, dtype=bf16), cute.make_layout(HC)
            ).store(rSf.load().to(bf16))
            cute.copy(st16, rP, tSTp_v)
            cute.copy(st16, rZ, tSTp_z)
            rPlo = cute.make_rmem_tensor(cP.shape, Float32)
            self.bf16_lo(rSf, rP, rPlo)
            cute.copy(st16, rPlo, tSTplo_v)
            cute.copy(st16, rZ, tSTplo_z)
            cute.arch.fence_view_async_tmem_store()
            sh.release()

            dsh = mma_d_producer.acquire_and_advance()
            for kk in cutlass.range_constexpr(HC):
                rdPf[kk] = rSf[kk] * (rdPf[kk] - scr[sb + BWD_T + cs + kk])
            rdS = cute.make_rmem_tensor(cP.shape, Float32)
            rdSb = cute.make_tensor(
                cute.recast_ptr(rdS.iterator, dtype=bf16), cute.make_layout(HC)
            )
            rdSb.store(rdPf.load().to(bf16))
            # dS row r into smem (MN-major A): (query c, key r) at 8192 * (c // 64) + 64 * r + c % 64,
            # chunks swizzled by r % 8.
            for j in cutlass.range_constexpr(HC // 8):
                qv = cs // 8 + j
                for e in cutlass.range_constexpr(8):
                    tmp8[e] = rdSb[8 * j + e]
                cute.autovec_copy(
                    tmp8,
                    sdS_chunks[
                        (qv // 8) * (BWD_T * 8) + thr * 8 + ((qv % 8) ^ (lane % 8)),
                        None,
                    ],
                )
                qz = 4 * zb + j
                cute.autovec_copy(
                    zero8,
                    sdS_chunks[
                        (qz // 8) * (BWD_T * 8) + thr * 8 + ((qz % 8) ^ (lane % 8)),
                        None,
                    ],
                )
            if cutlass.const_expr(self.global_row):
                # ds_j as a bf16 hi / lo pair in query columns 127 / 126 (dQ rows never stored):
                # the dQ MMA then yields the per-unit partial sum_j ds_j k_j.
                if hf == 1:
                    ds_hi = dsj.to(bf16)
                    sdS_chunks[BWD_T * 8 + thr * 8 + (7 ^ (lane % 8)), 7] = ds_hi
                    sdS_chunks[BWD_T * 8 + thr * 8 + (7 ^ (lane % 8)), 6] = (
                        dsj - ds_hi.to(Float32)
                    ).to(bf16)
            cute.copy(st16, rdS, tSTds_v)
            cute.copy(st16, rZ, tSTds_z)
            rdSlo = cute.make_rmem_tensor(cP.shape, Float32)
            self.bf16_lo(rdPf, rdS, rdSlo)
            cute.copy(st16, rdSlo, tSTdslo_v)
            cute.copy(st16, rZ, tSTdslo_z)
            cute.arch.fence_view_async_tmem_store()
            cute.arch.fence_proxy("async.shared", space="cta")
            dsh.commit()

            gh = mma_g_consumer.wait_and_advance()
            rG = cute.make_rmem_tensor(cG.shape, Float32)
            rGf = cute.make_tensor(rG.iterator, cute.make_layout(HF))
            rGb = cute.make_rmem_tensor((HF,), bf16)
            cute.copy(ldg, tLdV, rG)
            if key_own == 1:
                if cutlass.const_expr(self.global_row):
                    for d in cutlass.range_constexpr(HF):
                        rGf[d] = rGf[d] + pj * gscr[sbg + D + fo + d]
            rGb.store(rGf.load().to(bf16))
            self.store_half_rows(
                rGb, sGx_chunks, mdV, n0 - WINDOW, h, fo, WINDOW, WINDOW + own
            )
            qh = mma_q_consumer.wait_and_advance()
            cute.copy(ldg, tLdK, rG)
            if key_own == 1:
                if cutlass.const_expr(self.global_row):
                    for d in cutlass.range_constexpr(HF):
                        rGf[d] = rGf[d] + dsj * gscr[sbg + fo + d]
            rGb.store((rGf.load() * alpha).to(bf16))
            self.store_half_rows(
                rGb, sGx_chunks, mdK, n0 - WINDOW, h, fo, WINDOW, WINDOW + own
            )
            cute.copy(ldg, tLdQ, rG)
            rGb.store((rGf.load() * alpha).to(bf16))
            self.store_half_rows(rGb, sGx_chunks, mdQ, n0, h, fo, 0, own)
            if cutlass.const_expr(self.global_row):
                # dq_g partial = dQ rows 127 (hi) + 126 (lo).
                if thr >= BWD_T - 2:
                    po = cute.assume(fo + (BWD_T - 1 - thr) * D, divby=HF)
                    cute.autovec_copy(
                        rGf, cute.make_tensor(pdq.iterator + po, cute.make_layout(HF))
                    )
                cute.arch.sync_warp()
                if q == 3:
                    mPartDQ[uu, fo + lane] = pdq[fo + lane] + pdq[D + fo + lane]
            cute.arch.fence_view_async_tmem_load()
            gh.release()
            qh.release()
            cnt += 1

    @cute.jit
    def bf16_lo(self, rf: cute.Tensor, rhi: cute.Tensor, rlo: cute.Tensor):
        """rlo = bf16(rf - hi), hi the bf16 values packed in rhi (the low part of a two-term bf16 of rf)."""
        n = cute.size(rf)
        rhiI = cute.make_tensor(
            cute.recast_ptr(rhi.iterator, dtype=Int32), cute.make_layout(n // 2)
        )
        rwI = cute.make_rmem_tensor((n,), Int32)
        rwF = cute.make_tensor(
            cute.recast_ptr(rwI.iterator, dtype=Float32), cute.make_layout(n)
        )
        for i in cutlass.range_constexpr(n // 2):
            w = rhiI[i]
            rwI[2 * i] = w << 16
            rwI[2 * i + 1] = w & Int32(-65536)
        rd = cute.make_rmem_tensor((n,), Float32)
        neg1 = Float32(-1.0)
        for kk in cutlass.range_constexpr(0, n, 2):
            d0, d1 = cute.arch.fma_packed_f32x2(
                (rwF[kk], rwF[kk + 1]), (neg1, neg1), (rf[kk], rf[kk + 1])
            )
            rd[kk] = d0
            rd[kk + 1] = d1
        cute.make_tensor(
            cute.recast_ptr(rlo.iterator, dtype=cutlass.BFloat16), cute.make_layout(n)
        ).store(rd.load().to(cutlass.BFloat16))

    @cute.jit
    def store_half_rows(
        self,
        rGb: cute.Tensor,
        sGx_chunks: cute.Tensor,
        mX: cute.Tensor,
        row_base: Int32,
        h: Int32,
        fo: Int32,
        lo: Int32,
        hi: Int32,
    ):
        """Store this warp's half rows r in [lo, hi) to mX[row_base + r, h, fo:fo + 32] through the smem transpose."""
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        q = warp % 4
        lane = tidx % 32
        xb = warp * (BWD_GX_ROWS * 4)
        rGb4 = cute.make_tensor(rGb.iterator, cute.make_layout((4, 8), stride=(8, 1)))
        rx = cute.make_rmem_tensor((8,), cutlass.BFloat16)
        xc = lane % 4
        for rd in cutlass.range_constexpr(32 // BWD_GX_ROWS):
            if lane // BWD_GX_ROWS == rd:
                xr = lane % BWD_GX_ROWS
                for cc in cutlass.range_constexpr(4):
                    cute.autovec_copy(
                        rGb4[cc, None],
                        sGx_chunks[xb + xr * 4 + (cc ^ ((xr // 2) % 4)), None],
                    )
            cute.arch.sync_warp()
            for i in cutlass.range_constexpr(BWD_GX_ROWS * 4 // 32):
                xr = lane // 4 + 8 * i
                cute.autovec_copy(
                    sGx_chunks[xb + xr * 4 + (xc ^ ((xr // 2) % 4)), None], rx
                )
                r = 32 * q + BWD_GX_ROWS * rd + xr
                if r >= lo and r < hi:
                    cute.autovec_copy(
                        rx,
                        cute.make_tensor(
                            mX[row_base + r, h, None].iterator
                            + cute.assume(fo + 8 * xc, divby=8),
                            cute.make_layout(8),
                        ),
                    )
            cute.arch.sync_warp()


class _HstuLocalAttnBwd(_HstuLocalAttnBwdWin):
    """Windowed band plus the global row; _HstuBwdGlobalCombine finishes dq_g."""

    def __init__(self, head_dim: int, num_heads: int, grid: int) -> None:
        super().__init__(head_dim, num_heads, grid, global_row=True)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdQ: cute.Tensor,
        mdK: cute.Tensor,
        mdV: cute.Tensor,
        mRow0: cute.Tensor,
        mInfo: cute.Tensor,
        mTab: cute.Tensor,
        mGrow: cute.Tensor,
        mPartDQ: cute.Tensor,
        mCount: cute.Tensor,
        scale_log2: Float32,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            mQ,
            mK,
            mV,
            mO,
            mdO,
            mLSE,
            mdQ,
            mdK,
            mdV,
            mRow0,
            mInfo,
            mTab,
            mCount,
            scale_log2,
            alpha,
            stream,
            mGrow,
            mPartDQ,
        )


class _HstuBwdGlobalCombine:
    """dq_g = alpha * sum of the per-unit partials, in unit order (deterministic)."""

    def __init__(self, head_dim: int, num_heads: int) -> None:
        self.head_dim = head_dim
        self.num_heads = num_heads

    @cute.jit
    def __call__(
        self,
        mPartDQ: cute.Tensor,
        mSeqT0: cute.Tensor,
        mSeqNt: cute.Tensor,
        mSeqG: cute.Tensor,
        mdQ: cute.Tensor,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        n_seq = cute.size(mSeqG, mode=[0])
        mdQ = _rows_view(mdQ, self.num_heads, self.head_dim)
        self.kernel(mPartDQ, mSeqT0, mSeqNt, mSeqG, mdQ, alpha).launch(
            grid=[n_seq * self.num_heads, 1, 1],
            block=[self.head_dim, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mPartDQ: cute.Tensor,
        mSeqT0: cute.Tensor,
        mSeqNt: cute.Tensor,
        mSeqG: cute.Tensor,
        mdQ: cute.Tensor,
        alpha: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        H = self.num_heads
        D = self.head_dim
        b = bid // H
        h = bid % H
        t0 = mSeqT0[b]
        nt = mSeqNt[b]
        acc = Float32(0.0)
        for kt in cutlass.range(nt, unroll=4):
            acc += mPartDQ[((t0 + kt) * H + h) * D + tidx]
        if nt > 0:
            mdQ[mSeqG[b], h, tidx] = (acc * alpha).to(cutlass.BFloat16)


# ---- host
@dataclass
class FwdPlan:
    """Forward device tables for one set of sequence offsets."""

    row0: torch.Tensor  # [2P] first token of each unit
    info: torch.Tensor  # [2P] nvalid | first << 8 | head << 9
    grow: torch.Tensor  # [2P] token of the sequence's last row
    n_pairs: int  # table capacity in pairs
    seq_qt0: torch.Tensor  # [n_seq] first query tile
    seq_nq: torch.Tensor  # [n_seq] query tiles (0 if empty)
    seq_g: torch.Tensor  # [n_seq] last-row token
    tab: Optional[torch.Tensor] = None  # [2P, 4] (row0, info, grow, 0)
    count: Optional[torch.Tensor] = None  # [1] pairs to process, on device


def _tiles(cu: torch.Tensor, tile: int, num_tokens: Optional[int]):
    """Per-tile (sequence, tile index, valid) in tile-major order. num_tokens=None: exact (one host sync); otherwise a
    fixed capacity of num_tokens // tile + B tiles, no host sync."""
    dev = cu.device
    lengths = (cu[1:] - cu[:-1]).long()
    n_seq = lengths.numel()
    nt = (lengths + tile - 1) // tile
    csum = torch.cumsum(nt, 0)
    start = csum - nt
    if num_tokens is None:
        n_tiles = int(csum[-1].item()) if n_seq > 0 else 0
    else:
        n_tiles = num_tokens // tile + n_seq
    t = torch.arange(n_tiles, device=dev)
    seq = torch.searchsorted(csum, t, right=True)
    valid = seq < n_seq
    seq = seq.clamp(max=max(n_seq - 1, 0))
    kt = t - start[seq] if n_seq > 0 else t
    total = csum[-1:] if n_seq > 0 else torch.zeros(1, dtype=torch.long, device=dev)
    return lengths, nt, start, seq, kt, valid, n_tiles, total


def build_fwd_plan(
    cu: torch.Tensor, num_heads: int, num_tokens: Optional[int] = None
) -> FwdPlan:
    """Forward unit table: one unit per (128-query tile, head), tile-major, padded to an even count. With
    num_tokens = T: fixed capacity with the real count on device (no host sync), same units as the exact table."""
    dev = cu.device
    H = num_heads
    lengths, nq, start, seq, kq, valid, n_tiles, total = _tiles(cu, TILE_M, num_tokens)
    cul = cu.long()
    row0 = torch.where(valid, cul[seq] + TILE_M * kq, 0)
    nvalid = torch.where(valid, torch.clamp(lengths[seq] - TILE_M * kq, max=TILE_M), 0)
    first = torch.where(valid, (kq == 0).long(), 1)
    grow = torch.where(valid, cul[seq + 1] - 1, 0)
    row0 = row0.repeat_interleave(H)
    nvalid = nvalid.repeat_interleave(H)
    first = first.repeat_interleave(H)
    grow = grow.repeat_interleave(H)
    head = torch.arange(H, device=dev).repeat(n_tiles)
    info = nvalid | (first << INFO_FIRST_SHIFT) | (head << INFO_HEAD_SHIFT)
    if row0.numel() % 2:
        # Dummy unit: nvalid = 0, stores nothing.
        row0 = torch.cat([row0, row0.new_zeros(1)])
        info = torch.cat([info, info.new_full((1,), 1 << INFO_FIRST_SHIFT)])
        grow = torch.cat([grow, grow.new_zeros(1)])
    count = ((total * H + 1) // 2).to(torch.int32)
    if num_tokens is None:
        nonempty = lengths > 0
        seq_qt0, seq_nq, seq_g = start[nonempty], nq[nonempty], (cul[1:][nonempty] - 1)
    else:
        seq_qt0, seq_nq, seq_g = (
            start,
            nq,
            cul[1:] - 1,
        )
    return FwdPlan(
        row0=row0.to(torch.int32),
        info=info.to(torch.int32),
        grow=grow.to(torch.int32),
        n_pairs=row0.numel() // 2,
        seq_qt0=seq_qt0.to(torch.int32),
        seq_nq=seq_nq.to(torch.int32),
        seq_g=seq_g.to(torch.int32),
        tab=_unit_tab(row0, info, grow),
        count=count,
    )


def _unit_tab(
    row0: torch.Tensor, info: torch.Tensor, grow: Optional[torch.Tensor]
) -> torch.Tensor:
    """[U, 4] int32 (row0, info, grow or 0, 0) per unit, TMA-loadable."""
    tab = torch.zeros((row0.numel(), 4), dtype=torch.int32, device=row0.device)
    tab[:, 0] = row0
    tab[:, 1] = info
    if grow is not None:
        tab[:, 2] = grow
    return tab


_COMPILED: dict = {}
_TVM_FFI = "--enable-tvm-ffi"


@functools.lru_cache(maxsize=None)
def _num_sms(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _ffi(t: torch.Tensor, align: int = 16) -> cute.Tensor:
    return from_dlpack(t.detach(), assumed_align=align, enable_tvm_ffi=True)


def _rows_ok(t: torch.Tensor, head_dim: int) -> bool:
    """Layouts the kernels take: bf16 [T, H, D] with strides (row, D, 1), 16-byte row stride and base."""
    return (
        t.dim() == 3
        and t.dtype == torch.bfloat16
        and t.shape[2] == head_dim
        and t.stride(2) == 1
        and (t.shape[1] == 1 or t.stride(1) == head_dim)
        and t.stride(0) % 8 == 0
        and t.data_ptr() % 16 == 0
    )


def _rows_in(t: torch.Tensor, head_dim: int) -> torch.Tensor:
    """As is if the kernels take it, else a contiguous copy (a clone: a contiguous view can still be misaligned)."""
    if t.dtype != torch.bfloat16:
        raise ValueError(f"expected bf16, got {t.dtype}")
    return (
        t if _rows_ok(t, head_dim) else t.clone(memory_format=torch.contiguous_format)
    )


def _rows(t: torch.Tensor) -> cute.Tensor:
    return _ffi(t).mark_layout_dynamic(leading_dim=2)


def _dyn1(t: torch.Tensor) -> cute.Tensor:
    return _ffi(t, 4).mark_layout_dynamic()


def _count(
    plan_count: Optional[torch.Tensor], n: int, device: torch.device
) -> torch.Tensor:
    if plan_count is not None:
        return plan_count
    return torch.full((1,), n, dtype=torch.int32, device=device)


def _lse_for_tma(lse: torch.Tensor) -> torch.Tensor:
    """Contiguous 16-byte-aligned lse for the backward's flat TMA view (other layouts are copied)."""
    if lse.is_contiguous() and lse.data_ptr() % 16 == 0:
        return lse
    return lse.clone(memory_format=torch.contiguous_format)


def _dyn_lse(t: torch.Tensor, align: int = 4) -> cute.Tensor:
    return _ffi(t, align).mark_compact_shape_dynamic(mode=1, stride_order=(0, 1))


# The forward's output row stores use 32-bit offsets.
_MAX_OUT_NUMEL = 2**31


_FP32 = torch.finfo(torch.float32)


def _check_alpha(alpha: float) -> None:
    # Scores are masked to -inf, then scaled by fp32 alpha and alpha * log2(e): both must be normal, finite, > 0.
    if not (_FP32.tiny <= alpha and alpha * LOG2E <= _FP32.max):
        raise ValueError(
            f"alpha must be in [{_FP32.tiny}, {_FP32.max / LOG2E}] (fp32 scale), got {alpha}"
        )


def cutedsl_hstu_local_attn_supported(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    """Whether the kernels support these inputs: sm_100+, bf16 [T, H, 64], matching shapes, T * H * 64 < 2**31."""
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    if torch.cuda.get_device_capability(q.device)[0] < 10:
        return False
    return (
        q.dim() == 3
        and q.shape == k.shape == v.shape
        and q.shape[2] == 64
        and q.numel() < _MAX_OUT_NUMEL
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
    )


def cutedsl_hstu_local_attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: float,
    plan: FwdPlan,
    sm_margin: int = 0,
    combine: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward: out [T, H, D] bf16 and lse [H, T] fp32.

    q, k, v: [T, H, D] bf16; row views (strides (row, D, 1)) are read in place, other layouts copied.
    plan: build_fwd_plan or build_plans. combine=False skips the global-row merge (testing)."""
    T, H, D = q.shape
    if T * H * D >= _MAX_OUT_NUMEL:
        raise ValueError(f"T * H * D = {T * H * D} must be < 2**31")
    _check_alpha(alpha)
    q, k, v = _rows_in(q, D), _rows_in(k, D), _rows_in(v, D)
    out = torch.empty((T, H, D), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((H, T), dtype=torch.float32, device=q.device)
    if T == 0:
        return out, lse
    n_units = 2 * plan.n_pairs
    part_o = torch.empty((n_units * D,), dtype=torch.float32, device=q.device)
    part_ml = torch.empty((n_units * 2,), dtype=torch.float32, device=q.device)
    tab = (
        plan.tab if plan.tab is not None else _unit_tab(plan.row0, plan.info, plan.grow)
    )
    count = _count(plan.count, plan.n_pairs, q.device)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    grid = max(1, _num_sms(dev) - sm_margin)
    scale_log2 = alpha * LOG2E
    key = ("fwd", dev, H, D, grid)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            _HstuLocalAttnFwd(D, H, grid),
            _rows(q),
            _rows(k),
            _rows(v),
            _rows(out),
            _dyn_lse(lse),
            _dyn1(plan.row0),
            _dyn1(plan.info),
            _dyn1(plan.grow),
            _dyn1(part_o),
            _dyn1(part_ml),
            _ffi(tab).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            _dyn1(count),
            Float32(scale_log2),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_TVM_FFI,
        )
    _COMPILED[key](
        q,
        k,
        v,
        out,
        lse,
        plan.row0,
        plan.info,
        plan.grow,
        part_o,
        part_ml,
        tab,
        count,
        scale_log2,
    )
    if combine and plan.seq_g.numel() > 0:
        ckey = ("combine", dev, H, D)
        if ckey not in _COMPILED:
            _COMPILED[ckey] = cute.compile(
                _HstuGlobalCombine(D, H),
                _dyn1(part_o),
                _dyn1(part_ml),
                _dyn1(plan.seq_qt0),
                _dyn1(plan.seq_nq),
                _dyn1(plan.seq_g),
                _rows(out),
                _dyn_lse(lse),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_TVM_FFI,
            )
        _COMPILED[ckey](
            part_o, part_ml, plan.seq_qt0, plan.seq_nq, plan.seq_g, out, lse
        )
    return out, lse


# ---- backward host
@dataclass
class BwdPlan:
    row0: torch.Tensor  # [U] n0 of each unit
    info: torch.Tensor  # [U] rem | first << 8 | head << 9
    n_units: int  # table capacity
    tab: Optional[torch.Tensor] = None  # [U, 4] (n0, info, g, 0)
    grow: Optional[torch.Tensor] = None  # [U] global-row token
    seq_t0: Optional[torch.Tensor] = None  # [n_seq] first tile
    seq_nt: Optional[torch.Tensor] = None  # [n_seq] tiles (0 if empty)
    seq_g: Optional[torch.Tensor] = None  # [n_seq] global-row token
    count: Optional[torch.Tensor] = None  # [1] units to process, on device


def build_bwd_plan(
    cu: torch.Tensor, num_heads: int, num_tokens: Optional[int] = None
) -> BwdPlan:
    """Backward unit table: one unit per (96-key tile, head), tile-major. num_tokens: as in build_fwd_plan."""
    dev = cu.device
    H = num_heads
    lengths, nt, start, seq, kt, valid, n_tiles, total = _tiles(cu, BWD_OWN, num_tokens)
    cul = cu.long()
    row0 = torch.where(valid, cul[seq] + BWD_OWN * kt, 0)
    rem = torch.where(valid, torch.clamp(lengths[seq] - BWD_OWN * kt, max=BWD_T), 0)
    first = torch.where(valid, (kt == 0).long(), 1)
    head = torch.arange(H, device=dev).repeat(n_tiles)
    info = (
        rem.repeat_interleave(H)
        | (first.repeat_interleave(H) << INFO_FIRST_SHIFT)
        | (head << INFO_HEAD_SHIFT)
    )
    row0 = row0.repeat_interleave(H).to(torch.int32)
    info = info.to(torch.int32)
    grow = torch.where(valid, cul[seq + 1] - 1, 0).repeat_interleave(H).to(torch.int32)
    if num_tokens is None:
        nonempty = lengths > 0
        seq_t0, seq_nt, seq_g = start[nonempty], nt[nonempty], (cul[1:][nonempty] - 1)
    else:
        seq_t0, seq_nt, seq_g = (
            start,
            nt,
            cul[1:] - 1,
        )
    return BwdPlan(
        row0=row0,
        info=info,
        n_units=n_tiles * H,
        tab=_bwd_tab(row0, info, grow),
        grow=grow,
        seq_t0=seq_t0.to(torch.int32),
        seq_nt=seq_nt.to(torch.int32),
        seq_g=seq_g.to(torch.int32),
        count=(total * H).to(torch.int32),
    )


_bwd_tab = _unit_tab


# Fused plan building (production path): two Triton kernels, same tables as the torch builders with num_tokens.
_PLAN_MAX_SEQ = 16384  # larger batches use the torch builders
_PLAN_BLOCK_U = 1024
_PLAN_SEARCH_STEPS = 16


# Per-call ints are not specialized: each new "== 1" / "% 16" combination would recompile (~0.5 s) mid-training.
@triton.jit(do_not_specialize=["B"])
def _plan_scan_kernel(
    cu,
    B,
    f_cs,
    f_start,
    f_nt,
    b_cs,
    b_start,
    b_nt,
    seq_g,
    f_count,
    b_count,
    H: tl.constexpr,
    TILE_F: tl.constexpr,
    TILE_B: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Per-sequence tile counts and prefix sums for both tilings, plus the device-side unit counts."""
    ob = tl.arange(0, BLOCK_B)
    m = ob < B
    lo = tl.load(cu + ob, mask=m, other=0)
    hi = tl.load(cu + ob + 1, mask=m, other=0)
    n = hi - lo
    ntf = (n + TILE_F - 1) // TILE_F
    ntb = (n + TILE_B - 1) // TILE_B
    csf = tl.cumsum(ntf, 0)
    csb = tl.cumsum(ntb, 0)
    tl.store(f_cs + ob, csf, mask=m)
    tl.store(f_start + ob, csf - ntf, mask=m)
    tl.store(f_nt + ob, ntf, mask=m)
    tl.store(b_cs + ob, csb, mask=m)
    tl.store(b_start + ob, csb - ntb, mask=m)
    tl.store(b_nt + ob, ntb, mask=m)
    tl.store(seq_g + ob, hi - 1, mask=m)
    tl.store(f_count, (tl.sum(ntf, 0) * H + 1) // 2)
    tl.store(b_count, tl.sum(ntb, 0) * H)


@triton.jit
def _plan_fill(
    u,
    cu,
    B,
    cs,
    start,
    tab,
    row0_o,
    info_o,
    grow_o,
    n_units,
    H: tl.constexpr,
    TILE: tl.constexpr,
    SPAN: tl.constexpr,
    FIRST_SHIFT: tl.constexpr,
    HEAD_SHIFT: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
):
    """Unit-table entries: the sequence by binary search over the tile prefix sum; tiles past the count are dummies."""
    t = u // H
    h = u % H
    lo = tl.zeros_like(t)
    hi = tl.zeros_like(t) + B
    for _ in tl.static_range(SEARCH_STEPS):
        mid = (lo + hi) // 2
        c = tl.load(cs + mid, mask=mid < B, other=2147483647)
        right = c <= t
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(right, hi, mid)
    valid = lo < B
    sq = tl.minimum(lo, B - 1)
    c0 = tl.load(cu + sq)
    c1 = tl.load(cu + sq + 1)
    kt = t - tl.load(start + sq)
    row0 = c0 + TILE * kt
    rem = tl.minimum(c1 - row0, SPAN)
    first = (kt == 0).to(tl.int32)
    row0 = tl.where(valid, row0, 0)
    rem = tl.where(valid, rem, 0)
    first = tl.where(valid, first, 1)
    grow = tl.where(valid, c1 - 1, 0)
    info = rem | (first << FIRST_SHIFT) | (h << HEAD_SHIFT)
    m = u < n_units
    tl.store(row0_o + u, row0, mask=m)
    tl.store(info_o + u, info, mask=m)
    tl.store(grow_o + u, grow, mask=m)
    tl.store(tab + 4 * u, row0, mask=m)
    tl.store(tab + 4 * u + 1, info, mask=m)
    tl.store(tab + 4 * u + 2, grow, mask=m)
    tl.store(tab + 4 * u + 3, tl.zeros_like(u), mask=m)


@triton.jit(do_not_specialize=["B", "n_units_f", "n_units_b"])
def _plan_units_kernel(
    cu,
    B,
    f_cs,
    f_start,
    f_tab,
    f_row0,
    f_info,
    f_grow,
    n_units_f,
    b_cs,
    b_start,
    b_tab,
    b_row0,
    b_info,
    b_grow,
    n_units_b,
    H: tl.constexpr,
    TILE_F: tl.constexpr,
    TILE_B: tl.constexpr,
    SPAN_B: tl.constexpr,
    FIRST_SHIFT: tl.constexpr,
    HEAD_SHIFT: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK_U: tl.constexpr,
):
    u = tl.program_id(0) * BLOCK_U + tl.arange(0, BLOCK_U)
    _plan_fill(
        u,
        cu,
        B,
        f_cs,
        f_start,
        f_tab,
        f_row0,
        f_info,
        f_grow,
        n_units_f,
        H,
        TILE_F,
        TILE_F,
        FIRST_SHIFT,
        HEAD_SHIFT,
        SEARCH_STEPS,
    )
    _plan_fill(
        u,
        cu,
        B,
        b_cs,
        b_start,
        b_tab,
        b_row0,
        b_info,
        b_grow,
        n_units_b,
        H,
        TILE_B,
        SPAN_B,
        FIRST_SHIFT,
        HEAD_SHIFT,
        SEARCH_STEPS,
    )


def build_plans(
    cu: torch.Tensor, num_heads: int, num_tokens: int
) -> Tuple[FwdPlan, BwdPlan]:
    """(fwd plan, bwd plan) for one batch in two kernel launches, no host sync. num_tokens = T."""
    B = cu.numel() - 1
    if B < 1 or B > _PLAN_MAX_SEQ or not cu.is_cuda:
        return build_fwd_plan(cu, num_heads, num_tokens), build_bwd_plan(
            cu, num_heads, num_tokens
        )
    H = num_heads
    dev = cu.device
    cu = cu.to(torch.int32)
    units_f = (num_tokens // TILE_M + B) * H
    units_f += units_f % 2
    units_b = (num_tokens // BWD_OWN + B) * H

    def i32(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.int32, device=dev)

    f_cs, f_start, f_nt, b_cs, b_start, b_nt, seq_g = (i32(B) for _ in range(7))
    f_count, b_count = i32(1), i32(1)
    f_row0, f_info, f_grow, f_tab = (
        i32(units_f),
        i32(units_f),
        i32(units_f),
        i32(units_f, 4),
    )
    b_row0, b_info, b_grow, b_tab = (
        i32(units_b),
        i32(units_b),
        i32(units_b),
        i32(units_b, 4),
    )
    _plan_scan_kernel[(1,)](
        cu,
        B,
        f_cs,
        f_start,
        f_nt,
        b_cs,
        b_start,
        b_nt,
        seq_g,
        f_count,
        b_count,
        H=H,
        TILE_F=TILE_M,
        TILE_B=BWD_OWN,
        BLOCK_B=max(16, triton.next_power_of_2(B)),
        num_warps=8,
    )
    _plan_units_kernel[(triton.cdiv(max(units_f, units_b), _PLAN_BLOCK_U),)](
        cu,
        B,
        f_cs,
        f_start,
        f_tab,
        f_row0,
        f_info,
        f_grow,
        units_f,
        b_cs,
        b_start,
        b_tab,
        b_row0,
        b_info,
        b_grow,
        units_b,
        H=H,
        TILE_F=TILE_M,
        TILE_B=BWD_OWN,
        SPAN_B=BWD_T,
        FIRST_SHIFT=INFO_FIRST_SHIFT,
        HEAD_SHIFT=INFO_HEAD_SHIFT,
        SEARCH_STEPS=_PLAN_SEARCH_STEPS,
        BLOCK_U=_PLAN_BLOCK_U,
        num_warps=8,
    )
    fwd = FwdPlan(
        row0=f_row0,
        info=f_info,
        grow=f_grow,
        n_pairs=units_f // 2,
        seq_qt0=f_start,
        seq_nq=f_nt,
        seq_g=seq_g,
        tab=f_tab,
        count=f_count,
    )
    bwd = BwdPlan(
        row0=b_row0,
        info=b_info,
        n_units=units_b,
        tab=b_tab,
        grow=b_grow,
        seq_t0=b_start,
        seq_nt=b_nt,
        seq_g=seq_g,
        count=b_count,
    )
    return fwd, bwd


def _rows_out(t: Optional[torch.Tensor], like: torch.Tensor, name: str) -> torch.Tensor:
    """The caller's gradient buffer (overwritten in place) or a new contiguous tensor."""
    if t is None:
        return torch.empty(like.shape, dtype=torch.bfloat16, device=like.device)
    if t.shape != like.shape or not _rows_ok(t, like.shape[2]):
        raise ValueError(
            f"{name}: expected a bf16 {tuple(like.shape)} tensor with strides (row, {like.shape[2]}, 1), a 16-byte-"
            f"multiple row stride and a 16-byte-aligned base; got shape {tuple(t.shape)}, strides {t.stride()}"
        )
    return t


def cutedsl_hstu_local_attn_bwd_windowed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    alpha: float,
    plan: BwdPlan,
    sm_margin: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Windowed backward (band only): (dq, dk, dv). Rows with lse = +inf contribute nothing."""
    T, H, D = q.shape
    _check_alpha(alpha)
    q, k, v, out, dout = (_rows_in(t, D) for t in (q, k, v, out, dout))
    assert lse.dtype == torch.float32 and lse.shape == (H, T)
    dq, dk, dv = (
        _rows_out(None, q, "dq"),
        _rows_out(None, k, "dk"),
        _rows_out(None, v, "dv"),
    )
    if T == 0:
        return dq, dk, dv
    lse = _lse_for_tma(lse)
    tab = plan.tab if plan.tab is not None else _bwd_tab(plan.row0, plan.info, None)
    count = _count(plan.count, plan.n_units, q.device)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    grid = max(1, _num_sms(dev) - sm_margin)
    key = ("bwd_win", dev, H, D, grid)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            _HstuLocalAttnBwdWin(D, H, grid),
            _rows(q),
            _rows(k),
            _rows(v),
            _rows(out),
            _rows(dout),
            _dyn_lse(lse, 16),
            _rows(dq),
            _rows(dk),
            _rows(dv),
            _dyn1(plan.row0),
            _dyn1(plan.info),
            _ffi(tab).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            _dyn1(count),
            Float32(alpha * LOG2E),
            Float32(alpha),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_TVM_FFI,
        )
    _COMPILED[key](
        q,
        k,
        v,
        out,
        dout,
        lse,
        dq,
        dk,
        dv,
        plan.row0,
        plan.info,
        tab,
        count,
        alpha * LOG2E,
        alpha,
    )
    return dq, dk, dv


def cutedsl_hstu_local_attn_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    alpha: float,
    plan: BwdPlan,
    sm_margin: int = 0,
    dq: Optional[torch.Tensor] = None,
    dk: Optional[torch.Tensor] = None,
    dv: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Backward of cutedsl_hstu_local_attn_fwd: (dq, dk, dv) [T, H, D] bf16.

    lse: the forward's, unchanged. plan: build_bwd_plan or build_plans. dq / dk / dv: optional output buffers,
    fully overwritten."""
    T, H, D = q.shape
    _check_alpha(alpha)
    q, k, v, out, dout = (_rows_in(t, D) for t in (q, k, v, out, dout))
    assert lse.dtype == torch.float32 and lse.shape == (H, T)
    dq, dk, dv = _rows_out(dq, q, "dq"), _rows_out(dk, k, "dk"), _rows_out(dv, v, "dv")
    if T == 0:
        return dq, dk, dv
    tab, grow, seq_t0, seq_nt, seq_g = (
        plan.tab,
        plan.grow,
        plan.seq_t0,
        plan.seq_nt,
        plan.seq_g,
    )
    if tab is None or grow is None or seq_t0 is None or seq_nt is None or seq_g is None:
        raise ValueError(
            "cutedsl_hstu_local_attn_bwd: plan must come from build_bwd_plan"
        )
    lse = _lse_for_tma(lse)
    part_dq = torch.empty((plan.n_units, D), dtype=torch.float32, device=q.device)
    count = _count(plan.count, plan.n_units, q.device)
    dev = q.device.index if q.device.index is not None else torch.cuda.current_device()
    grid = max(1, _num_sms(dev) - sm_margin)
    key = ("bwd", dev, H, D, grid)
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(
            _HstuLocalAttnBwd(D, H, grid),
            _rows(q),
            _rows(k),
            _rows(v),
            _rows(out),
            _rows(dout),
            _dyn_lse(lse, 16),
            _rows(dq),
            _rows(dk),
            _rows(dv),
            _dyn1(plan.row0),
            _dyn1(plan.info),
            _ffi(tab).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            _dyn1(grow),
            _ffi(part_dq).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
            _dyn1(count),
            Float32(alpha * LOG2E),
            Float32(alpha),
            make_fake_stream(use_tvm_ffi_env_stream=True),
            options=_TVM_FFI,
        )
    _COMPILED[key](
        q,
        k,
        v,
        out,
        dout,
        lse,
        dq,
        dk,
        dv,
        plan.row0,
        plan.info,
        tab,
        grow,
        part_dq,
        count,
        alpha * LOG2E,
        alpha,
    )
    if seq_g.numel() > 0:
        ckey = ("bwd_combine", dev, H, D)
        part_flat = part_dq.view(-1)
        if ckey not in _COMPILED:
            _COMPILED[ckey] = cute.compile(
                _HstuBwdGlobalCombine(D, H),
                _dyn1(part_flat),
                _dyn1(seq_t0),
                _dyn1(seq_nt),
                _dyn1(seq_g),
                _rows(dq),
                Float32(alpha),
                make_fake_stream(use_tvm_ffi_env_stream=True),
                options=_TVM_FFI,
            )
        _COMPILED[ckey](part_flat, seq_t0, seq_nt, seq_g, dq, alpha)
    return dq, dk, dv


# ---- autograd entry point
class _CuTeDSLHstuLocalAttentionFunction(torch.autograd.Function):
    """Autograd op: both plans are built once in the forward; the backward reuses the bwd plan."""

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_offsets: torch.Tensor,
        alpha: float,
        sm_margin: int,
    ) -> torch.Tensor:
        # tvm-ffi's DLPack export rejects tensors that require grad.
        q, k, v = q.detach(), k.detach(), v.detach()
        T, H, _ = q.shape
        fwd_plan, bwd_plan = build_plans(seq_offsets, H, T)
        out, lse = cutedsl_hstu_local_attn_fwd(q, k, v, alpha, fwd_plan, sm_margin)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.bwd_plan = bwd_plan
        ctx.alpha = alpha
        ctx.sm_margin = sm_margin
        return out

    @staticmethod
    # pyrefly: ignore [bad-override]
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = cutedsl_hstu_local_attn_bwd(
            q, k, v, out, dout.detach(), lse, ctx.alpha, ctx.bwd_plan, ctx.sm_margin
        )
        return dq, dk, dv, None, None, None


def cutedsl_hstu_local_attention_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
) -> bool:
    """cutedsl_hstu_local_attn_supported, plus integer seq_offsets on the same device."""
    return (
        cutedsl_hstu_local_attn_supported(q, k, v)
        and seq_offsets.dim() == 1
        and seq_offsets.numel() >= 1
        and seq_offsets.device == q.device
        and seq_offsets.dtype in (torch.int32, torch.int64)
    )


def cutedsl_hstu_local_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    alpha: float,
    sm_margin: int = 0,
) -> torch.Tensor:
    """Banded local softmax attention (window 32 + global last row) on sm_100+, forward and backward.

    Row i of a length-L sequence attends key j iff j <= i and (i - j <= 32 or i == L - 1); softmax(alpha * q.k).
    q, k, v: [T, H, 64] bf16 (row views read in place). seq_offsets: [B + 1]. sm_margin: SMs left free.
    Returns out [T, H, 64] bf16. No host sync."""
    if not cutedsl_hstu_local_attention_supported(q, k, v, seq_offsets):
        raise ValueError(
            "cutedsl_hstu_local_attention needs sm_100+ CUDA bf16 q / k / v of equal shape [T, H, 64] "
            "(T * H * 64 < 2**31) and int32 / "
            f"int64 seq_offsets on the same device; got q {tuple(q.shape)} {q.dtype} {q.device}, k "
            f"{tuple(k.shape)} {k.dtype}, v {tuple(v.shape)} {v.dtype}, seq_offsets {tuple(seq_offsets.shape)} "
            f"{seq_offsets.dtype} {seq_offsets.device}"
        )
    return _CuTeDSLHstuLocalAttentionFunction.apply(
        q, k, v, seq_offsets, alpha, sm_margin
    )
