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

"""Column sums of fp32 partial-sum blocks, used to finalize dw / dg of the RO-norm backward.

Used by the CuTeDSL kernel (cutedsl/cutedsl_ro_norm_bwd.py); Inductor's mix-order reduction finalizes its
partials the same way. The reduction order is fixed, so results are bitwise deterministic.
"""

from typing import List

import torch

# @manual=//triton:triton
import triton

# @manual=//triton:triton
import triton.language as tl

# [nsplit, D] fp32 blocks of partial sums are stored back to back in one workspace, up to MAX_ACCUMULATORS blocks
# per launch. The kernel has no split over rows; longer workspaces reduce faster in ATen.
MAX_NSPLIT: int = 8192
MAX_ACCUMULATORS: int = 4


@triton.jit
def _colsum_kernel(
    ws_ptr,
    out0,
    out1,
    out2,
    out3,
    nsplit,
    D,
    NACC: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    k = tl.program_id(1)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    cmask = cols < D
    base = ws_ptr + k.to(tl.int64) * nsplit * D
    acc = tl.zeros([BLOCK_S, BLOCK_D], dtype=tl.float32)
    for s0 in range(0, nsplit, BLOCK_S):
        rows = s0 + tl.arange(0, BLOCK_S)
        mask = (rows[:, None] < nsplit) & cmask[None, :]
        offs = rows[:, None].to(tl.int64) * D + cols[None, :]
        acc += tl.load(base + offs, mask=mask, other=0.0)
    r = tl.sum(acc, axis=0)
    if k == 0:
        tl.store(out0 + cols, r.to(out0.dtype.element_ty), mask=cmask)
    if NACC > 1:
        if k == 1:
            tl.store(out1 + cols, r.to(out1.dtype.element_ty), mask=cmask)
    if NACC > 2:
        if k == 2:
            tl.store(out2 + cols, r.to(out2.dtype.element_ty), mask=cmask)
    if NACC > 3:
        if k == 3:
            tl.store(out3 + cols, r.to(out3.dtype.element_ty), mask=cmask)


def colsum_finalize(
    ws: torch.Tensor, nsplit: int, d: int, outs: List[torch.Tensor]
) -> None:
    """outs[k] = ws[k * nsplit * d : (k + 1) * nsplit * d].view(nsplit, d).sum(0).

    `outs` are 1 to MAX_ACCUMULATORS contiguous tensors of d elements each.
    """
    nacc = len(outs)
    if not 1 <= nacc <= MAX_ACCUMULATORS:
        raise ValueError(f"expected 1-{MAX_ACCUMULATORS} outputs, got {nacc}")
    if nsplit > MAX_NSPLIT:
        for k, out in enumerate(outs):
            block = ws[k * nsplit * d : (k + 1) * nsplit * d].view(nsplit, d)
            out.view(-1).copy_(block.sum(dim=0))
        return
    # Tuned on B200 at nsplit 503: one 512-row step per program, and column
    # blocks narrow enough that even d = 64 spreads over several SMs.
    block_s, block_d = (256, 32) if d * nacc >= 8192 else (512, 16)
    padded = outs + [outs[0]] * (MAX_ACCUMULATORS - nacc)
    _colsum_kernel[(triton.cdiv(d, block_d), nacc)](
        ws,
        *padded,
        nsplit,
        d,
        NACC=nacc,
        BLOCK_S=block_s,
        BLOCK_D=block_d,
        num_warps=4,
    )
