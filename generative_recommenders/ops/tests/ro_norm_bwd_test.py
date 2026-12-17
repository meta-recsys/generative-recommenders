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

#!/usr/bin/env python3

import unittest
from typing import Tuple

import torch
from generative_recommenders.common import gpu_unavailable
from generative_recommenders.ops.cutedsl.cutedsl_ro_norm_bwd import ro_norm_bwd_cutedsl
from generative_recommenders.ops.pytorch.pt_ro_norm_bwd import pytorch_ro_norm_bwd
from generative_recommenders.ops.utils import is_sm100_plus
from parameterized import parameterized

N = 16384
EPS = 1e-5
OUTPUTS: Tuple[str, ...] = ("dx", "y", "xg", "dw", "dg")

Inputs = Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _inputs(M: int, seed: int) -> Inputs:
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    x = randn(M, N).to(torch.bfloat16)
    rstd = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + EPS)
    dy = randn(M, N, scale=1e-2).to(torch.bfloat16)
    w = 1.0 + randn(N, scale=0.1)
    g = 1.0 + randn(N, scale=0.1)
    dsq = randn(M, 1, scale=1e-4)
    dxg = randn(M, N, scale=1e-2).to(torch.bfloat16)
    return x, rstd, dy, w, g, dsq, dxg


def _rel_err(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


@unittest.skipIf(*gpu_unavailable)
@unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
class RoNormBwdTest(unittest.TestCase):
    @parameterized.expand([(f"m{m}", m) for m in (2048, 2047, 1000, 16, 1)])
    def test_matches_reference(self, _name: str, M: int) -> None:
        inp = _inputs(M, seed=M)
        ref = pytorch_ro_norm_bwd(*inp)
        out = ro_norm_bwd_cutedsl(*inp)
        for name, o, r in zip(OUTPUTS, out, ref):
            tol = (
                1e-5 if name in ("dw", "dg") else 8e-3
            )  # fp32 sums; bf16 outputs (rounding ~2^-9)
            self.assertFalse(torch.isnan(o).any().item(), f"{name} has NaN")
            self.assertLessEqual(_rel_err(o, r), tol, name)

    def test_deterministic(self) -> None:
        inp = _inputs(2048, seed=7)
        first = ro_norm_bwd_cutedsl(*inp)
        second = ro_norm_bwd_cutedsl(*inp)
        for name, a, b in zip(OUTPUTS, first, second):
            self.assertTrue(torch.equal(a, b), f"{name} differs between runs")


if __name__ == "__main__":
    unittest.main()
