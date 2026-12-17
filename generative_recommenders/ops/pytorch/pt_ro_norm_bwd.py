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

"""Eager reference for the RO-norm backward (see generative_recommenders/ops/ro_ffn_inputs.py)."""

from typing import Tuple

import torch


def pytorch_ro_norm_bwd(
    x: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    dsq: torch.Tensor,
    dxg: torch.Tensor,
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(dx, y, xg, dw, dg) in `dtype`, from
    x, dy, dxg [M, N] bf16;  rstd, dsq [M, 1] (or [M]) fp32;  w, g [N] fp32
    xhat = x * rstd
    dx = rstd * (dy * w - xhat * mean(xhat * dy * w)) + 2 * x * dsq + dxg * g
    y = xhat * w;  xg = x * g;  dw = sum_rows dy * xhat;  dg = sum_rows dxg * x
    """
    x, dy, dxg, w, g = (t.to(dtype) for t in (x, dy, dxg, w, g))
    rstd = rstd.to(dtype).view(-1, 1)
    dsq = dsq.to(dtype).view(-1, 1)
    xhat = x * rstd
    dyw = dy * w
    dx = (
        rstd * (dyw - xhat * (xhat * dyw).mean(dim=1, keepdim=True))
        + 2.0 * x * dsq
        + dxg * g
    )
    return dx, xhat * w, x * g, (dy * xhat).sum(dim=0), (dxg * x).sum(dim=0)


def pytorch_ro_ffn_inputs(
    x: torch.Tensor,
    w: torch.Tensor,
    w1: torch.Tensor,
    g: torch.Tensor,
    w_ro: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(h1, ro_proj, sq, rstd) from x [M, N], in plain differentiable ops with fp32 math and the Linears in x's
    dtype:

    rstd    = rsqrt(|x|^2 / N + eps)
    h1      = linear(x * rstd * w, w1)
    ro_proj = linear(x * g, w_ro)
    sq      = |x|^2  (fp32 [M, 1])
    """
    xf = x.float()
    sq = xf.square().sum(dim=1, keepdim=True)
    rstd = torch.rsqrt(sq / x.shape[1] + eps)
    y = (xf * rstd * w.float()).to(x.dtype)
    xg = (xf * g.float()).to(x.dtype)
    h1 = torch.nn.functional.linear(y, w1.to(x.dtype))
    ro_proj = torch.nn.functional.linear(xg, w_ro.to(x.dtype))
    return h1, ro_proj, sq, rstd
