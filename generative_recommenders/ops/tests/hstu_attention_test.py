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

# pyre-strict

import random
import unittest
from typing import List, Optional, Tuple

import torch
from generative_recommenders.common import (
    generate_sparse_seq_len,
    gpu_unavailable,
    HammerKernel,
    set_dev_mode,
)
from generative_recommenders.ops.jagged_tensors import split_2D_jagged
from generative_recommenders.ops.utils import is_sm100_plus
from hypothesis import given, settings, strategies as st, Verbosity
from triton.runtime.jit import JITFunction


def test_attn(
    batch_size: int,
    heads: int,
    max_uih_len: int,
    max_targets: int,
    attn_dim: int,
    hidden_dim: int,
    causal: bool,
    has_multiple_targets: bool,
    has_max_attn_len: bool,
    dtype: torch.dtype,
    test_backward: bool,
    ref_kernel: HammerKernel,
    real_kernel: HammerKernel,
    skip_comparisons: bool = False,
    sparsity: float = -1.0,
    contextual_seq_len: int = 0,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    enable_tma: bool = False,
) -> None:
    set_dev_mode(True)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    from generative_recommenders.ops.hstu_attention import hstu_mha

    alpha = 1.0 / (attn_dim**0.5)
    if sparsity > 0.0:
        lengths = generate_sparse_seq_len(
            size=batch_size,
            max_seq_len=max_uih_len,
            sparsity=sparsity,
            device=torch.device("cuda"),
        )
    else:
        lengths = torch.randint(
            max_uih_len + 1, size=(batch_size,), device=torch.device("cuda")
        )
    num_targets = torch.randint(
        1, max_targets + 1, size=(batch_size,), device=torch.device("cuda")
    )
    lengths = lengths + num_targets + contextual_seq_len
    max_seq_len = max_uih_len + max_targets + contextual_seq_len
    if has_max_attn_len:
        max_attn_len = random.randint(1, max_uih_len // 5)
    else:
        max_attn_len = 0
    seq_offsets = torch.zeros(
        (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
    )
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)

    L = int(seq_offsets[-1].item())
    q = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device=torch.device("cuda"))
        .uniform_(-0.1, 0.1)
        .requires_grad_()
    )
    k = (
        torch.empty((L, heads, attn_dim), dtype=dtype, device=torch.device("cuda"))
        .uniform_(-0.1, 0.1)
        .requires_grad_()
    )
    v = (
        torch.empty((L, heads, hidden_dim), dtype=dtype, device=torch.device("cuda"))
        .uniform_(-0.1, 0.1)
        .requires_grad_()
    )

    # ref implementation
    ref_out = hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        causal=causal,
        num_targets=num_targets if has_multiple_targets else None,
        dropout_pr=0.0,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=ref_kernel,
        enable_tma=enable_tma,
    )
    dout = torch.randn_like(ref_out)
    ref_out.backward(dout)

    if skip_comparisons:
        return

    # pyre-ignore
    ref_dv, v.grad = v.grad.clone(), None
    # pyrefly: ignore [missing-attribute]
    ref_dk, k.grad = k.grad.clone(), None
    # pyrefly: ignore [missing-attribute]
    ref_dq, q.grad = q.grad.clone(), None

    # triton implementation
    q = q.detach().clone().requires_grad_()
    k = k.detach().clone().requires_grad_()
    v = v.detach().clone().requires_grad_()
    dout = dout.detach().clone()
    real_out = hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        causal=causal,
        num_targets=num_targets if has_multiple_targets else None,
        dropout_pr=0.0,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=real_kernel,
        enable_tma=enable_tma,
    )

    torch.testing.assert_close(
        ref_out,
        real_out,
        atol=atol,
        rtol=rtol,
    )
    if test_backward:
        real_out.backward(dout)
        # pyrefly: ignore [missing-attribute]
        real_dq, real_dk, real_dv = q.grad.clone(), k.grad.clone(), v.grad.clone()
        torch.testing.assert_close(ref_dv, real_dv, atol=atol, rtol=rtol)
        torch.testing.assert_close(ref_dk, real_dk, atol=atol, rtol=rtol)
        torch.testing.assert_close(ref_dq, real_dq, atol=atol, rtol=rtol)


def test_delta_attn(
    batch_size: int,
    heads: int,
    max_uih_len: int,
    max_targets: int,
    delta_size: int,
    attn_dim: int,
    hidden_dim: int,
    has_multiple_targets: bool,
    has_max_attn_len: bool,
    dtype: torch.dtype,
    ref_kernel: HammerKernel,
    real_kernel: HammerKernel,
    contextual_seq_len: int = 0,
    atol: Optional[float] = None,
    rtol: Optional[float] = None,
    enable_tma: bool = False,
) -> None:
    set_dev_mode(True)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    from generative_recommenders.ops.hstu_attention import delta_hstu_mha

    alpha = 1.0 / (attn_dim**0.5)
    lengths = torch.randint(
        max_uih_len + 1, size=(batch_size,), device=torch.device("cuda")
    )
    num_targets = torch.randint(
        1, delta_size + 1, size=(batch_size,), device=torch.device("cuda")
    )
    lengths = lengths + delta_size + contextual_seq_len
    max_seq_len = max_uih_len + delta_size + contextual_seq_len
    if has_max_attn_len:
        max_attn_len = random.randint(1, max_uih_len // 5)
    else:
        max_attn_len = 0
    seq_offsets = torch.zeros(
        (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
    )
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)

    L = int(seq_offsets[-1].item())
    delta_q = torch.empty(
        (batch_size * delta_size, heads, attn_dim),
        dtype=dtype,
        device=torch.device("cuda"),
    ).uniform_(-0.1, 0.1)
    k = torch.empty(
        (L, heads, attn_dim), dtype=dtype, device=torch.device("cuda")
    ).uniform_(-0.1, 0.1)
    v = torch.empty(
        (L, heads, hidden_dim), dtype=dtype, device=torch.device("cuda")
    ).uniform_(-0.1, 0.1)

    # ref implementation
    ref_out = delta_hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        delta_q=delta_q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        num_targets=num_targets if has_multiple_targets else None,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=ref_kernel,
        enable_tma=enable_tma,
    )

    # real implementation
    real_out = delta_hstu_mha(
        max_seq_len=max_seq_len,
        alpha=alpha,
        delta_q=delta_q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        num_targets=num_targets if has_multiple_targets else None,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        kernel=real_kernel,
        enable_tma=enable_tma,
    )
    torch.testing.assert_close(
        ref_out,
        real_out,
        atol=atol,
        rtol=rtol,
    )


class HSTUAttentionTest(unittest.TestCase):
    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([20, 100, 128, 256]),
        max_targets=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([16, 32, 64, 128]),
        hidden_dim=st.sampled_from([16, 32, 64, 128]),
        causal=st.sampled_from([True]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(
            [torch.bfloat16, torch.float32]
            if torch.cuda.get_device_capability(torch.device("cuda"))[0] >= 8
            else [torch.float32]
        ),
        has_max_attn_len=st.sampled_from([True, False]),
        contextual_seq_len=st.sampled_from([0, 10]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=200,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_attn_triton(self, *args, **kwargs) -> None:
        test_attn(
            *args,
            **kwargs,
            test_backward=True,
            ref_kernel=HammerKernel.PYTORCH,
            real_kernel=HammerKernel.TRITON,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.just(64),
        heads=st.just(4),
        max_uih_len=st.sampled_from([32768]),
        max_targets=st.sampled_from([32]),
        attn_dim=st.just(128),
        hidden_dim=st.just(128),
        causal=st.sampled_from([True]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from([torch.bfloat16]),
        has_max_attn_len=st.sampled_from([True, False]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=5,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_attn_triton_long_seqs(self, *args, **kwargs) -> None:
        test_attn(
            *args,
            **kwargs,
            test_backward=True,
            ref_kernel=HammerKernel.TRITON,
            real_kernel=HammerKernel.TRITON,
            skip_comparisons=True,
            sparsity=1.0,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([100, 128, 256]),
        max_targets=st.sampled_from([20, 512]),
        delta_size=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([16, 32, 64, 128]),
        hidden_dim=st.sampled_from([16, 32, 64, 128]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(
            [torch.bfloat16, torch.float32]
            if torch.cuda.get_device_capability(torch.device("cuda"))[0] >= 8
            else [torch.float32]
        ),
        has_max_attn_len=st.sampled_from([False, True]),
        contextual_seq_len=st.sampled_from([0, 10]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=200,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_delta_attn_triton(self, *args, **kwargs) -> None:
        test_delta_attn(
            *args,
            **kwargs,
            ref_kernel=HammerKernel.PYTORCH,
            real_kernel=HammerKernel.TRITON,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([20, 100, 128]),
        max_targets=st.sampled_from([20, 512]),
        delta_size=st.sampled_from([20, 512]),
        attn_dim=st.sampled_from([16, 32, 64]),
        hidden_dim=st.sampled_from([16, 32, 64]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from(
            [torch.bfloat16, torch.float32]
            if torch.cuda.get_device_capability(torch.device("cuda"))[0] >= 8
            else [torch.float32]
        ),
        has_max_attn_len=st.sampled_from([False, True]),
        contextual_seq_len=st.sampled_from([0, 10]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=200,
        deadline=None,
    )
    def test_cache(
        self,
        batch_size: int,
        heads: int,
        max_uih_len: int,
        max_targets: int,
        delta_size: int,
        attn_dim: int,
        hidden_dim: int,
        has_multiple_targets: bool,
        dtype: torch.dtype,
        has_max_attn_len: bool,
        contextual_seq_len: int,
    ) -> None:
        set_dev_mode(True)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        from generative_recommenders.ops.hstu_attention import delta_hstu_mha, hstu_mha

        alpha = 1.0 / (attn_dim**0.5)
        lengths = torch.randint(
            max_uih_len + 1, size=(batch_size,), device=torch.device("cuda")
        )
        num_targets = torch.randint(
            1, delta_size + 1, size=(batch_size,), device=torch.device("cuda")
        )
        lengths = lengths + delta_size + contextual_seq_len
        max_seq_len = max_uih_len + delta_size + contextual_seq_len
        if has_max_attn_len:
            max_attn_len = random.randint(1, max_uih_len // 5)
        else:
            max_attn_len = 0
        seq_offsets = torch.zeros(
            (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
        )
        seq_offsets[1:] = torch.cumsum(lengths, dim=0)

        L = int(seq_offsets[-1].item())
        q = torch.empty(
            (L, heads, attn_dim),
            dtype=dtype,
            device=torch.device("cuda"),
        ).uniform_(-0.1, 0.1)
        _, delta_q = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=q.view(-1, heads * attn_dim),
            max_len_left=None,
            max_len_right=delta_size,
            offsets_left=torch.ops.fbgemm.asynchronous_complete_cumsum(
                lengths - delta_size
            ),
            offsets_right=None,
            kernel=HammerKernel.TRITON,
        )
        delta_q = delta_q.view(-1, heads, attn_dim)
        k = torch.empty(
            (L, heads, attn_dim), dtype=dtype, device=torch.device("cuda")
        ).uniform_(-0.1, 0.1)
        v = torch.empty(
            (L, heads, hidden_dim), dtype=dtype, device=torch.device("cuda")
        ).uniform_(-0.1, 0.1)
        prime_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            lengths - delta_size
        )

        # ref implementation
        ref_out = hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            causal=True,
            num_targets=num_targets if has_multiple_targets else None,
            dropout_pr=0.0,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            kernel=HammerKernel.TRITON,
        )
        _, delta_out = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=ref_out.view(-1, heads * hidden_dim),
            max_len_left=None,
            max_len_right=delta_size,
            offsets_left=prime_offsets,
            offsets_right=None,
            kernel=HammerKernel.TRITON,
        )
        delta_out = delta_out.view(-1, heads, hidden_dim)

        # real implementation
        real_delta_out = delta_hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            delta_q=delta_q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets if has_multiple_targets else None,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
        )
        torch.testing.assert_close(
            delta_out,
            real_delta_out,
        )


CUTEDSL_WINDOW = 32
CUTEDSL_HEAD_DIM = 64


def _cutedsl_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    seq_offsets: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp64 (out, dq, dk, dv): row i attends key j iff j <= i and (i - j <= 32 or i == L - 1); softmax(alpha * q.k)."""
    outs, dqs, dks, dvs = [], [], [], []
    offs = seq_offsets.tolist()
    for b in range(len(offs) - 1):
        s, e = offs[b], offs[b + 1]
        L = e - s
        qd, kd, vd = (t[s:e].detach().double().requires_grad_(True) for t in (q, k, v))
        i = torch.arange(L, device=q.device).view(L, 1)
        j = torch.arange(L, device=q.device).view(1, L)
        valid = (j <= i) & ((i - j <= CUTEDSL_WINDOW) | (i == L - 1))
        sc = (alpha * torch.einsum("ihd,jhd->hij", qd, kd)).masked_fill(
            ~valid, float("-inf")
        )
        out = torch.einsum("hij,jhd->ihd", torch.softmax(sc, dim=-1), vd)
        (out * dout[s:e].double()).sum().backward()
        outs.append(out.detach())
        dqs.append(qd.grad)
        dks.append(kd.grad)
        dvs.append(vd.grad)
    return torch.cat(outs), torch.cat(dqs), torch.cat(dks), torch.cat(dvs)


def _cutedsl_inputs(
    lengths: List[int], num_heads: int, seed: int = 0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = sum(lengths)
    q, k, v, dout = (
        torch.randn(
            (T, num_heads, CUTEDSL_HEAD_DIM), generator=g, device="cuda"
        ).bfloat16()
        for _ in range(4)
    )
    seq_offsets = torch.zeros(len(lengths) + 1, dtype=torch.int64, device="cuda")
    seq_offsets[1:] = torch.cumsum(torch.tensor(lengths, device="cuda"), 0)
    return q, k, v, dout, seq_offsets


class CuTeDSLHSTUAttentionTest(unittest.TestCase):
    def _assert_matches_reference(
        self,
        got: Tuple[torch.Tensor, ...],
        want: Tuple[torch.Tensor, ...],
    ) -> None:
        # Max error relative to the reference's largest magnitude.
        for name, g, w, tol in zip(
            ("out", "dq", "dk", "dv"), got, want, (1e-2, 2e-2, 2e-2, 2e-2)
        ):
            self.assertIsNotNone(g, name)
            self.assertEqual(g.shape, w.shape, name)
            if w.numel() == 0:
                continue
            self.assertTrue(
                torch.isfinite(g).all().item(), f"{name}: non-finite values"
            )
            err = (g.double() - w).abs().max().item()
            scale = max(w.abs().max().item(), 1e-6)
            self.assertLessEqual(
                err, tol * scale, f"{name}: max err {err:.3e} vs ref max {scale:.3e}"
            )

    def _check_kernel(
        self,
        lengths: List[int],
        num_heads: int,
        alpha: float,
        sm_margin: int = 0,
    ) -> None:
        from generative_recommenders.ops.cutedsl.cutedsl_hstu_local_attention import (
            cutedsl_hstu_local_attention,
        )

        q, k, v, dout, seq_offsets = _cutedsl_inputs(lengths, num_heads)
        q, k, v = (t.requires_grad_(True) for t in (q, k, v))
        out = cutedsl_hstu_local_attention(q, k, v, seq_offsets, alpha, sm_margin)
        out.backward(dout)
        self._assert_matches_reference(
            (out, q.grad, k.grad, v.grad),
            _cutedsl_reference(q, k, v, dout, seq_offsets, alpha),
        )

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    @given(
        lengths=st.lists(st.integers(0, 600), min_size=1, max_size=8),
        num_heads=st.sampled_from([1, 2, 4]),
        alpha=st.sampled_from([0.125, 0.3]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=20, deadline=None)
    def test_hstu_mha_cutedsl(
        self, lengths: List[int], num_heads: int, alpha: float
    ) -> None:
        """hstu_mha(kernel=CUTEDSL), fwd + bwd, on q / k / v sliced from one fused projection."""
        from generative_recommenders.ops.hstu_attention import hstu_mha

        q, k, v, dout, seq_offsets = _cutedsl_inputs(lengths, num_heads)
        T, H, D = q.shape
        qkv = torch.cat([q, k, v], dim=-1).requires_grad_(True)
        sq, sk, sv = qkv.split(D, dim=-1)
        out = hstu_mha(
            max_seq_len=max(max(lengths), 1),
            alpha=alpha,
            q=sq,
            k=sk,
            v=sv,
            seq_offsets=seq_offsets,
            causal=True,
            max_attn_len=CUTEDSL_WINDOW,
            min_full_attn_seq_len=1,
            num_softmax_heads=H,
            kernel=HammerKernel.CUTEDSL,
        )
        out.backward(dout)
        qkv_grad = qkv.grad
        assert qkv_grad is not None
        dq, dk, dv = qkv_grad.split(D, dim=-1)
        self._assert_matches_reference(
            (out, dq, dk, dv), _cutedsl_reference(q, k, v, dout, seq_offsets, alpha)
        )

    @unittest.skipIf(*gpu_unavailable)
    def test_hstu_mha_cutedsl_falls_back_to_triton_for_silu(self) -> None:
        """SiLU configurations fall back to Triton with a warning and match it exactly."""
        from generative_recommenders.ops.hstu_attention import hstu_mha

        q, k, v, _, seq_offsets = _cutedsl_inputs([100, 0, 257], 2)
        kwargs = {
            "max_seq_len": 257,
            "alpha": 0.125,
            "q": q,
            "k": k,
            "v": v,
            "seq_offsets": seq_offsets,
        }
        with self.assertLogs(
            "generative_recommenders.ops.hstu_attention", level="WARNING"
        ):
            got = hstu_mha(**kwargs, kernel=HammerKernel.CUTEDSL)
        want = hstu_mha(**kwargs, kernel=HammerKernel.TRITON)
        self.assertTrue(torch.equal(got, want))

    @unittest.skipIf(*gpu_unavailable)
    def test_hstu_mha_cutedsl_unsupported_softmax_raises(self) -> None:
        """Softmax configurations the kernel does not implement raise."""
        from generative_recommenders.ops.hstu_attention import hstu_mha

        q, k, v, _, seq_offsets = _cutedsl_inputs([100, 257], 2)
        for name, overrides in (
            ("window_16", {"max_attn_len": 16}),
            ("no_global_row", {"min_full_attn_seq_len": 0}),
            ("contextual", {"contextual_seq_len": 4}),
            ("zero_alpha", {"alpha": 0.0}),
        ):
            kwargs = {
                "max_seq_len": 257,
                "alpha": 0.125,
                "q": q,
                "k": k,
                "v": v,
                "seq_offsets": seq_offsets,
                "max_attn_len": CUTEDSL_WINDOW,
                "min_full_attn_seq_len": 1,
                "num_softmax_heads": 2,
                "kernel": HammerKernel.CUTEDSL,
            }
            kwargs.update(overrides)
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    hstu_mha(**kwargs)

    @unittest.skipIf(*gpu_unavailable)
    def test_hstu_mha_cutedsl_rejects_non_causal(self) -> None:
        from generative_recommenders.ops.hstu_attention import (
            _cutedsl_unsupported_reasons,
        )

        q, k, v, _, seq_offsets = _cutedsl_inputs([100], 2)
        reasons = _cutedsl_unsupported_reasons(
            q,
            k,
            v,
            seq_offsets,
            alpha=0.125,
            causal=False,
            num_softmax_heads=2,
            max_attn_len=CUTEDSL_WINDOW,
            min_full_attn_seq_len=1,
            contextual_seq_len=0,
            num_targets=None,
            attn_scale=None,
            dropout_pr=0.0,
            training=False,
        )
        self.assertIn("causal=False", reasons)

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    @given(
        lengths=st.lists(st.integers(0, 600), min_size=1, max_size=8),
        num_heads=st.sampled_from([1, 2, 4]),
        alpha=st.sampled_from([0.125, 0.3]),
        sm_margin=st.sampled_from([0, 32]),
    )
    @settings(verbosity=Verbosity.verbose, max_examples=20, deadline=None)
    def test_cutedsl_random_lengths(
        self, lengths: List[int], num_heads: int, alpha: float, sm_margin: int
    ) -> None:
        self._check_kernel(lengths, num_heads, alpha, sm_margin)

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    def test_cutedsl_edge_lengths(self) -> None:
        cases = [
            ("tiny", [1, 2, 33, 34]),
            # Around the 128 (fwd) and 96 (bwd) tile boundaries.
            ("tile_edges", [95, 96, 97, 127, 128, 129, 191, 192, 193]),
            ("with_empty", [0, 300, 0, 129, 0]),
            ("all_empty_but_one", [0, 0, 0, 4097]),
            ("long", [4097, 1]),
        ]
        for name, lengths in cases:
            with self.subTest(case=name):
                self._check_kernel(lengths, num_heads=2, alpha=0.125, sm_margin=32)

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    def test_cutedsl_strided_views_and_output_buffers(self) -> None:
        """Strided and misaligned q / k / v / dout, in-place dq / dk / dv views: bit-identical, other columns untouched."""
        from generative_recommenders.ops.cutedsl.cutedsl_hstu_local_attention import (
            build_plans,
            cutedsl_hstu_local_attn_bwd,
            cutedsl_hstu_local_attn_fwd,
        )

        H, D, alpha = 2, CUTEDSL_HEAD_DIM, 0.125
        q, k, v, dout, seq_offsets = _cutedsl_inputs([300, 0, 129, 1000, 2], H)
        T = q.shape[0]
        fwd_plan, bwd_plan = build_plans(seq_offsets, H, T)
        out, lse = cutedsl_hstu_local_attn_fwd(q, k, v, alpha, fwd_plan)
        dq, dk, dv = cutedsl_hstu_local_attn_bwd(
            q, k, v, out, dout, lse, alpha, bwd_plan
        )

        uvqk = torch.randn((T, 4 * H * D), device="cuda").bfloat16()
        su, sv, sq, sk = (x.view(T, H, D) for x in uvqk.split(H * D, dim=1))
        sv.copy_(v)
        sq.copy_(q)
        sk.copy_(k)
        duvqk = torch.full_like(uvqk, float("nan"))
        du, ddv, ddq, ddk = (x.view(T, H, D) for x in duvqk.split(H * D, dim=1))
        out_s, lse_s = cutedsl_hstu_local_attn_fwd(sq, sk, sv, alpha, fwd_plan)
        cutedsl_hstu_local_attn_bwd(
            sq, sk, sv, out_s, dout, lse_s, alpha, bwd_plan, dq=ddq, dk=ddk, dv=ddv
        )
        self.assertTrue(torch.equal(out_s, out))
        self.assertTrue(torch.equal(lse_s, lse))
        self.assertTrue(torch.equal(ddq, dq))
        self.assertTrue(torch.equal(ddk, dk))
        self.assertTrue(torch.equal(ddv, dv))
        self.assertTrue(
            torch.isnan(du).all().item(),
            "the u columns of the gradient buffer were written",
        )

        # Contiguous views at a 2-byte offset: misaligned for TMA, so they must be copied.
        def misaligned(t: torch.Tensor) -> torch.Tensor:
            buf = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
            view = buf[1:].view(t.shape)
            view.copy_(t)
            return view

        mq, mk, mv, mdout = (misaligned(t) for t in (q, k, v, dout))
        out_m, lse_m = cutedsl_hstu_local_attn_fwd(mq, mk, mv, alpha, fwd_plan)
        dq_m, dk_m, dv_m = cutedsl_hstu_local_attn_bwd(
            mq, mk, mv, misaligned(out_m), mdout, lse_m, alpha, bwd_plan
        )
        self.assertTrue(torch.equal(out_m, out))
        self.assertTrue(torch.equal(lse_m, lse))
        self.assertTrue(torch.equal(dq_m, dq))
        self.assertTrue(torch.equal(dk_m, dk))
        self.assertTrue(torch.equal(dv_m, dv))

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    def test_cutedsl_nonfinite_values_stay_in_their_sequence(self) -> None:
        """inf / NaN in one sequence's q, k, v or dout leaves the other sequences' out, lse, dq, dk, dv bit-identical.

        Run on all SMs and on one (one CTA walks every unit, through the load pipelines' steady state)."""
        from generative_recommenders.ops.cutedsl.cutedsl_hstu_local_attention import (
            build_plans,
            cutedsl_hstu_local_attn_bwd,
            cutedsl_hstu_local_attn_fwd,
        )

        # Neighbours on both sides of sequences shorter than the window, a tile, and the backward unit.
        lengths = [1, 1, 3, 130, 1, 97, 40]
        q, k, v, dout, seq_offsets = _cutedsl_inputs(lengths, 2)
        offs = seq_offsets.tolist()

        fwd_plan, bwd_plan = build_plans(seq_offsets, 2, q.shape[0])
        num_sms = torch.cuda.get_device_properties(q.device).multi_processor_count

        def run(
            inputs: Tuple[torch.Tensor, ...], sm_margin: int
        ) -> Tuple[torch.Tensor, ...]:
            qq, kk, vv, dd = inputs
            out, lse = cutedsl_hstu_local_attn_fwd(
                qq, kk, vv, 0.125, fwd_plan, sm_margin
            )
            dq, dk, dv = cutedsl_hstu_local_attn_bwd(
                qq, kk, vv, out, dd, lse, 0.125, bwd_plan, sm_margin
            )
            # lse is [H, T]: tokens on dim 0 like the others.
            return out, lse.t(), dq, dk, dv

        for sm_margin in (0, num_sms - 1):
            clean = run((q, k, v, dout), sm_margin)
            for b in (1, 3, 4, 5):
                for i, name in enumerate(("q", "k", "v", "dout")):
                    for val in (float("nan"), float("inf")):
                        inputs = [q, k, v, dout]
                        inputs[i] = inputs[i].clone()
                        inputs[i][offs[b] : offs[b + 1]] = val
                        got = run(tuple(inputs), sm_margin)
                        for s in range(len(lengths)):
                            if s == b:
                                continue
                            rows = slice(offs[s], offs[s + 1])
                            for g_name, c, g in zip(
                                ("out", "lse", "dq", "dk", "dv"), clean, got
                            ):
                                self.assertTrue(
                                    torch.equal(c[rows], g[rows]),
                                    f"sm_margin {sm_margin}: {val} in seq {b} {name} changed seq {s} {g_name}",
                                )

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    def test_cutedsl_no_host_sync(self) -> None:
        from generative_recommenders.ops.cutedsl.cutedsl_hstu_local_attention import (
            cutedsl_hstu_local_attention,
        )

        q, k, v, dout, seq_offsets = _cutedsl_inputs([300, 0, 129, 1000], 2)
        q, k, v = (t.requires_grad_(True) for t in (q, k, v))
        # The first call compiles (may sync); the steady state must not.
        cutedsl_hstu_local_attention(q, k, v, seq_offsets, 0.125).backward(dout)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            cutedsl_hstu_local_attention(q, k, v, seq_offsets, 0.125).backward(dout)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    def test_cutedsl_plan_kernels_compile_once(self) -> None:
        """All 8 "% 16" combinations of (B, fwd capacity, bwd capacity) reuse one Triton variant per plan kernel."""
        from generative_recommenders.ops.cutedsl import (
            cutedsl_hstu_local_attention as attn,
        )

        def variants(fn: JITFunction) -> int:
            return sum(len(c[0]) for c in fn.device_caches.values())

        H = 2
        seen = set()
        cases: List[Tuple[int, int]] = []
        # B in (512, 1024] keeps the scan's constexpr BLOCK_B at 1024.
        for B in range(1000, 1024):
            for T in range(200_000, 260_000, 7):
                units_f = (T // attn.TILE_M + B) * H
                units_f += units_f % 2
                units_b = (T // attn.BWD_OWN + B) * H
                bits = (B % 16 == 0, units_f % 16 == 0, units_b % 16 == 0)
                if bits not in seen:
                    seen.add(bits)
                    cases.append((B, T))
                if len(seen) == 8:
                    break
            if len(seen) == 8:
                break
        self.assertEqual(len(seen), 8)
        counts = []
        for B, T in cases:
            lengths = torch.full((B,), T // B, dtype=torch.int64, device="cuda")
            lengths[: T % B] += 1
            cu = torch.zeros(B + 1, dtype=torch.int64, device="cuda")
            cu[1:] = torch.cumsum(lengths, 0)
            attn.build_plans(cu, H, T)
            torch.cuda.synchronize()
            counts.append(
                (variants(attn._plan_scan_kernel), variants(attn._plan_units_kernel))
            )
        # Other tests may have compiled other BLOCK_B variants; none may appear after the first case.
        self.assertEqual(counts, [counts[0]] * len(counts))

    @unittest.skipIf(not is_sm100_plus(), "CuTeDSL kernel requires sm_100+ (Blackwell)")
    @unittest.skipIf(*gpu_unavailable)
    def test_cutedsl_unsupported_inputs_raise(self) -> None:
        from generative_recommenders.ops.cutedsl.cutedsl_hstu_local_attention import (
            build_plans,
            cutedsl_hstu_local_attention,
            cutedsl_hstu_local_attn_bwd,
            cutedsl_hstu_local_attn_bwd_windowed,
            cutedsl_hstu_local_attn_fwd,
        )

        q, k, v, dout, seq_offsets = _cutedsl_inputs([10, 20], 2)
        # T * H * D = 2**31 without allocating it.
        big = q[:1, :1].expand(2**24, 2, CUTEDSL_HEAD_DIM)
        for name, args, alpha in (
            ("fp32", (q.float(), k.float(), v.float(), seq_offsets), 0.125),
            (
                "head_dim_32",
                (q[..., :32], k[..., :32], v[..., :32], seq_offsets),
                0.125,
            ),
            ("shape_mismatch", (q, k[:-1], v, seq_offsets), 0.125),
            ("float_offsets", (q, k, v, seq_offsets.float()), 0.125),
            ("too_many_elements", (big, big, big, seq_offsets), 0.125),
            ("zero_alpha", (q, k, v, seq_offsets), 0.0),
            ("negative_alpha", (q, k, v, seq_offsets), -0.125),
            ("nan_alpha", (q, k, v, seq_offsets), float("nan")),
            ("inf_alpha", (q, k, v, seq_offsets), float("inf")),
            # fp32 alpha * log2(e) underflows / overflows.
            ("tiny_alpha", (q, k, v, seq_offsets), 1e-50),
            ("huge_alpha", (q, k, v, seq_offsets), 3e38),
        ):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    cutedsl_hstu_local_attention(*args, alpha=alpha)
        fwd_plan, bwd_plan = build_plans(seq_offsets, 2, q.shape[0])
        out, lse = cutedsl_hstu_local_attn_fwd(q, k, v, 0.125, fwd_plan)
        for bwd in (cutedsl_hstu_local_attn_bwd, cutedsl_hstu_local_attn_bwd_windowed):
            with self.subTest(case=f"{bwd.__name__}_zero_alpha"):
                with self.assertRaises(ValueError):
                    bwd(q, k, v, out, dout, lse, 0.0, bwd_plan)
