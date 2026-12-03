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
from typing import Optional

import torch
from generative_recommenders.common import (
    accelerator_supports_bf16,
    accelerator_unavailable,
    generate_sparse_seq_len,
    get_accelerator_device,
    HammerKernel,
    set_dev_mode,
)
from hypothesis import given, settings, strategies as st, Verbosity


class HSTUComputeTest(unittest.TestCase):
    @unittest.skipIf(*accelerator_unavailable)
    # pyre-ignore[56]
    @given(
        N=st.integers(min_value=1000, max_value=1000),
        D=st.integers(min_value=128, max_value=128),
        L=st.integers(min_value=512, max_value=512),
        concat_u=st.booleans(),
        concat_x=st.booleans(),
        mul_u_activation_type=st.sampled_from(["silu", "sigmoid", "none"]),
        group_norm=st.booleans(),
        num_heads=st.sampled_from([4]),
        training=st.just(False),
        recompute_y_in_backward=st.sampled_from([True, False]),
        dtype=st.sampled_from(
            [torch.float32, torch.bfloat16]
            if accelerator_supports_bf16()
            else [torch.float32]
        ),
    )
    @settings(
        deadline=None,
        verbosity=Verbosity.verbose,
        max_examples=20,
    )
    # pyre-ignore[2]
    def test_compute_output(self, *args, **kwargs) -> None:
        self._test_compute_output(
            *args,
            **kwargs,
            test_backward=True,
            ref_kernel=HammerKernel.PYTORCH,
            opt_kernel=HammerKernel.TRITON,
        )

    @unittest.skipIf(*accelerator_unavailable)
    # pyre-ignore[56]
    @given(
        N=st.just(1500000),
        D=st.just(512),
        L=st.just(512),
        concat_u=st.sampled_from([True]),
        concat_x=st.sampled_from([True]),
        mul_u_activation_type=st.sampled_from(["none"]),
        group_norm=st.sampled_from([False]),
        num_heads=st.sampled_from([4]),
        training=st.just(False),
        recompute_y_in_backward=st.sampled_from([False]),
        dtype=st.just(torch.bfloat16),
    )
    @settings(
        deadline=None,
        verbosity=Verbosity.verbose,
        max_examples=1,
    )
    # pyre-ignore[2]
    def test_long_sequences_compute_output(self, *args, **kwargs) -> None:
        self._test_compute_output(
            *args,
            **kwargs,
            test_backward=False,
            ref_kernel=HammerKernel.TRITON,
            opt_kernel=HammerKernel.TRITON,
            skip_comparisons=True,
        )

    def _test_compute_output(
        self,
        N: int,
        D: int,
        L: int,
        concat_u: bool,
        concat_x: bool,
        mul_u_activation_type: str,
        group_norm: bool,
        num_heads: int,
        training: bool,
        recompute_y_in_backward: bool,
        dtype: torch.dtype,
        test_backward: bool,
        ref_kernel: HammerKernel,
        opt_kernel: HammerKernel,
        skip_comparisons: bool = False,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
    ) -> None:
        from generative_recommenders.ops.hstu_compute import hstu_compute_output

        torch.manual_seed(0)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        device = get_accelerator_device()
        dropout_ratio = 0.3 if training else 0.0
        attn = (
            torch.empty((N, L), dtype=dtype, device=device)
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        u = (
            torch.empty((N, L), dtype=dtype, device=device)
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        norm_weight = (
            torch.empty(
                (L if not group_norm else num_heads,),
                dtype=dtype,
                device=device,
            )
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        norm_bias = (
            torch.empty(
                (L if not group_norm else num_heads,),
                dtype=dtype,
                device=device,
            )
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        norm_eps = 1e-6
        # When group_norm=True, only concat_ux = concat_u and concat_x is supported
        if group_norm:
            L_mult = 3 if (concat_u and concat_x) else 1
        else:
            L_mult = 1
            if concat_u:
                L_mult += 1
            if concat_x:
                L_mult += 1
        output_weight = (
            torch.empty((L * L_mult, D), dtype=dtype, device=device)
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        x = (
            torch.empty((N, D), dtype=dtype, device=device)
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )

        # ref
        ref_out = hstu_compute_output(
            attn=attn,
            u=u,
            x=x,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_eps=norm_eps,
            dropout_ratio=dropout_ratio,
            output_weight=output_weight,
            concat_u=concat_u,
            concat_x=concat_x,
            mul_u_activation_type=mul_u_activation_type,
            group_norm=group_norm,
            num_heads=num_heads,
            linear_dim=L // num_heads,
            training=training,
            recompute_y_in_backward=recompute_y_in_backward,
            kernel=ref_kernel,
        )
        dout = torch.randn_like(ref_out) * 0.1
        ref_out.backward(dout)
        if skip_comparisons:
            return
        # pyre-ignore[16]
        ref_dattn, attn.grad = attn.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_du, u.grad = u.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_norm_w, norm_weight.grad = norm_weight.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_norm_b, norm_bias.grad = norm_bias.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_dx, x.grad = x.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_output_w, output_weight.grad = output_weight.grad.detach().clone(), None

        # opt
        attn = attn.detach().clone().requires_grad_()
        u = u.detach().clone().requires_grad_()
        norm_weight = norm_weight.detach().clone().requires_grad_()
        norm_bias = norm_bias.detach().clone().requires_grad_()
        output_weight = output_weight.detach().clone().requires_grad_()
        x = x.detach().clone().requires_grad_()
        opt_out = hstu_compute_output(
            attn=attn,
            u=u,
            x=x,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_eps=norm_eps,
            dropout_ratio=dropout_ratio,
            output_weight=output_weight,
            concat_u=concat_u,
            concat_x=concat_x,
            mul_u_activation_type=mul_u_activation_type,
            group_norm=group_norm,
            num_heads=num_heads,
            linear_dim=L // num_heads,
            training=training,
            recompute_y_in_backward=recompute_y_in_backward,
            kernel=opt_kernel,
        )
        torch.testing.assert_close(
            ref_out,
            opt_out,
            atol=atol,
            rtol=rtol,
        )

        if test_backward:
            dout = dout.detach().clone()
            opt_out.backward(dout)
            # pyrefly: ignore [missing-attribute]
            opt_dattn, attn.grad = attn.grad.detach().clone(), None
            # pyrefly: ignore [missing-attribute]
            opt_du, u.grad = u.grad.detach().clone(), None
            # pyrefly: ignore [missing-attribute]
            opt_d_norm_w, norm_weight.grad = norm_weight.grad.detach().clone(), None
            # pyrefly: ignore [missing-attribute]
            opt_d_norm_b, norm_bias.grad = norm_bias.grad.detach().clone(), None
            # pyrefly: ignore [missing-attribute]
            opt_dx, x.grad = x.grad.detach().clone(), None
            opt_d_output_w, output_weight.grad = (
                # pyrefly: ignore [missing-attribute]
                output_weight.grad.detach().clone(),
                None,
            )
            torch.testing.assert_close(ref_du, opt_du)
            torch.testing.assert_close(ref_dattn, opt_dattn)
            torch.testing.assert_close(ref_d_norm_w, opt_d_norm_w)
            torch.testing.assert_close(ref_d_norm_b, opt_d_norm_b)
            torch.testing.assert_close(ref_dx, opt_dx)
            torch.testing.assert_close(ref_d_output_w, opt_d_output_w)

    @unittest.skipIf(*accelerator_unavailable)
    # pyre-ignore
    @given(
        batch_size=st.integers(4, 8),
        heads=st.integers(1, 4),
        max_uih_len=st.sampled_from([100, 128, 256, 1300]),
        max_targets=st.sampled_from([20, 512]),
        embedding_dim=st.sampled_from([16, 32, 64]),
        attn_dim=st.sampled_from([16, 32, 64, 128]),
        hidden_dim=st.sampled_from([16, 32, 64, 128]),
        causal=st.sampled_from([True]),
        has_multiple_targets=st.sampled_from([True, False]),
        dtype=st.sampled_from([torch.float32]),
        contextual_seq_len=st.sampled_from([0]),
        has_max_attn_len=st.sampled_from([False, True]),
        sort_by_length=st.sampled_from([True, False]),
        recompute_uvqk_in_backward=st.sampled_from([True, False]),
        recompute_normed_x_in_backward=st.sampled_from([True, False]),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=150,
        deadline=None,
    )
    # pyre-ignore[2]
    def test_preprocess_and_attention(self, *args, **kwargs) -> None:
        self._test_hstu_preprocess_and_attention(
            *args,
            **kwargs,
            test_backward=True,
            ref_kernel=HammerKernel.PYTORCH,
            real_kernel=HammerKernel.TRITON,
        )

    @unittest.skipIf(*accelerator_unavailable)
    def test_preprocess_and_attention_very_negative_logits(self) -> None:
        # q = 2 and k = -2 in every dim make every q.k * alpha exactly -128, so
        # 1 + exp(-qk) is inf.
        from generative_recommenders.ops.hstu_compute import (
            hstu_preprocess_and_attention,
        )

        set_dev_mode(True)
        torch.manual_seed(0)
        device = get_accelerator_device()
        heads, attn_dim, hidden_dim, embedding_dim = 2, 32, 32, 32
        lengths = torch.tensor([7, 40, 64, 1], device=device)
        seq_offsets = torch.zeros((5,), dtype=torch.int64, device=device)
        seq_offsets[1:] = torch.cumsum(lengths, dim=0)
        L = int(seq_offsets[-1].item())
        uvqk_dim = (hidden_dim * 2 + attn_dim * 2) * heads
        q_start = hidden_dim * 2 * heads
        k_start = q_start + attn_dim * heads
        uvqk_weight = torch.empty((embedding_dim, uvqk_dim), device=device).uniform_(
            -0.01, 0.01
        )
        uvqk_weight[:, q_start:] = 0.0
        uvqk_bias = torch.empty((uvqk_dim,), device=device).uniform_(-0.1, 0.1)
        uvqk_bias[q_start:k_start] = 2.0
        uvqk_bias[k_start:] = -2.0
        inputs = {
            "x": torch.empty((L, embedding_dim), device=device).uniform_(-0.1, 0.1),
            "norm_weight": torch.empty((embedding_dim,), device=device).uniform_(
                -0.1, 0.1
            ),
            "norm_bias": torch.empty((embedding_dim,), device=device).uniform_(
                -0.1, 0.1
            ),
            "uvqk_weight": uvqk_weight,
            "uvqk_bias": uvqk_bias,
        }
        dout = torch.randn((L, (hidden_dim * 2) * heads), device=device) * 0.01

        grads = {}
        for kernel in [HammerKernel.PYTORCH, HammerKernel.TRITON]:
            leaves = {
                n: t.detach().clone().requires_grad_() for n, t in inputs.items()
            }
            u, attn_output, _, _ = hstu_preprocess_and_attention(
                **leaves,
                norm_eps=1e-6,
                num_heads=heads,
                attn_dim=attn_dim,
                hidden_dim=hidden_dim,
                max_seq_len=int(lengths.max().item()),
                seq_offsets=seq_offsets,
                attn_alpha=1.0,
                causal=True,
                num_targets=None,
                max_attn_len=0,
                contextual_seq_len=0,
                recompute_uvqk_in_backward=False,
                recompute_normed_x_in_backward=False,
                sort_by_length=False,
                kernel=kernel,
            )
            torch.cat([u, attn_output], dim=1).backward(dout)
            # pyre-ignore[16]
            grads[kernel] = {n: t.grad for n, t in leaves.items()}

        for n, real in grads[HammerKernel.TRITON].items():
            self.assertTrue(bool(torch.isfinite(real).all()), f"non-finite d{n}")
            torch.testing.assert_close(grads[HammerKernel.PYTORCH][n], real)

    def _test_hstu_preprocess_and_attention(
        self,
        batch_size: int,
        heads: int,
        max_uih_len: int,
        max_targets: int,
        embedding_dim: int,
        attn_dim: int,
        hidden_dim: int,
        causal: bool,
        has_multiple_targets: bool,
        has_max_attn_len: bool,
        dtype: torch.dtype,
        ref_kernel: HammerKernel,
        real_kernel: HammerKernel,
        test_backward: bool,
        contextual_seq_len: int,
        sort_by_length: bool,
        recompute_uvqk_in_backward: bool,
        recompute_normed_x_in_backward: bool,
        sparsity: float = -1.0,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
    ) -> None:
        set_dev_mode(True)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        device = get_accelerator_device()

        from generative_recommenders.ops.hstu_compute import (
            hstu_preprocess_and_attention,
        )

        alpha = 1.0 / (attn_dim**0.5)
        if sparsity > 0.0:
            lengths = generate_sparse_seq_len(
                size=batch_size,
                max_seq_len=max_uih_len,
                sparsity=sparsity,
                device=device,
            )
        else:
            lengths = torch.randint(
                max_uih_len + 1, size=(batch_size,), device=device
            )

        num_targets = torch.randint(max_targets + 1, size=(batch_size,), device=device)
        lengths = lengths + num_targets
        max_seq_len = max_uih_len + max_targets
        if has_max_attn_len:
            max_attn_len = random.randint(1, max_uih_len // 5)
        else:
            max_attn_len = 0
        seq_offsets = torch.zeros(
            (batch_size + 1,), dtype=torch.int64, device=device
        )
        seq_offsets[1:] = torch.cumsum(lengths, dim=0)

        L = int(seq_offsets[-1].item())

        x = (
            torch.empty((L, embedding_dim), dtype=dtype, device=device)
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        norm_weight = (
            torch.empty((embedding_dim,), dtype=dtype, device=device)
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        norm_bias = (
            torch.empty(
                (embedding_dim,),
                dtype=dtype,
                device=device,
            )
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        norm_eps = 1e-6
        uvqk_weight = (
            torch.empty(
                (
                    embedding_dim,
                    (hidden_dim * 2 + attn_dim * 2) * heads,
                ),
                dtype=dtype,
                device=device,
            )
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )
        uvqk_bias = (
            torch.empty(
                (hidden_dim * 2 + attn_dim * 2) * heads,
                dtype=dtype,
                device=device,
            )
            .uniform_(-0.1, 0.1)
            .requires_grad_()
        )

        # ref implementation
        ref_u, ref_attn_output, _, _ = hstu_preprocess_and_attention(
            x=x,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_eps=norm_eps,
            num_heads=heads,
            attn_dim=attn_dim,
            hidden_dim=hidden_dim,
            uvqk_weight=uvqk_weight,
            uvqk_bias=uvqk_bias,
            max_seq_len=max_seq_len,
            seq_offsets=seq_offsets,
            attn_alpha=alpha,
            causal=causal,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            recompute_uvqk_in_backward=recompute_uvqk_in_backward,
            recompute_normed_x_in_backward=recompute_normed_x_in_backward,
            sort_by_length=sort_by_length,
            kernel=ref_kernel,
        )
        ref_out = ref_u + ref_attn_output
        dout = torch.randn_like(ref_out) * 0.01
        ref_out.backward(dout)

        # pyre-ignore
        ref_dx, x.grad = x.grad.clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_norm_weight, norm_weight.grad = norm_weight.grad.clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_norm_bias, norm_bias.grad = norm_bias.grad.clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_uvqk_weight, uvqk_weight.grad = uvqk_weight.grad.clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_d_uvqk_bias, uvqk_bias.grad = uvqk_bias.grad.clone(), None

        # real implementation
        x = x.detach().clone().requires_grad_()
        norm_weight = norm_weight.detach().clone().requires_grad_()
        norm_bias = norm_bias.detach().clone().requires_grad_()
        uvqk_weight = uvqk_weight.detach().clone().requires_grad_()
        uvqk_bias = uvqk_bias.detach().clone().requires_grad_()
        real_u, real_attn_output, _, _ = hstu_preprocess_and_attention(
            x=x,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            norm_eps=norm_eps,
            num_heads=heads,
            attn_dim=attn_dim,
            hidden_dim=hidden_dim,
            uvqk_weight=uvqk_weight,
            uvqk_bias=uvqk_bias,
            max_seq_len=max_seq_len,
            seq_offsets=seq_offsets,
            attn_alpha=alpha,
            causal=causal,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            recompute_uvqk_in_backward=recompute_uvqk_in_backward,
            recompute_normed_x_in_backward=recompute_normed_x_in_backward,
            sort_by_length=sort_by_length,
            kernel=real_kernel,
        )
        real_out = real_u + real_attn_output
        torch.testing.assert_close(
            ref_u,
            real_u,
            atol=atol,
            rtol=rtol,
        )
        torch.testing.assert_close(
            ref_attn_output,
            real_attn_output,
            atol=atol,
            rtol=rtol,
        )
        if test_backward:
            # real implementation
            dout = dout.detach().clone()
            real_out.backward(dout)
            (
                real_dx,
                real_d_norm_weight,
                real_d_norm_bias,
                real_d_uvqk_weight,
                real_d_uvqk_bias,
            ) = (
                # pyrefly: ignore [missing-attribute]
                x.grad.clone(),
                # pyrefly: ignore [missing-attribute]
                norm_weight.grad.clone(),
                # pyrefly: ignore [missing-attribute]
                norm_bias.grad.clone(),
                # pyrefly: ignore [missing-attribute]
                uvqk_weight.grad.clone(),
                # pyrefly: ignore [missing-attribute]
                uvqk_bias.grad.clone(),
            )
            torch.testing.assert_close(ref_dx, real_dx, atol=atol, rtol=rtol)
            torch.testing.assert_close(
                ref_d_norm_weight, real_d_norm_weight, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(
                ref_d_norm_bias, real_d_norm_bias, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(
                ref_d_uvqk_weight, real_d_uvqk_weight, atol=atol, rtol=rtol
            )
            torch.testing.assert_close(
                ref_d_uvqk_bias, real_d_uvqk_bias, atol=atol, rtol=rtol
            )

    @unittest.skipIf(*accelerator_unavailable)
    def test_layer_norm_mul_dropout_fwd_bias_check(self) -> None:
        from generative_recommenders.ops.triton.triton_hstu_linear import (
            triton_layer_norm_mul_dropout_fwd,
        )

        N, D = 256, 64
        device = get_accelerator_device()
        x = torch.randn(N, D, device=device)
        u = torch.randn(N, D, device=device)
        weight = torch.rand(D, device=device) + 0.5
        empty_bias = torch.empty(0, device=device)

        # LayerNorm still requires a (D,) bias, including the empty stand-in
        # that RMSNorm callers pass.
        for bad_bias in (torch.zeros(D - 1, device=device), empty_bias):
            with self.assertRaises(AssertionError):
                triton_layer_norm_mul_dropout_fwd(
                    x, u, weight, bad_bias, eps=1e-6, dropout_ratio=0.0, training=False
                )

        # RMSNorm accepts the empty bias and never reads it.
        y_empty = triton_layer_norm_mul_dropout_fwd(
            x,
            u,
            weight,
            empty_bias,
            eps=1e-6,
            dropout_ratio=0.0,
            training=False,
            use_rms_norm=True,
        )[0]
        y_real = triton_layer_norm_mul_dropout_fwd(
            x,
            u,
            weight,
            torch.randn(D, device=device),
            eps=1e-6,
            dropout_ratio=0.0,
            training=False,
            use_rms_norm=True,
        )[0]
        torch.testing.assert_close(y_empty, y_real, rtol=0, atol=0)
