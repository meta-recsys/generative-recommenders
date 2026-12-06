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

from typing import NamedTuple, Optional, Tuple

import torch
from generative_recommenders.ops.triton.triton_addmm import (
    maybe_triton_addmm_fwd,
    triton_addmm_bwd,
)
from generative_recommenders.ops.triton.triton_hstu_preprocess_bwd import (
    copy_u_grad_and_column_sum,
)
from generative_recommenders.ops.triton.triton_layer_norm import (
    compute_BLOCK_D,
    triton_weighted_layer_norm_bwd,
    triton_weighted_rms_norm_bwd,
    triton_weighted_rms_norm_fwd,
)
from generative_recommenders.ops.utils import (
    copy_if_different_ptr,
    is_sm100_plus,
    maybe_register_custom_op,
)
from torch.nn import functional as F

try:
    from generative_recommenders.fb.ultra.ops.fp8.fp8_addmm import (
        fp8_rowwise_quantize_addmm,
    )
    from generative_recommenders.fb.ultra.ops.fp8.layer_norm_quantization import (
        triton_weighted_layer_norm_quantization_fwd,
    )
    from hammer.ops.triton.triton_apply_rope import (
        triton_apply_rope_bwd,
        triton_apply_rope_fwd,
    )

    if is_sm100_plus():
        print("is sm100_plus architecture, loading hstu flash attention for blackwell")
        torch.ops.load_library(
            "//generative_recommenders/fb/ultra/ops/blackwell/hstu_attention:hstu_flash_attention"
        )
    print("loading hstu flash attention for general architecture")
    torch.ops.load_library(
        "//generative_recommenders/ops/cpp/hstu_attention:hstu_flash_attention"
    )
except Exception as ex:
    print(f"Library importing error when importing library: {ex}")


def _fill_duvqk_impl(
    duvqk: torch.Tensor,
    _du: Optional[torch.Tensor],
    u: Optional[torch.Tensor],
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_out: torch.Tensor,
    seq_offsets: torch.Tensor,
    num_targets: Optional[torch.Tensor],
    attn_scale: Optional[torch.Tensor],
    softmax_lse: Optional[torch.Tensor],
    q_cos_weights: Optional[torch.Tensor],
    q_sin_weights: Optional[torch.Tensor],
    k_cos_weights: Optional[torch.Tensor],
    k_sin_weights: Optional[torch.Tensor],
    max_seq_len: int,
    alpha: float,
    max_attn_len: int,
    full_attn_size: int,
    contextual_seq_len: int,
    sort_by_length: bool,
    num_softmax_heads: int,
    use_bf16_dq_accum: bool,
    has_rotary_weights: bool,
    skip_u: bool,
    silu_u: bool,
    num_heads: int,
    attn_dim: int,
    hidden_dim: int,
    sm_margin: int,
) -> None:
    """Writes du (if _du is given), dv, dq and dk into their column slices of
    duvqk. Eager calls it directly; under torch.compile it runs as the custom op
    _fill_duvqk. No argument may be named `out`: Inductor would treat the call
    as an out= mutation and stop merging common subexpressions across it."""
    if skip_u:
        dv, dq, dk = duvqk.split(
            [
                hidden_dim * num_heads,
                attn_dim * num_heads,
                attn_dim * num_heads,
            ],
            dim=1,
        )
    else:
        du, dv, dq, dk = duvqk.split(
            [
                hidden_dim * num_heads,
                hidden_dim * num_heads,
                attn_dim * num_heads,
                attn_dim * num_heads,
            ],
            dim=1,
        )
    dq = dq.view(-1, num_heads, attn_dim)
    dk = dk.view(-1, num_heads, attn_dim)
    dv = dv.view(-1, num_heads, hidden_dim)
    # Note: the two operations below update duvqk in place
    if is_sm100_plus():
        _dq, _dk, _dv = torch.ops.bw_hstu.bw_hstu_mha_bwd(
            max_seq_len,
            alpha,
            dout,
            q,
            k,
            v,
            dq,
            dk,
            dv,
            seq_offsets,
            True,  # causal
            num_targets,
            attn_scale,
            max_attn_len,
            full_attn_size,
            contextual_seq_len,
            sort_by_length,
            False,  # deterministic
            sm_margin,
            max_seq_len,  # max_q_len,
            None,  # seq_offsets_q,
            None,  # max_seq_len_tensor,
            None,  # contextual_seq_len_tensor,
            None,  # max_attn_len_tensor,
            None,  # min_full_attn_seq_len_tensor,
            1,  # num_groups
            num_softmax_heads,  # num_softmax_heads
            attn_out,  # out
            softmax_lse,  # lse
        )
    else:
        _dq, _dk, _dv = torch.ops.hstu.hstu_mha_bwd(
            max_seq_len,
            alpha,
            dout,
            q,
            k,
            v,
            dq,
            dk,
            dv,
            attn_out,
            seq_offsets,
            True,  # causal
            num_targets,
            attn_scale,
            max_attn_len,
            full_attn_size,
            contextual_seq_len,
            sort_by_length,
            False,  # deterministic
            sm_margin,
            0,  # max_q_len,
            None,  # seq_offsets_q,
            num_softmax_heads,  # num_softmax_heads,
            softmax_lse,
            use_bf16_dq_accum=use_bf16_dq_accum,
        )
    if has_rotary_weights:
        _dq = triton_apply_rope_bwd(
            grad=_dq,
            N=max_seq_len,
            seq_offsets=seq_offsets,
            # pyrefly: ignore [bad-argument-type]
            cos_rope=q_cos_weights,
            # pyrefly: ignore [bad-argument-type]
            sin_rope=q_sin_weights,
        )
        _dk = triton_apply_rope_bwd(
            grad=_dk,
            N=max_seq_len,
            seq_offsets=seq_offsets,
            # pyrefly: ignore [bad-argument-type]
            cos_rope=k_cos_weights,
            # pyrefly: ignore [bad-argument-type]
            sin_rope=k_sin_weights,
        )
    copy_if_different_ptr(dq, _dq)
    copy_if_different_ptr(dk, _dk)
    copy_if_different_ptr(dv, _dv)
    if _du is not None:
        if silu_u:
            # pyre-ignore[61]: `du` is always defined in the else branch above
            torch.ops.aten.silu_backward(_du, u, grad_input=du)
        else:
            # pyre-ignore[61]: `du` is always defined in the else branch above
            copy_if_different_ptr(du, _du)


_fill_duvqk = maybe_register_custom_op(
    "generative_recommenders::cuda_hstu_preprocess_and_attention_fill_duvqk",
    mutates_args=("duvqk",),
)(_fill_duvqk_impl)


@maybe_register_custom_op(
    "generative_recommenders::cuda_hstu_preprocess_and_attention_recompute_uvqk",
    mutates_args=(),
)
def _recompute_uvqk(
    x: torch.Tensor,
    w: torch.Tensor,
    y: Optional[torch.Tensor],
) -> torch.Tensor:
    return maybe_triton_addmm_fwd(x, w, y)


@_recompute_uvqk.register_fake
def _recompute_uvqk_fake(
    x: torch.Tensor,
    w: torch.Tensor,
    y: Optional[torch.Tensor],
) -> torch.Tensor:
    return torch.empty((x.size(0), w.size(1)), device=x.device, dtype=x.dtype)


def _uvqk_for_backward(
    x: torch.Tensor,
    w: torch.Tensor,
    y: Optional[torch.Tensor],
    optimize_compiled_backward: bool,
) -> torch.Tensor:
    """Under torch.compile with optimize_compiled_backward, the recompute goes
    through a separately named op so Inductor cannot merge it into the identical
    forward GEMM; merged, uvqk is saved for backward instead of recomputed and
    costs activation memory."""
    if torch.compiler.is_compiling() and optimize_compiled_backward:
        return _recompute_uvqk(x, w, y)
    return maybe_triton_addmm_fwd(x, w, y)


class _HeadRMSNormInputs(NamedTuple):
    flat_x: torch.Tensor
    weight: torch.Tensor
    rstd: torch.Tensor


def _head_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> Tuple[torch.Tensor, _HeadRMSNormInputs]:
    """RMSNorm of x [L, H, D] over D with a [D] scale shared across heads,
    into a new buffer. Also returns what the backward needs."""
    flat_x = x.reshape(-1, x.size(-1))
    y, rstd = triton_weighted_rms_norm_fwd(x=flat_x, weight=weight, eps=eps)
    return y.view(x.shape), _HeadRMSNormInputs(flat_x, weight, rstd)


def _head_rms_norm_bwd(
    dy: torch.Tensor, inputs: _HeadRMSNormInputs, eps: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    dx, dweight = triton_weighted_rms_norm_bwd(
        dy=dy.reshape(inputs.flat_x.shape),
        x=inputs.flat_x,
        weight=inputs.weight,
        rstd=inputs.rstd,
        eps=eps,
        BLOCK_D=compute_BLOCK_D(inputs.flat_x),
    )
    return dx.view(dy.shape), dweight


class _HSTUPreprocessAndAttentionFunction(torch.autograd.Function):
    @staticmethod
    # pyre-ignore [14]
    def forward(
        ctx,  # pyre-ignore [2]
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_bias: torch.Tensor,
        norm_eps: float,
        num_heads: int,
        attn_dim: int,
        hidden_dim: int,
        uvqk_weight: torch.Tensor,
        uvqk_bias: Optional[torch.Tensor],
        max_seq_len: int,
        seq_offsets: torch.Tensor,
        alpha: float,
        invalid_attn_mask_type: str,
        num_targets: Optional[torch.Tensor],
        rotary_weights: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
        attn_scale: Optional[torch.Tensor] = None,
        recompute_uvqk_in_backward: bool = False,
        recompute_normed_x_in_backward: bool = False,
        contextual_seq_len: int = 0,
        sort_by_length: bool = False,
        max_attn_len: Optional[int] = None,
        full_attn_size: Optional[int] = None,
        silu_u: bool = True,
        fp8_in_addmm_fwd: bool = False,
        num_softmax_heads: int = 0,
        skip_u: bool = False,
        use_bf16_dq_accum: bool = False,
        use_rms_norm: bool = False,
        fuse_u_grad_and_bias_grad: bool = False,
        optimize_compiled_backward: bool = False,
        q_norm_weight: Optional[torch.Tensor] = None,
        k_norm_weight: Optional[torch.Tensor] = None,
        qk_norm_eps: float = 1e-6,
        sm_margin: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        max_attn_len = max_attn_len or 0
        full_attn_size = full_attn_size or 0
        if use_rms_norm:
            assert not fp8_in_addmm_fwd, (
                "use_rms_norm is incompatible with fp8_addmm_fwd"
            )
            normed_x, x_rstd = triton_weighted_rms_norm_fwd(
                x=x,
                weight=norm_weight,
                eps=norm_eps,
            )
            # RMSNorm has no mean. Keep the saved-tensor slot so the backward
            # unpacking order is shared with the LayerNorm path.
            x_mean = torch.empty(0, dtype=torch.float32, device=x.device)
            BLOCK_D = compute_BLOCK_D(x)
            x_scale, normed_x_fp8 = None, None
        else:
            normed_x, x_mean, x_rstd, BLOCK_D, x_scale, normed_x_fp8 = (
                triton_weighted_layer_norm_quantization_fwd(
                    x=x,
                    weight=norm_weight,
                    bias=norm_bias,
                    eps=norm_eps,
                    quantize_output=fp8_in_addmm_fwd,
                )
            )
        # When silu_u is False and we want to recompute in backward, we split the weight
        # for u and vqk separately during training to compute them independently.
        # This avoids needing to clone u (which would otherwise keep the whole uvqk alive).
        if not skip_u and not silu_u and recompute_uvqk_in_backward:
            # Split the weights/biases to compute u and vqk separately
            u_weight, vqk_weight = uvqk_weight.split(
                [
                    hidden_dim * num_heads,
                    hidden_dim * num_heads
                    + attn_dim * num_heads
                    + attn_dim * num_heads,
                ],
                dim=1,
            )
            if uvqk_bias is not None:
                u_bias, vqk_bias = uvqk_bias.split(
                    [
                        hidden_dim * num_heads,
                        hidden_dim * num_heads
                        + attn_dim * num_heads
                        + attn_dim * num_heads,
                    ],
                    dim=0,
                )
            else:
                u_bias, vqk_bias = None, None
            if fp8_in_addmm_fwd:
                assert x_scale is not None and normed_x_fp8 is not None
                u = fp8_rowwise_quantize_addmm(
                    x=normed_x,
                    x_fp8=normed_x_fp8,
                    w=u_weight,
                    # pyrefly: ignore [bad-argument-type]
                    y=u_bias,
                    x_scale=x_scale,
                    custom_kernel=False,
                    is_inference=False,
                ).contiguous()
                vqk = fp8_rowwise_quantize_addmm(
                    x=normed_x,
                    x_fp8=normed_x_fp8,
                    w=vqk_weight,
                    # pyrefly: ignore [bad-argument-type]
                    y=vqk_bias,
                    x_scale=x_scale,
                    custom_kernel=False,
                    is_inference=False,
                ).contiguous()
            else:
                u = maybe_triton_addmm_fwd(normed_x, u_weight, u_bias).contiguous()
                vqk = maybe_triton_addmm_fwd(
                    normed_x, vqk_weight, vqk_bias
                ).contiguous()
            v, q, k = vqk.split(
                [
                    hidden_dim * num_heads,
                    attn_dim * num_heads,
                    attn_dim * num_heads,
                ],
                dim=1,
            )
            # uvqk is not used since we split the computation, but we need it
            # for saving in case recompute_uvqk_in_backward is False in a
            # different code path. Set to None to satisfy type checker.
            uvqk = None
        else:
            if fp8_in_addmm_fwd:
                assert (
                    x_scale is not None
                    and normed_x_fp8 is not None
                    and uvqk_bias is not None
                )
                uvqk = fp8_rowwise_quantize_addmm(
                    x=normed_x,
                    x_fp8=normed_x_fp8,
                    w=uvqk_weight,
                    y=uvqk_bias,
                    x_scale=x_scale,
                    custom_kernel=False,
                    is_inference=False,
                ).contiguous()
            else:
                uvqk = maybe_triton_addmm_fwd(
                    normed_x, uvqk_weight, uvqk_bias
                ).contiguous()
            if skip_u:
                v, q, k = uvqk.split(
                    [
                        hidden_dim * num_heads,
                        attn_dim * num_heads,
                        attn_dim * num_heads,
                    ],
                    dim=1,
                )
                u = None
            else:
                u, v, q, k = uvqk.split(
                    [
                        hidden_dim * num_heads,
                        hidden_dim * num_heads,
                        attn_dim * num_heads,
                        attn_dim * num_heads,
                    ],
                    dim=1,
                )
                if silu_u:
                    u = F.silu(u)
        if rotary_weights is not None:
            q_cos_weights = rotary_weights[0]
            q_sin_weights = rotary_weights[1]
            k_cos_weights = rotary_weights[2]
            k_sin_weights = rotary_weights[3]
            _q = triton_apply_rope_fwd(
                x=q.view(-1, num_heads, attn_dim),
                N=max_seq_len,
                seq_offsets=seq_offsets,
                cos_rope=q_cos_weights,
                sin_rope=q_sin_weights,
            ).view(-1, num_heads * attn_dim)
            _k = triton_apply_rope_fwd(
                x=k.view(-1, num_heads, attn_dim),
                N=max_seq_len,
                seq_offsets=seq_offsets,
                cos_rope=k_cos_weights,
                sin_rope=k_sin_weights,
            ).view(-1, num_heads * attn_dim)
            copy_if_different_ptr(q, _q)
            copy_if_different_ptr(k, _k)
        q = q.view(-1, num_heads, attn_dim)
        k = k.view(-1, num_heads, attn_dim)
        v = v.view(-1, num_heads, hidden_dim)
        if q_norm_weight is not None:
            assert k_norm_weight is not None, (
                "k_norm_weight must be provided when q_norm_weight is"
            )
            assert rotary_weights is None, (
                "qk_norm is not supported with rotary_weights"
            )
            # The pre-norm q/k stay views into uvqk (or are recomputed with
            # it), so the backward recomputes the norm from them.
            q = _head_rms_norm(q, q_norm_weight, qk_norm_eps)[0]
            k = _head_rms_norm(k, k_norm_weight, qk_norm_eps)[0]
        if is_sm100_plus():
            out, softmax_lse = torch.ops.bw_hstu.bw_hstu_mha_fwd(
                max_seq_len,
                alpha,
                q,
                k,
                v,
                seq_offsets,
                True,  # causal
                num_targets,
                attn_scale,
                max_attn_len,
                full_attn_size,
                contextual_seq_len,
                None,  # q_descale
                None,  # k_descale
                None,  # v_descale
                sm_margin,
                max_seq_len,  # max_q_len,
                None,  # seq_offsets_q,
                None,  # max_seq_len_tensor,
                None,  # contextual_seq_len_tensor,
                None,  # max_attn_len_tensor,
                None,  # min_full_attn_seq_len_tensor,
                1,  # num_groups
                num_softmax_heads,  # num_softmax_heads
            )
        else:
            out, softmax_lse = torch.ops.hstu.hstu_mha_fwd(
                max_seq_len,
                alpha,
                q,
                k,
                v,
                seq_offsets,
                True,  # causal
                num_targets,
                attn_scale,
                max_attn_len,
                full_attn_size,
                contextual_seq_len,
                None,  # q_descale
                None,  # k_descale
                None,  # v_descale
                sm_margin,
                0,  # max_q_len,
                None,  # seq_offsets_q,
                num_softmax_heads,  # num_softmax_heads,
            )
        # update ctx
        saved_tensors = [
            x,
            norm_weight,
            norm_bias,
            x_mean,
            x_rstd,
            uvqk_weight,
            seq_offsets,
            out,
        ]
        if num_softmax_heads > 0:
            saved_tensors.append(softmax_lse)
        if num_targets is not None:
            saved_tensors.append(num_targets)
        if attn_scale is not None:
            saved_tensors.append(attn_scale)
        if not recompute_normed_x_in_backward:
            saved_tensors.append(normed_x)
        if recompute_uvqk_in_backward:
            if uvqk_bias is not None:
                saved_tensors.append(uvqk_bias)
            if fp8_in_addmm_fwd:
                saved_tensors.append(x_scale)  # pyre-ignore
                saved_tensors.append(normed_x_fp8)  # pyre-ignore
        else:
            saved_tensors.append(uvqk)
        if rotary_weights is not None:
            saved_tensors.append(rotary_weights[0])
            saved_tensors.append(rotary_weights[1])
            saved_tensors.append(rotary_weights[2])
            saved_tensors.append(rotary_weights[3])
        if q_norm_weight is not None:
            saved_tensors.append(q_norm_weight)
            saved_tensors.append(k_norm_weight)
        ctx.save_for_backward(*saved_tensors)
        ctx.alpha = alpha
        ctx.invalid_attn_mask_type = invalid_attn_mask_type
        ctx.has_multiple_targets = num_targets is not None
        ctx.has_rotary_weights = rotary_weights is not None
        ctx.has_attn_scale = attn_scale is not None
        ctx.max_seq_len = max_seq_len
        ctx.max_attn_len = max_attn_len
        ctx.full_attn_size = full_attn_size
        ctx.recompute_normed_x_in_backward = recompute_normed_x_in_backward
        ctx.recompute_uvqk_in_backward = recompute_uvqk_in_backward
        ctx.hidden_dim = hidden_dim
        ctx.attn_dim = attn_dim
        ctx.num_heads = num_heads
        ctx.has_uvqk_bias = uvqk_bias is not None
        ctx.uvqk_bias_1d = uvqk_bias.dim() == 1 if uvqk_bias is not None else False
        ctx.norm_eps = norm_eps
        ctx.norm_BLOCK_D = BLOCK_D
        ctx.contextual_seq_len = contextual_seq_len
        ctx.sort_by_length = sort_by_length
        ctx.silu_u = silu_u
        ctx.skip_u = skip_u
        ctx.fp8_in_addmm_fwd = fp8_in_addmm_fwd
        ctx.num_softmax_heads = num_softmax_heads
        ctx.use_bf16_dq_accum = use_bf16_dq_accum
        ctx.use_rms_norm = use_rms_norm
        ctx.fuse_u_grad_and_bias_grad = (
            fuse_u_grad_and_bias_grad
            and not skip_u
            and not silu_u
            and uvqk_bias is not None
            and uvqk_bias.dim() == 1
            and x.is_cuda
        )
        ctx.optimize_compiled_backward = optimize_compiled_backward
        ctx.qk_norm = q_norm_weight is not None
        ctx.qk_norm_eps = qk_norm_eps
        ctx.sm_margin = sm_margin
        # pyrefly: ignore [bad-return]
        return u, out

    @staticmethod
    # pyre-ignore[14]
    def backward(
        ctx,  # pyre-ignore[2]
        _du: torch.Tensor,
        dout: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,  # d_x
        torch.Tensor,  # d_norm_weight
        torch.Tensor,  # d_norm_bias
        None,
        None,
        None,
        None,
        torch.Tensor,  # d_uvqk_weight
        torch.Tensor,  # d_uvqk_bias
        None,  # max_seq_len
        None,  # seq_offsets
        None,  # alpha
        None,  # invalid_attn_mask_type
        None,  # num_targets
        None,  # rotary_weights
        None,  # attn_scale
        None,  # recompute_uvqk_in_backward
        None,  # recompute_normed_x_in_backward
        None,  # contextual_seq_len
        None,  # sort_by_length
        None,  # max_attn_len
        None,  # full_attn_size
        None,  # silu_u
        None,  # fp8_in_addmm_fwd
        None,  # num_softmax_heads
        None,  # skip_u
        None,  # use_bf16_dq_accum
        None,  # use_rms_norm
        None,  # fuse_u_grad_and_bias_grad
        None,  # optimize_compiled_backward
        Optional[torch.Tensor],  # d_q_norm_weight
        Optional[torch.Tensor],  # d_k_norm_weight
        None,  # qk_norm_eps
        None,  # sm_margin
    ]:
        saved_tensors = ctx.saved_tensors
        x, norm_weight, norm_bias, x_mean, x_rstd, uvqk_weight, seq_offsets, out = (
            saved_tensors[:8]
        )
        idx = 8
        if ctx.num_softmax_heads > 0:
            softmax_lse = saved_tensors[idx]
            idx += 1
        else:
            softmax_lse = None
        if ctx.has_multiple_targets:
            num_targets = saved_tensors[idx]
            idx += 1
        else:
            num_targets = None
        if ctx.has_attn_scale:
            attn_scale = saved_tensors[idx]
            idx += 1
        else:
            attn_scale = None
        if ctx.recompute_normed_x_in_backward:
            if ctx.use_rms_norm:
                # No rstd reuse: see triton_weighted_rms_norm_fwd. The
                # recomputed rstd is discarded; the saved x_rstd is what the
                # backward below uses.
                normed_x, _ = triton_weighted_rms_norm_fwd(
                    x=x,
                    weight=norm_weight,
                    eps=ctx.norm_eps,
                )
            else:
                normed_x, _, _, _, _, _ = triton_weighted_layer_norm_quantization_fwd(
                    x=x,
                    weight=norm_weight,
                    bias=norm_bias,
                    eps=ctx.norm_eps,
                    mean=x_mean,
                    rstd=x_rstd,
                    quantize_output=ctx.fp8_in_addmm_fwd,
                )
        else:
            normed_x = saved_tensors[idx]
            idx += 1
        assert normed_x is not None
        if ctx.skip_u:
            if ctx.recompute_uvqk_in_backward:
                if ctx.has_uvqk_bias:
                    uvqk_bias = ctx.saved_tensors[idx]
                    idx += 1
                else:
                    uvqk_bias = None
                if ctx.fp8_in_addmm_fwd:
                    x_scale, normed_x_fp8 = ctx.saved_tensors[idx : idx + 2]
                    vqk = fp8_rowwise_quantize_addmm(
                        x=normed_x,
                        x_fp8=normed_x_fp8,
                        w=uvqk_weight,
                        # pyrefly: ignore [bad-argument-type]
                        y=uvqk_bias,
                        x_scale=x_scale,
                        custom_kernel=False,
                        is_inference=False,
                    )
                    idx += 2
                else:
                    vqk = _uvqk_for_backward(
                        normed_x,
                        uvqk_weight,
                        uvqk_bias,
                        ctx.optimize_compiled_backward,
                    ).contiguous()
            else:
                vqk = ctx.saved_tensors[idx]
                idx += 1
            v, q, k = vqk.split(
                [
                    ctx.hidden_dim * ctx.num_heads,
                    ctx.attn_dim * ctx.num_heads,
                    ctx.attn_dim * ctx.num_heads,
                ],
                dim=1,
            )
            u = None
        elif ctx.recompute_uvqk_in_backward:
            if ctx.has_uvqk_bias:
                uvqk_bias = saved_tensors[idx]
                idx += 1
            else:
                uvqk_bias = None
            if not ctx.silu_u:
                # When silu_u is False, we only recompute vqk (not u)
                # Split the weights/biases to extract vqk portion
                _, vqk_weight = uvqk_weight.split(
                    [
                        ctx.hidden_dim * ctx.num_heads,
                        ctx.hidden_dim * ctx.num_heads
                        + ctx.attn_dim * ctx.num_heads
                        + ctx.attn_dim * ctx.num_heads,
                    ],
                    dim=1,
                )
                vqk_bias = None
                if ctx.has_uvqk_bias:
                    # pyrefly: ignore [missing-attribute]
                    _, vqk_bias = uvqk_bias.split(
                        [
                            ctx.hidden_dim * ctx.num_heads,
                            ctx.hidden_dim * ctx.num_heads
                            + ctx.attn_dim * ctx.num_heads
                            + ctx.attn_dim * ctx.num_heads,
                        ],
                        dim=0,
                    )
                if ctx.fp8_in_addmm_fwd:
                    x_scale, normed_x_fp8 = saved_tensors[idx : idx + 2]
                    vqk = fp8_rowwise_quantize_addmm(
                        x=normed_x,
                        x_fp8=normed_x_fp8,
                        w=vqk_weight,
                        # pyrefly: ignore [bad-argument-type]
                        y=vqk_bias,
                        x_scale=x_scale,
                        custom_kernel=False,
                        is_inference=False,
                    )
                    idx += 2
                else:
                    vqk = _uvqk_for_backward(
                        normed_x,
                        vqk_weight,
                        vqk_bias,
                        ctx.optimize_compiled_backward,
                    ).contiguous()
                # Split vqk into v, q, k components
                v, q, k = vqk.split(
                    [
                        ctx.hidden_dim * ctx.num_heads,
                        ctx.attn_dim * ctx.num_heads,
                        ctx.attn_dim * ctx.num_heads,
                    ],
                    dim=1,
                )
                u = None
            else:
                # When silu_u is True, we recompute uvqk (all components)
                if ctx.fp8_in_addmm_fwd:
                    x_scale, normed_x_fp8 = saved_tensors[idx : idx + 2]
                    uvqk = fp8_rowwise_quantize_addmm(
                        x=normed_x,
                        x_fp8=normed_x_fp8,
                        w=uvqk_weight,
                        # pyrefly: ignore [bad-argument-type]
                        y=uvqk_bias,
                        x_scale=x_scale,
                        custom_kernel=False,
                        is_inference=False,
                    )
                    idx += 2
                else:
                    uvqk = _uvqk_for_backward(
                        normed_x,
                        uvqk_weight,
                        uvqk_bias,
                        ctx.optimize_compiled_backward,
                    ).contiguous()
                # Split uvqk into u, v, q, k components
                u, v, q, k = uvqk.split(
                    [
                        ctx.hidden_dim * ctx.num_heads,
                        ctx.hidden_dim * ctx.num_heads,
                        ctx.attn_dim * ctx.num_heads,
                        ctx.attn_dim * ctx.num_heads,
                    ],
                    dim=1,
                )
        else:
            uvqk = saved_tensors[idx]
            idx += 1
            # Split saved uvqk into u, v, q, k components
            u, v, q, k = uvqk.split(
                [
                    ctx.hidden_dim * ctx.num_heads,
                    ctx.hidden_dim * ctx.num_heads,
                    ctx.attn_dim * ctx.num_heads,
                    ctx.attn_dim * ctx.num_heads,
                ],
                dim=1,
            )
        if ctx.has_rotary_weights:
            q_cos_weights, q_sin_weights, k_cos_weights, k_sin_weights = saved_tensors[
                idx : idx + 4
            ]
            idx += 4
        else:
            q_cos_weights, q_sin_weights, k_cos_weights, k_sin_weights = (
                None,
                None,
                None,
                None,
            )
        q_norm_weight: Optional[torch.Tensor] = None
        k_norm_weight: Optional[torch.Tensor] = None
        if ctx.qk_norm:
            q_norm_weight, k_norm_weight = saved_tensors[idx : idx + 2]
            idx += 2

        if ctx.skip_u:
            duvqk = torch.empty(
                [
                    x.size(0),
                    ctx.hidden_dim * ctx.num_heads + ctx.attn_dim * ctx.num_heads * 2,
                ],
                device=x.device,
                dtype=x.dtype,
            )
        else:
            duvqk = torch.empty(
                [
                    x.size(0),
                    ctx.hidden_dim * ctx.num_heads * 2
                    + ctx.attn_dim * ctx.num_heads * 2,
                ],
                device=x.device,
                dtype=x.dtype,
            )
        q = q.view(-1, ctx.num_heads, ctx.attn_dim)
        k = k.view(-1, ctx.num_heads, ctx.attn_dim)
        v = v.view(-1, ctx.num_heads, ctx.hidden_dim)
        if (
            ctx.recompute_uvqk_in_backward and ctx.has_rotary_weights
        ):  # recompute ROPE on qk
            q = triton_apply_rope_fwd(
                x=q,
                N=ctx.max_seq_len,
                seq_offsets=seq_offsets,
                # pyrefly: ignore [bad-argument-type]
                cos_rope=q_cos_weights,
                # pyrefly: ignore [bad-argument-type]
                sin_rope=q_sin_weights,
            )
            k = triton_apply_rope_fwd(
                x=k,
                N=ctx.max_seq_len,
                seq_offsets=seq_offsets,
                # pyrefly: ignore [bad-argument-type]
                cos_rope=k_cos_weights,
                # pyrefly: ignore [bad-argument-type]
                sin_rope=k_sin_weights,
            )
        q_norm_inputs: Optional[_HeadRMSNormInputs] = None
        k_norm_inputs: Optional[_HeadRMSNormInputs] = None
        if q_norm_weight is not None and k_norm_weight is not None:
            q, q_norm_inputs = _head_rms_norm(q, q_norm_weight, ctx.qk_norm_eps)
            k, k_norm_inputs = _head_rms_norm(k, k_norm_weight, ctx.qk_norm_eps)

        # Under torch.compile with optimize_compiled_backward, duvqk is filled
        # through an op that declares it mutates duvqk, so the attention kernel
        # writes dq/dk/dv straight into their slices as in eager.
        fill_duvqk = (
            _fill_duvqk
            if torch.compiler.is_compiling() and ctx.optimize_compiled_backward
            else _fill_duvqk_impl
        )
        fuse_u_and_bias_grad = (
            ctx.fuse_u_grad_and_bias_grad
            and _du is not None
            and _du.stride(-1) == 1
            and _du.dtype == duvqk.dtype
        )
        fill_duvqk(
            duvqk=duvqk,
            # With fuse_u_and_bias_grad, copy_u_grad_and_column_sum below writes du.
            _du=None if ctx.skip_u or fuse_u_and_bias_grad else _du,
            u=u,
            dout=dout,
            q=q,
            k=k,
            v=v,
            attn_out=out,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            attn_scale=attn_scale,
            softmax_lse=softmax_lse,
            q_cos_weights=q_cos_weights,
            q_sin_weights=q_sin_weights,
            k_cos_weights=k_cos_weights,
            k_sin_weights=k_sin_weights,
            max_seq_len=ctx.max_seq_len,
            alpha=ctx.alpha,
            max_attn_len=ctx.max_attn_len,
            full_attn_size=ctx.full_attn_size,
            contextual_seq_len=ctx.contextual_seq_len,
            sort_by_length=ctx.sort_by_length,
            num_softmax_heads=ctx.num_softmax_heads,
            use_bf16_dq_accum=ctx.use_bf16_dq_accum,
            has_rotary_weights=ctx.has_rotary_weights,
            skip_u=ctx.skip_u,
            silu_u=ctx.silu_u,
            num_heads=ctx.num_heads,
            attn_dim=ctx.attn_dim,
            hidden_dim=ctx.hidden_dim,
            sm_margin=ctx.sm_margin,
        )
        d_q_norm_weight: Optional[torch.Tensor] = None
        d_k_norm_weight: Optional[torch.Tensor] = None
        if q_norm_inputs is not None and k_norm_inputs is not None:
            qk_width = ctx.num_heads * ctx.attn_dim
            dq, dk = duvqk[:, -2 * qk_width :].split(qk_width, dim=1)
            dq = dq.view_as(q)
            dk = dk.view_as(k)
            dq_pre_norm, d_q_norm_weight = _head_rms_norm_bwd(
                dq.contiguous(), q_norm_inputs, ctx.qk_norm_eps
            )
            dk_pre_norm, d_k_norm_weight = _head_rms_norm_bwd(
                dk.contiguous(), k_norm_inputs, ctx.qk_norm_eps
            )
            dq.copy_(dq_pre_norm)
            dk.copy_(dk_pre_norm)
        if fuse_u_and_bias_grad:
            d_uvqk_bias = copy_u_grad_and_column_sum(_du, duvqk)
            d_uvqk_weight = torch.mm(normed_x.t(), duvqk)
            d_normed_x = torch.mm(duvqk, uvqk_weight.t())
        else:
            d_normed_x, d_uvqk_weight, d_uvqk_bias = triton_addmm_bwd(
                x=normed_x,
                w=uvqk_weight,
                dz=duvqk,
                is_y_1d=ctx.uvqk_bias_1d and ctx.has_uvqk_bias,
            )
        if ctx.use_rms_norm:
            # RMSNorm has no bias, so d_norm_bias is None. norm_bias is a
            # non-persistent zero buffer with requires_grad=False on this path.
            d_x, d_norm_weight = triton_weighted_rms_norm_bwd(
                dy=d_normed_x,
                x=x,
                weight=norm_weight,
                rstd=x_rstd,
                eps=ctx.norm_eps,
                BLOCK_D=ctx.norm_BLOCK_D,
            )
            d_norm_bias = None
        else:
            d_x, d_norm_weight, d_norm_bias = triton_weighted_layer_norm_bwd(
                dy=d_normed_x,
                x=x,
                weight=norm_weight,
                bias=norm_bias,
                mean=x_mean,
                rstd=x_rstd,
                learnable=True,
                eps=ctx.norm_eps,
                BLOCK_D=ctx.norm_BLOCK_D,
            )
        # pyre-ignore[7]
        return (
            d_x,
            d_norm_weight,
            d_norm_bias,
            None,
            None,
            None,
            None,
            d_uvqk_weight,
            d_uvqk_bias if ctx.has_uvqk_bias else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,  # skip_u
            None,  # use_bf16_dq_accum
            None,  # use_rms_norm
            None,  # fuse_u_grad_and_bias_grad
            None,  # optimize_compiled_backward
            d_q_norm_weight,
            d_k_norm_weight,
            None,  # qk_norm_eps
            None,  # sm_margin
        )
