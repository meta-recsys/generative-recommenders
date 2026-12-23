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

import logging
import math
from typing import Optional

import torch
from generative_recommenders.common import HammerKernel, switch_to_contiguous_if_needed
from generative_recommenders.ops.pytorch.pt_hstu_attention import (
    pytorch_cached_hstu_mha,
    pytorch_hstu_mha,
)
from generative_recommenders.ops.triton.triton_hstu_attention import (
    triton_cached_hstu_mha,
    triton_hstu_mha,
)

try:
    # @manual=//generative_recommenders/ops/triton_aot:triton_ragged_hstu_attention
    from generative_recommenders.ops.triton_aot.triton_ragged_hstu_attention import (  # pyre-ignore[21]
        aot_triton_kernel_wrapper_cached_hstu_mha,
        aot_triton_kernel_wrapper_ragged_hstu_mha,
    )
except ImportError:

    def aot_triton_kernel_wrapper_cached_hstu_mha(
        *args: object,
        **kwargs: object,
    ) -> torch.Tensor:
        raise ImportError(
            "AOT-T is required for the TRITON_INFERENCE cached_hstu_mha kernel."
        )

    def aot_triton_kernel_wrapper_ragged_hstu_mha(
        *args: object,
        **kwargs: object,
    ) -> torch.Tensor:
        raise ImportError(
            "AOT-T is required for the TRITON_INFERENCE ragged_hstu_mha kernel."
        )


try:
    from hammer.ops.triton.cc.hstu_attention.triton_cc_hstu_attention import (
        triton_cc_hstu_mha,
    )
    from hammer.v2.ops.triton.template.tlx_bw_hstu_attention import (
        tlx_bw_hstu_mha_wrapper,
    )
except ImportError:
    tlx_bw_hstu_mha_wrapper = None
    from generative_recommenders.ops.triton.triton_hstu_attention import (
        triton_hstu_mha as triton_cc_hstu_mha,
    )
from torch.fx._symbolic_trace import is_fx_tracing

# Optional: nvidia-cutlass-dsl is heavy and the kernel is Blackwell-only.
_CUTEDSL_IMPORT_ERROR: Optional[ImportError] = None
try:
    from generative_recommenders.ops.cutedsl.cutedsl_hstu_local_attention import (
        cutedsl_hstu_local_attention,
        cutedsl_hstu_local_attention_supported,
        WINDOW as CUTEDSL_HSTU_WINDOW,
    )
except ImportError as e:
    _CUTEDSL_IMPORT_ERROR = e
    cutedsl_hstu_local_attention = None
    cutedsl_hstu_local_attention_supported = None
    CUTEDSL_HSTU_WINDOW = 32

logger: logging.Logger = logging.getLogger(__name__)

torch.fx.wrap("triton_hstu_mha")
torch.fx.wrap("triton_cached_hstu_mha")

_CUTEDSL_FALLBACK_WARNED: set[str] = set()


def _cutedsl_unsupported_reasons(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    alpha: float,
    causal: bool,
    num_softmax_heads: int,
    max_attn_len: int,
    min_full_attn_seq_len: int,
    contextual_seq_len: int,
    num_targets: Optional[torch.Tensor],
    attn_scale: Optional[torch.Tensor],
    dropout_pr: float,
    training: bool,
) -> list[str]:
    """Why HammerKernel.CUTEDSL cannot run this call; empty if it can."""
    reasons = []
    H = q.shape[1]
    if not (math.isfinite(alpha) and alpha > 0):
        reasons.append(f"alpha={alpha} (needs finite > 0)")
    if not causal:
        reasons.append("causal=False")
    if num_softmax_heads != H:
        reasons.append(f"num_softmax_heads={num_softmax_heads} (needs every head, {H})")
    if max_attn_len != CUTEDSL_HSTU_WINDOW:
        reasons.append(f"max_attn_len={max_attn_len} (needs {CUTEDSL_HSTU_WINDOW})")
    if min_full_attn_seq_len != 1:
        reasons.append(f"min_full_attn_seq_len={min_full_attn_seq_len} (needs 1)")
    if contextual_seq_len != 0:
        reasons.append(f"contextual_seq_len={contextual_seq_len}")
    if num_targets is not None:
        reasons.append("num_targets is set")
    if attn_scale is not None:
        reasons.append("attn_scale is set")
    if training and dropout_pr > 0.0:
        reasons.append(f"dropout_pr={dropout_pr}")
    if (
        cutedsl_hstu_local_attention_supported is not None
        and not cutedsl_hstu_local_attention_supported(q, k, v, seq_offsets)
    ):
        # No shapes with T: it changes every batch and would defeat the warn-once dedup.
        reasons.append(
            f"inputs q {q.dtype} head_dim {q.shape[2]}, v {v.dtype} head_dim {v.shape[2]}, "
            f"seq_offsets {seq_offsets.dtype}, on {q.device.type} "
            "(needs sm_100+ CUDA, bf16, head_dim 64, T * H * 64 < 2**31, int32 / int64 seq_offsets)"
        )
    return reasons


def _warn_cutedsl_fallback(reasons: list[str]) -> None:
    """Warn once per distinct message that a CUTEDSL request runs on Triton."""
    msg = (
        "hstu_mha: HammerKernel.CUTEDSL requested but falling back to the Triton kernel: "
        + "; ".join(reasons)
    )
    if msg not in _CUTEDSL_FALLBACK_WARNED:
        _CUTEDSL_FALLBACK_WARNED.add(msg)
        logger.warning(msg)


@torch.fx.wrap
def hstu_mha_cuda(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    num_targets: Optional[torch.Tensor] = None,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
) -> torch.Tensor:
    """TorchScript-friendly inference forwarder onto ``torch.ops.hstu.hstu_mha``.

    Bypasses the ``HammerKernel`` enum dispatch in :func:`hstu_mha` so the
    scripted graph has a single concrete C++ op to call. Mirrors the
    inference-only path of
    :func:`generative_recommenders.ops.cpp.cuda_hstu_attention.cuda_hstu_mha_inference_wrapper`
    with the subset of arguments :class:`STULayer` actually uses.
    """
    return torch.ops.hstu.hstu_mha(
        max_seq_len,
        alpha,
        q,
        k,
        v,
        seq_offsets,
        True,  # causal
        num_targets,
        None,  # attn_scale
        max_attn_len,
        0,  # min_full_attn_seq_len
        contextual_seq_len,
        None,  # q_descale
        None,  # k_descale
        None,  # v_descale
        False,  # sort_by_length
        False,  # deterministic
        0,  # sm_margin
        0,  # max_q_len
        None,  # seq_offsets_q
        0,  # num_softmax_heads
        False,  # training
        None,  # max_seq_len_tensor
        None,  # contextual_seq_len_tensor
        None,  # max_attn_len_tensor
        None,  # min_full_attn_seq_len_tensor
        1,  # num_groups
    )


def hstu_mha(
    max_seq_len: int,
    alpha: float,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    causal: bool = True,
    dropout_pr: float = 0.0,
    training: bool = True,
    num_targets: Optional[torch.Tensor] = None,
    attn_scale: Optional[torch.Tensor] = None,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    min_full_attn_seq_len: int = 0,
    num_softmax_heads: int = 0,
    sort_by_length: bool = False,
    kernel: HammerKernel = HammerKernel.PYTORCH,
    enable_tma: bool = False,
) -> torch.Tensor:
    _, H, _ = q.shape
    if not is_fx_tracing():
        torch._assert(max_seq_len > 0, "max_seq_len must be larger than 0")
        torch._assert(q.dim() == 3, "q must be 3-D")
        torch._assert(k.shape == q.shape, "k must be the same shape as q")
        torch._assert(v.dim() == 3, "v must be 3-D")
        torch._assert(v.shape[0] == q.shape[0], "wrong v shape[0]")
        torch._assert(v.shape[1] == H, "wrong v shape[1]")
        torch._assert(causal, "only support causal attention")
        torch._assert(
            num_softmax_heads == 0 or num_softmax_heads == H,
            "num_softmax_heads must be 0 or H",
        )

    if kernel in [
        HammerKernel.TRITON,
        HammerKernel.TLX,
        HammerKernel.TRITON_CC,
        HammerKernel.TRITON_INFERENCE,
    ]:
        if not is_fx_tracing() and kernel == HammerKernel.TRITON:
            torch._assert(q.is_cuda, "q must be CUDA tensor")
            torch._assert(k.is_cuda, "k must be CUDA tensor")
            torch._assert(v.is_cuda, "v must be CUDA tensor")
            torch._assert(seq_offsets.is_cuda, "seq_offsets must be CUDA tensor")
            torch._assert(dropout_pr < 1e-6, "dropout for triton path not implemented")
        if kernel != HammerKernel.TRITON:
            torch._assert(
                min_full_attn_seq_len == 0,
                "min_full_attn_seq_len is only implemented for PyTorch and Triton",
            )
        assert attn_scale is None, "attn_scale not implemented"
        q = switch_to_contiguous_if_needed(q)
        k = switch_to_contiguous_if_needed(k)
        v = switch_to_contiguous_if_needed(v)
        seq_offsets = seq_offsets.contiguous()

    if kernel == HammerKernel.TRITON:
        return triton_hstu_mha(
            N=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            min_full_attn_seq_len=min_full_attn_seq_len,
            sort_by_length=sort_by_length,
            enable_tma=enable_tma,
        )
    elif kernel == HammerKernel.TLX:
        if tlx_bw_hstu_mha_wrapper is None:
            raise ImportError(
                "hammer.v2 is required for the TLX kernel. "
                "Falling back to TRITON or PYTORCH kernel instead."
            )
        return tlx_bw_hstu_mha_wrapper(
            max_seq_len=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            attn_scale=(
                None
                if num_softmax_heads > 0
                else torch.tensor(1.0 / max_seq_len, device=q.device)
            ),
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            sort_by_length=sort_by_length,
            num_softmax_heads=num_softmax_heads,
        )
    elif kernel == HammerKernel.TRITON_CC:
        return triton_cc_hstu_mha(
            N=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
        )
    elif kernel == HammerKernel.CUTEDSL:
        if (
            cutedsl_hstu_local_attention is None
            or cutedsl_hstu_local_attention_supported is None
        ):
            raise ImportError(
                "The CUTEDSL kernel in hstu_mha is unavailable: "
                f"{_CUTEDSL_IMPORT_ERROR}"
            ) from _CUTEDSL_IMPORT_ERROR
        reasons = _cutedsl_unsupported_reasons(
            q,
            k,
            v,
            seq_offsets,
            alpha=alpha,
            causal=causal,
            num_softmax_heads=num_softmax_heads,
            max_attn_len=max_attn_len,
            min_full_attn_seq_len=min_full_attn_seq_len,
            contextual_seq_len=contextual_seq_len,
            num_targets=num_targets,
            attn_scale=attn_scale,
            dropout_pr=dropout_pr,
            training=training,
        )
        if not reasons:
            return cutedsl_hstu_local_attention(q, k, v, seq_offsets, alpha)
        if num_softmax_heads > 0:
            # Triton computes SiLU only: falling back would silently change the result.
            raise ValueError(
                "hstu_mha: HammerKernel.CUTEDSL does not support this softmax configuration: "
                + "; ".join(reasons)
            )
        _warn_cutedsl_fallback(reasons)
        return hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            causal=causal,
            dropout_pr=dropout_pr,
            training=training,
            num_targets=num_targets,
            attn_scale=attn_scale,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            min_full_attn_seq_len=min_full_attn_seq_len,
            num_softmax_heads=num_softmax_heads,
            sort_by_length=sort_by_length,
            kernel=HammerKernel.TRITON,
            enable_tma=enable_tma,
        )
    elif kernel == HammerKernel.TRITON_INFERENCE:
        return aot_triton_kernel_wrapper_ragged_hstu_mha(
            N=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            invalid_attn_mask_type="causal",
            num_targets=num_targets,
            attn_scale=attn_scale,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            full_attn_size=min_full_attn_seq_len,
            # Forward rather than pin to 0: the AOT-T kernel does not implement
            # softmax heads, and the wrapper asserts on that. Pinning would turn
            # an unsupported config into a silently wrong result.
            num_softmax_heads=num_softmax_heads,
        )
    else:
        return pytorch_hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            q=q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            causal=True,
            dropout_pr=dropout_pr,
            training=training,
            num_targets=num_targets,
            attn_scale=attn_scale,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            min_full_attn_seq_len=min_full_attn_seq_len,
        )


def delta_hstu_mha(
    max_seq_len: int,
    alpha: float,
    delta_q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    num_targets: Optional[torch.Tensor] = None,
    max_attn_len: int = 0,
    contextual_seq_len: int = 0,
    kernel: HammerKernel = HammerKernel.PYTORCH,
    enable_tma: bool = False,
) -> torch.Tensor:
    L, H, D = delta_q.shape
    B = seq_offsets.size(0) - 1
    DeltaSize = L // B
    if not is_fx_tracing():
        torch._assert(max_seq_len > 0, "max_seq_len must be larger than 0")
        torch._assert(delta_q.dim() == 3, "delta_q must be 3-D")
        torch._assert(L % B == 0, "delta_q must be padded")
        torch._assert(k.dim() == 3, "k must be 3-D")
        torch._assert(k.shape[1] == H, "wrong k shape[1]")
        torch._assert(k.shape[2] == D, "wrong k shape[2]")
        torch._assert(v.dim() == 3, "v must be 3-D")
        torch._assert(v.shape[1] == H, "wrong v shape[1]")
    if kernel in [
        HammerKernel.TRITON,
        HammerKernel.TRITON_CC,
        HammerKernel.TRITON_INFERENCE,
    ]:
        if not is_fx_tracing() and kernel == HammerKernel.TRITON:
            torch._assert(delta_q.is_cuda, "q must be CUDA tensor")
            torch._assert(seq_offsets.is_cuda, "seq_offsets must be CUDA tensor")
            if num_targets is not None:
                torch._assert(num_targets.is_cuda, "num_targets must be CUDA tensor")
        seq_offsets = seq_offsets.contiguous()
        delta_q = switch_to_contiguous_if_needed(delta_q)
        k = switch_to_contiguous_if_needed(k)
        v = switch_to_contiguous_if_needed(v)

    if kernel == HammerKernel.TRITON:
        return triton_cached_hstu_mha(
            N=max_seq_len,
            alpha=alpha,
            delta_q=delta_q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            enable_tma=enable_tma,
        )
    elif kernel == HammerKernel.TRITON_CC:
        return triton_cc_hstu_mha(
            N=max_seq_len,
            alpha=alpha,
            q=delta_q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            # pyrefly: ignore [unexpected-keyword]
            is_delta_q=True,
            # pyrefly: ignore [unexpected-keyword]
            delta_size=DeltaSize,
        )
    elif kernel == HammerKernel.TRITON_INFERENCE:
        # The AOT-T cached kernel has no contextual_seq_len parameter, so a
        # non-zero value cannot be honoured here. Fail instead of dropping it.
        assert contextual_seq_len == 0, (
            "contextual_seq_len is not implemented for the TRITON_INFERENCE "
            "delta_hstu_mha kernel."
        )
        delta_x_offsets = torch.arange(
            0,
            L + 1,
            DeltaSize,
            device=delta_q.device,
            dtype=seq_offsets.dtype,
        )
        return aot_triton_kernel_wrapper_cached_hstu_mha(
            N=max_seq_len,
            alpha=alpha,
            delta_q=delta_q,
            k=k,
            v=v,
            delta_x_offsets=delta_x_offsets,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            attn_scale=None,
            max_attn_len=max_attn_len,
            full_attn_size=0,
        )
    else:
        return pytorch_cached_hstu_mha(
            max_seq_len=max_seq_len,
            alpha=alpha,
            delta_q=delta_q,
            k=k,
            v=v,
            seq_offsets=seq_offsets,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
        )
