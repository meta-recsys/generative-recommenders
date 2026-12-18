# pyre-strict
import os
from typing import List, Optional, Tuple

import click
import pandas as pd
import torch

# @manual=//triton:triton
import triton
from generative_recommenders.common import (
    apply_sampling,
    blackwell_tlx_unavailable,
    generate_sparse_seq_len,
    HammerKernel,
    set_use_runtime_max_seq_len,
)
from generative_recommenders.ops.cpp.cuda_hstu_attention import cuda_hstu_mha
from generative_recommenders.ops.hstu_attention import delta_hstu_mha, hstu_mha
from generative_recommenders.ops.utils import is_sm100_plus

try:
    from hammer.ops.ragged_hstu_attention import ragged_hstu_mha
    from hammer.utils import HammerKernel as HammerKernel2
except ImportError:
    pass


def _get_kernel(provider: str) -> HammerKernel:
    if provider == "triton":
        return HammerKernel.TRITON
    elif provider == "tlx":
        return HammerKernel.TLX
    elif provider == "pytorch":
        return HammerKernel.PYTORCH
    elif provider == "cutedsl":
        return HammerKernel.CUTEDSL
    else:
        raise ValueError(f"Unknown provider {provider}")


def _flops(
    batch_size: int,
    max_seqlen: int,
    attn_dim: int,
    hidden_dim: int,
    nheads: int,
    seq_offsets: torch.Tensor,
    mode: str = "fwd",
) -> float:
    assert mode in ["fwd", "bwd", "fwd_bwd"]
    ratio = 2.0  # triangular masking
    f1 = 0.0
    f2 = 0.0
    for i in range(batch_size):
        seq_len = int((seq_offsets[i + 1] - seq_offsets[i]).item())
        # (QK^T), dQ = d(QK^T)K, dK^T = Q^Td(QK^T)
        f1 += 2 * nheads * attn_dim * seq_len**2 // ratio
        # (QK^T)V, d(QK^T) = dOV^T, dV = (QK^T)^TdO,
        f2 += 2 * nheads * hidden_dim * seq_len**2 // ratio
    if mode == "fwd":
        return f1 + f2  # computes (QK^T) and (QK^T)V
    elif mode == "bwd":
        return 3 * f1 + 2 * f2  # computes (QK^T), dQ, dK, dV, d(QK^T)
    else:
        return 4 * f1 + 3 * f2


@click.command()
@click.option(
    "--batch-size",
    type=int,
    default=512,
)
@click.option("--heads", type=int, default=4)
@click.option("--attn-dim", type=int, default=128)
@click.option("--hidden-dim", type=int, default=128)
@click.option("--min-seq-len-log2", type=int, default=8)
@click.option("--max-seq-len-log2", type=int, default=13)
@click.option("--data-type", type=str, default="bf16")
@click.option("--seq-sparsity", type=float, default=0.95)
@click.option("--has-delta-q", type=bool, default=False)
@click.option("--delta-size", type=int, default=256)
@click.option("--target-size", type=int, default=20)
@click.option("--bench-backward", type=bool, default=True)
@click.option("--bench-forward", type=bool, default=True)
@click.option("--bench-tlx", type=bool, default=False)
@click.option("--bench-pytorch", type=bool, default=False)
@click.option("--bench-ragged", type=bool, default=True)
@click.option("--report-flops", type=bool, default=False)
@click.option("--return-result", type=bool, default=False)
@click.option("--max-attn-len", type=int, default=0)
@click.option("--min-full-attn-seq-len", type=int, default=0)
@click.option("--contextual-seq-len", type=int, default=0)
@click.option("--sampling-alpha", type=float, default=2.0)
@click.option("--triton-enable-tma", type=bool, default=False)
@click.option("--dynamic-attn-scale", type=bool, default=False)
@click.option("--num-softmax-heads", type=int, default=0)
@click.option(
    "--exact-seq-len",
    type=int,
    default=0,
    help="If > 0, benchmark this single sequence length instead of the "
    "power-of-two log2 sweep. Use for target workloads like 12288.",
)
def main(  # noqa: C901
    batch_size: int,
    heads: int,
    attn_dim: int,
    hidden_dim: int,
    min_seq_len_log2: int,
    max_seq_len_log2: int,
    data_type: str,
    seq_sparsity: float,
    has_delta_q: bool,
    delta_size: int,
    target_size: int,
    bench_backward: bool,
    bench_forward: bool,
    bench_tlx: bool,
    bench_pytorch: bool,
    bench_ragged: bool,
    report_flops: bool,
    return_result: bool,
    max_attn_len: int,
    min_full_attn_seq_len: int,
    contextual_seq_len: int,
    sampling_alpha: float,
    triton_enable_tma: bool,
    dynamic_attn_scale: bool,
    num_softmax_heads: int,
    exact_seq_len: int,
) -> Optional[Tuple[List[triton.testing.Benchmark], List[pd.DataFrame]]]:
    if exact_seq_len <= 0 and min_seq_len_log2 >= max_seq_len_log2:
        raise click.BadParameter(
            "must be less than --max-seq-len-log2",
            param_hint="--min-seq-len-log2",
        )

    # Bucket the TLX autotune key by the runtime max sequence length (rounded down
    # to a power of 2) so each benchmarked shape tunes its own config, instead of
    # collapsing every length to AUTOTUNE_MAX_SEQ_LEN == 1 and reusing the config
    # tuned on the first (smallest) shape.
    set_use_runtime_max_seq_len(True)

    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    if data_type == "fp32":
        dtype = torch.float32
    elif data_type == "fp16":
        dtype = torch.float16
    elif data_type == "bf16":
        dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported data type: {data_type}.")

    # The standard "triton" provider has no softmax path, so exclude it from
    # softmax runs and compare TLX against ragged Triton and flash_cuda_jagged.
    if num_softmax_heads > 0:
        line_vals = ["flash_cuda_jagged"]
        line_names = ["flash_cuda_jagged"]
        styles = [("green", "-")]
    else:
        line_vals = ["triton", "flash_cuda_jagged"]
        line_names = ["triton", "flash_cuda_jagged"]
        styles = [("blue", "-"), ("green", "-")]
    if bench_pytorch:
        line_vals.append("pytorch")
        line_names.append("PyTorch")
        styles.append(("green", "-"))
    if bench_ragged:
        line_vals.append("ragged")
        line_names.append("ragged")
        styles.append(("red", "-"))
    if bench_tlx and not blackwell_tlx_unavailable[0]:
        line_vals.append("tlx")
        line_names.append("tlx")
        styles.append(("cyan", "-"))
    # The only configuration HammerKernel.CUTEDSL implements.
    if (
        is_sm100_plus()
        and num_softmax_heads == heads
        and max_attn_len == 32
        and min_full_attn_seq_len == 1
        and contextual_seq_len == 0
        and target_size == 0
        and not has_delta_q
        and not dynamic_attn_scale
        and attn_dim == hidden_dim == 64
        and dtype == torch.bfloat16
    ):
        line_vals.append("cutedsl")
        line_names.append("cutedsl")
        styles.append(("magenta", "-"))

    bench_backward = False if has_delta_q else bench_backward
    modes = []
    if bench_forward:
        modes.append("fwd")
    if bench_backward:
        modes.append("bwd")
    assert len(modes) > 0

    seq_len_vals = (
        [exact_seq_len]
        if exact_seq_len > 0
        else [2**i for i in range(min_seq_len_log2, max_seq_len_log2)]
    )
    configs: List[triton.testing.Benchmark] = [
        triton.testing.Benchmark(
            x_names=["seq_len"],
            x_vals=seq_len_vals,
            line_arg="provider",
            line_vals=line_vals,
            line_names=line_names,
            styles=styles,
            ylabel="ms",
            plot_name=f"hstu-attn-b{batch_size}-h{heads}-d{attn_dim}-v{hidden_dim}--sparsity{seq_sparsity}-{mode}-{dtype}-target{target_size}-mattn{max_attn_len}-full{min_full_attn_seq_len}-c{contextual_seq_len}-sl_alpha{sampling_alpha}-triton_tma{triton_enable_tma}-dynamic_scale{dynamic_attn_scale}-num_softmax_heads{num_softmax_heads}",
            args={
                "batch_size": batch_size,
                "heads": heads,
                "attn_dim": attn_dim,
                "hidden_dim": hidden_dim,
                "dtype": dtype,
                "mode": mode,
                "seq_sparsity": seq_sparsity,
                "has_delta_q": has_delta_q,
                "delta_size": delta_size,
                "target_size": target_size,
                "bench_backward": bench_backward,
                "report_flops": report_flops,
                "max_attn_len": max_attn_len,
                "min_full_attn_seq_len": min_full_attn_seq_len,
                "contextual_seq_len": contextual_seq_len,
                "sampling_alpha": sampling_alpha,
                "triton_enable_tma": triton_enable_tma,
                "dynamic_attn_scale": dynamic_attn_scale,
                "num_softmax_heads": num_softmax_heads,
            },
        )
        for mode in modes
    ]

    @triton.testing.perf_report(configs)
    def _bench_hstu_attention(
        batch_size: int,
        heads: int,
        seq_len: int,
        attn_dim: int,
        hidden_dim: int,
        mode: str,
        provider: str,
        dtype: torch.dtype,
        seq_sparsity: float,
        has_delta_q: bool,
        delta_size: int,
        target_size: int,
        bench_backward: bool,
        report_flops: bool,
        max_attn_len: int,
        min_full_attn_seq_len: int,
        contextual_seq_len: int,
        sampling_alpha: float,
        triton_enable_tma: bool,
        dynamic_attn_scale: bool,
        num_softmax_heads: int,
    ) -> float:
        assert mode in ["fwd", "bwd"]
        warmup = 25
        rep = 1000
        torch.manual_seed(1001)  # for reproducibility
        alpha = 1.0 / attn_dim
        causal = True
        lengths = generate_sparse_seq_len(
            size=batch_size,
            max_seq_len=seq_len,
            sparsity=seq_sparsity,
            device=torch.device("cuda"),
        )
        lengths = apply_sampling(lengths, sampling_alpha, max_seq_len=seq_len)
        if has_delta_q:
            lengths = lengths + delta_size
            num_targets = torch.ones_like(lengths) * delta_size
            seq_len = seq_len + delta_size
        else:
            delta_size = 0
            num_targets = None
            if target_size != 0:
                num_targets = torch.randint(
                    1,
                    target_size + 1,
                    (batch_size,),
                    device=lengths.device,
                    dtype=lengths.dtype,
                )
                num_targets = torch.where(
                    num_targets > lengths, lengths, num_targets
                ).to(torch.int32)
        max_attn_len = max_attn_len if max_attn_len < seq_len else seq_len
        seq_offsets = torch.zeros(
            (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
        )
        seq_offsets[1:] = torch.cumsum(lengths, dim=0)
        L = int(seq_offsets[-1].item())
        x = torch.empty(
            (L, heads, attn_dim * 2 + hidden_dim),
            dtype=dtype,
            device=torch.device("cuda"),
        ).uniform_(-0.01, 0.01)
        q, k, v = torch.split(x, [attn_dim, attn_dim, hidden_dim], dim=-1)
        if provider == "cutedsl":
            # Head-contiguous q / k / v (read in place); the [L, H, 3 * D] split above would be copied every call.
            q, k, v = (
                torch.empty(
                    (L, 3, heads, attn_dim),
                    dtype=dtype,
                    device=torch.device("cuda"),
                )
                .uniform_(-0.01, 0.01)
                .unbind(1)
            )
        delta_q = torch.empty(
            (batch_size * delta_size, heads, attn_dim),
            dtype=dtype,
            device=torch.device("cuda"),
        ).uniform_(-0.1, 0.1)
        delta_x_offsets = torch.arange(0, delta_size, device=torch.device("cuda"))
        delta_x_offsets = (seq_offsets[1:] - delta_size).view(
            batch_size, 1
        ) + delta_x_offsets.view(1, delta_size)
        delta_x_offsets = delta_x_offsets.view(-1)
        attn_scale = torch.empty(
            (L,),
            dtype=torch.float32,
            device=torch.device("cuda"),
        ).uniform_(0.5, 1.0)

        # Only the backward sweep needs autograd. Requiring grad in the forward
        # sweep too makes every forward call save activations, which at large
        # (batch, seq_len) doubles memory across all providers and OOMs before
        # the backward sweep even starts.
        if bench_backward and mode == "bwd":
            q = q.requires_grad_(True)
            k = k.requires_grad_(True)
            v = v.requires_grad_(True)
        assert provider in [
            "triton",
            "pytorch",
            "flash_cuda_jagged",
            "flash_cuda",
            "tlx",
            "ragged",
            "cutedsl",
        ]
        if has_delta_q:
            fn = lambda: delta_hstu_mha(  # noqa E731
                max_seq_len=seq_len,
                alpha=alpha,
                delta_q=delta_q,
                k=k,
                v=v,
                seq_offsets=seq_offsets,
                num_targets=num_targets,
                kernel=_get_kernel(provider),
            )
        else:
            if provider == "flash_cuda_jagged":
                fn = lambda: cuda_hstu_mha(  # noqa E731
                    q=q,
                    k=k,
                    v=v,
                    alpha=alpha,
                    causal=True,
                    seq_offsets=seq_offsets.to(torch.int32),
                    attn_scale=attn_scale if dynamic_attn_scale else None,
                    max_seq_len=seq_len,
                    max_attn_len=max_attn_len,
                    min_full_attn_seq_len=min_full_attn_seq_len,
                    contextual_seq_len=contextual_seq_len,
                    num_targets=num_targets,
                    sort_by_length=False,
                    num_softmax_heads=num_softmax_heads,
                )
            elif provider == "flash_cuda":
                q, k, v = [
                    torch.randn(
                        batch_size,
                        seq_len,
                        heads,
                        attn_dim,
                        device="cuda",
                        dtype=dtype,
                        requires_grad=True,
                    )
                    for _ in range(3)
                ]
                fn = lambda: cuda_hstu_mha(  # noqa E731
                    q=q,
                    k=k,
                    v=v,
                    alpha=alpha,
                    causal=True,
                    max_seq_len=seq_len,
                    max_attn_len=max_attn_len,
                    min_full_attn_seq_len=min_full_attn_seq_len,
                    contextual_seq_len=contextual_seq_len,
                    num_targets=num_targets,
                    sort_by_length=False,
                    num_softmax_heads=num_softmax_heads,
                )
            elif provider == "cutedsl":
                fn = lambda: hstu_mha(  # noqa E731
                    max_seq_len=seq_len,
                    alpha=alpha,
                    q=q,
                    k=k,
                    v=v,
                    seq_offsets=seq_offsets,
                    causal=causal,
                    dropout_pr=0.0,
                    training=True,
                    max_attn_len=max_attn_len,
                    min_full_attn_seq_len=min_full_attn_seq_len,
                    num_softmax_heads=num_softmax_heads,
                    kernel=HammerKernel.CUTEDSL,
                )
            elif provider == "ragged":
                fn = lambda: ragged_hstu_mha(  # noqa E731
                    max_seq_len=seq_len,
                    alpha=alpha,
                    q=q,
                    k=k,
                    v=v,
                    seq_offsets=seq_offsets,
                    dropout_pr=0.0,
                    training=True,
                    invalid_attn_mask_type="lower_triangular",
                    num_targets=num_targets,
                    attn_scale=attn_scale if dynamic_attn_scale else None,
                    max_attn_len=max_attn_len,
                    contextual_seq_len=contextual_seq_len,
                    full_attn_size=min_full_attn_seq_len,
                    sort_by_length=True,
                    kernel=HammerKernel2.TRITON,
                    num_softmax_heads=num_softmax_heads,
                )
            else:
                fn = lambda: hstu_mha(  # noqa E731
                    max_seq_len=seq_len,
                    alpha=alpha,
                    q=q,
                    k=k,
                    v=v,
                    seq_offsets=seq_offsets,
                    causal=causal,
                    dropout_pr=0.0,
                    training=True,
                    num_targets=num_targets,
                    max_attn_len=max_attn_len,
                    contextual_seq_len=contextual_seq_len,
                    sort_by_length=provider != "tlx",
                    num_softmax_heads=num_softmax_heads,
                    kernel=_get_kernel(provider),
                    enable_tma=triton_enable_tma,
                )
        if mode == "bwd":
            o = fn()
            do = torch.randn_like(o)
            fn = lambda: torch.autograd.grad(  # noqa E731
                outputs=o,
                inputs=(q, k, v),
                grad_outputs=do,
                retain_graph=True,
            )
        ms = triton.testing.do_bench(fn, warmup=warmup, rep=rep)
        all_flops = _flops(
            batch_size, seq_len, attn_dim, hidden_dim, heads, seq_offsets, mode
        )
        if has_delta_q:
            all_flops = all_flops / seq_len * delta_size
        if report_flops:
            return all_flops / ms / 1e9
        else:
            return ms

    df = _bench_hstu_attention.run(
        print_data=True,
        show_plots=False,
        save_path="/tmp/" + os.environ["USER"],
        return_df=return_result,
    )

    if return_result:
        return configs, df


if __name__ == "__main__":
    main()
