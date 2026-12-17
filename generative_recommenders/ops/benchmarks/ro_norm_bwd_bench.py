import math

import click
import torch

# @manual=//triton:triton
import triton
from generative_recommenders.ops.cutedsl.cutedsl_ro_norm_bwd import (
    ro_norm_bwd_cutedsl,
    supports,
)
from generative_recommenders.ops.pytorch.pt_ro_norm_bwd import pytorch_ro_norm_bwd
from generative_recommenders.ops.utils import is_sm100_plus

# buck2 run @mode/{opt,inplace} //generative_recommenders/ops/benchmarks:ro_norm_bwd_bench

Inputs = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]
Outputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _ro_norm_bwd(
    x: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    w: torch.Tensor,
    g: torch.Tensor,
    dsq: torch.Tensor,
    dxg: torch.Tensor,
) -> Outputs:
    """The op in plain ops with fp32 math; dx / y / xg in x's dtype, dw / dg in fp32, as the kernel returns."""
    dx, y, xg, dw, dg = pytorch_ro_norm_bwd(
        x, rstd, dy, w, g, dsq, dxg, dtype=torch.float32
    )
    return dx.to(x.dtype), y.to(x.dtype), xg.to(x.dtype), dw, dg


def _inputs(M: int, N: int, dtype: torch.dtype) -> Inputs:
    gen = torch.Generator(device="cuda").manual_seed(M)

    def randn(*shape: int, scale: float = 1.0) -> torch.Tensor:
        return torch.randn(*shape, generator=gen, device="cuda") * scale

    x = randn(M, N).to(dtype)
    rstd = torch.rsqrt(x.float().square().mean(dim=1, keepdim=True) + 1e-5)
    dy = randn(M, N, scale=1e-2).to(dtype)
    w = 1.0 + randn(N, scale=0.1)
    g = 1.0 + randn(N, scale=0.1)
    dsq = randn(M, 1, scale=1e-4)
    dxg = randn(M, N, scale=1e-2).to(dtype)
    return x, rstd, dy, w, g, dsq, dxg


def _supported(provider: str, N: int, dtype: torch.dtype) -> bool:
    if provider == "cutedsl":
        return dtype == torch.bfloat16 and is_sm100_plus() and supports(N)
    return True


@click.command()
@click.option("--max-m", type=int, default=4096, show_default=True)
@click.option("-n", type=int, default=16384, show_default=True)
@click.option("--dtype", type=str, default="bf16")
def main(max_m: int, n: int, dtype: str) -> None:
    if dtype == "bf16":
        pt_dtype = torch.bfloat16
    elif dtype == "fp16":
        pt_dtype = torch.float16
    else:
        raise ValueError(f"Unsupported data type: {dtype}.")

    compiled_ro_norm_bwd = torch.compile(_ro_norm_bwd, dynamic=False)
    configs: list[triton.testing.Benchmark] = [
        triton.testing.Benchmark(
            x_names=["M"],
            x_vals=[2**i for i in range(8, int(round(math.log2(max_m))) + 1)],
            line_arg="provider",
            line_vals=["pytorch", "inductor", "cutedsl"],
            line_names=["PyTorch", "Inductor", "CuTeDSL"],
            styles=[("blue", "-"), ("green", "-"), ("orange", "-")],
            ylabel="ms",
            plot_name=f"ro_norm_bwd-N{n}-{dtype}",
            args={"N": n, "dtype": pt_dtype},
        )
    ]

    @triton.testing.perf_report(configs)
    def bench_ro_norm_bwd(M: int, N: int, provider: str, dtype: torch.dtype) -> float:
        # -1 marks an unsupported provider, as in the other benchmarks here.
        if not _supported(provider, N, dtype):
            return -1
        inp = _inputs(M, N, dtype)
        if provider == "pytorch":
            fn = lambda: _ro_norm_bwd(*inp)  # noqa E731
        elif provider == "inductor":
            fn = lambda: compiled_ro_norm_bwd(*inp)  # noqa E731
        elif provider == "cutedsl":
            fn = lambda: ro_norm_bwd_cutedsl(*inp)  # noqa E731
        else:
            raise ValueError(f"unsupported provider: {provider}")
        # A CuTeDSL call takes longer on the host than on the GPU, which do_bench would
        # time, so replay in a CUDA graph. There is no L2 flush: below M=1024 the op's
        # traffic fits in L2.
        return triton.testing.do_bench_cudagraph(fn, rep=100)

    bench_ro_norm_bwd.run(print_data=True)


if __name__ == "__main__":
    main()
