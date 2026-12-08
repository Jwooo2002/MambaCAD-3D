"""Grouped selective scan. The CUDA path uses the study's FP32 reduction."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def cuda_extension():
    from torch.utils.cpp_extension import load

    root = Path(__file__).resolve().parent / "csrc"
    sources = [
        root / "cusoflex/selective_scan_oflex.cpp",
        root / "cusoflex/selective_scan_core_fwd.cu",
        root / "cusoflex/selective_scan_core_bwd.cu",
        root / "fixed_order_sum.cu",
    ]
    return load(
        name="mambacad_scan_fp32",
        sources=[str(path) for path in sources],
        extra_include_paths=[str(root)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3", "-std=c++17", "--use_fast_math", "--expt-relaxed-constexpr",
            "--expt-extended-lambda", "--threads", "1",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
        ],
    )


class _CudaScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, delta, A, B, C, D):
        out, states = cuda_extension().fwd(u, delta, A, B, C, D, None, False, 1, True)
        ctx.save_for_backward(u, delta, A, B, C, D, states)
        return out

    @staticmethod
    def backward(ctx, gradient):
        u, delta, A, B, C, D, states = ctx.saved_tensors
        grads = cuda_extension().bwd(
            u, delta, A, B, C, D, None, gradient.contiguous(), states, False, 1
        )
        return tuple(grads[:6])


def reference_scan(u, delta, A, B, C, D):
    """Direct recurrence for checking small inputs with ordinary PyTorch."""
    batch, groups, state_size, length = B.shape
    channels = u.shape[1] // groups
    a = A.reshape(groups, channels, state_size)
    state = u.new_zeros(batch, groups, channels, state_size)
    x = u.reshape(batch, groups, channels, length)
    dt = delta.reshape_as(x)
    outputs = []
    for i in range(length):
        step = dt[..., i, None]
        state = (step * a).exp() * state + step * B[:, :, None, :, i] * x[..., i, None]
        outputs.append((state * C[:, :, None, :, i]).sum(-1))
    return torch.stack(outputs, dim=-1).reshape_as(u) + D[:, None] * u


def selective_scan_fn(u, delta, A, B, C, D):
    if u.is_cuda:
        return _CudaScan.apply(u, delta, A, B, C, D)
    return reference_scan(u, delta, A, B, C, D)
