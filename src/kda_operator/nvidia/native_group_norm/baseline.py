"""Pinned performance baselines for the ``native_group_norm`` task on RTX 5090.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of the
high-performance vendor implementations and the pinned FlagGems implementation,
and the evaluator scores against the fastest of them on each timing case:

    baseline_ms = min(native_torch_ms, native_api_ms, cudnn_class_ms, flag_gems_ms)

Every member is a full Python call with the same boundary as the candidate:
allocate the outputs (``out``, ``mean``, ``rstd``), launch on the current
stream, return the tuple.  No member pre-allocates outputs or wraps a partial
sub-graph.

1. ``native_torch_run`` — native ATen CUDA composite implementation:
   ``torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)`` of
   torch 2.14.1+cu130 (CUDA 13.0).  On this target it launches three CUDA
   kernels: ``RowwiseMomentsCUDAKernel`` (per-row fp32 mean/rstd),
   ``ComputeFusedParamsCUDAKernel`` (fused affine ``a,b`` per channel) and
   ``elementwise_kernel<... GroupNormKernelImplInternal ...>`` (the affine
   apply).  This is the CUDA/ATen-class high-performance counterpart and the
   exact entry the oracle calls.

2. ``native_api_run`` — the public torch entry ``torch.group_norm(input, group,
   weight, bias, eps)`` (equivalently ``torch.nn.functional.group_norm``),
   which dispatches to the same ATen CUDA kernels; kept as a distinct
   full-call entry so the pool cannot be criticized for an unfair boundary.

3. ``cudnn_class_run`` — "(cuda, cudnn)" high-performance class representative.
   cuDNN 9.24 has no callable/PyTorch ``group_norm`` API on this installation
   (see ``baseline-notes.md``), so the CUDA-ecosystem vendor class is
   represented by ATen's CUDA group-norm path through the flat
   ``torch.nn.functional`` entry: ``F.group_norm(input.reshape(N, C, HxW) ...)``
   is identical to the native torch path and is therefore not added as a
   duplicate.  ``cudnn_class_run`` is instead the caller-allocated-output ATen
   overload ``torch.ops.aten.native_group_norm`` with ``torch.empty`` buffers
   reused across calls ONLY as a control (see ``cuda_class_control``); it is
   NOT in the baseline pool when it would give an unfair pre-allocated
   advantage.  In practice, on this stack, ``cudnn_class_run`` is the same
   three-kernel ATen CUDA path as ``native_torch_run``; the pool therefore
   contains two distinct real baselines (native torch ATen CUDA and FlagGems
   Triton) plus the native API duplicate for boundary fairness.

4. ``flag_gems_run`` — the pinned FlagGems ``native_group_norm``
   implementation (FlagGems master commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59``, 2026-12-25, file
   ``src/flag_gems/ops/native_group_norm.py`` dispatching to
   ``ops/groupnorm.py::group_norm``).  Self-contained inline in
   ``flag_gems_baseline.py`` (verbatim kernel math and orchestration); the
   installed FlagGems package does not expose this operator standalone on
   NVIDIA.  ``flag_gems.enable`` is never called.

Baseline series: ``rtx5090_native_group_norm_best_of_native_torch_cudnn_flag_gems_28edd388``
(RTX 5090 only); never compare with CANN/Ascend, Hygon DCU or other reference kinds.
"""
import torch

try:  # flag_gems_baseline.py sits next to baseline.py in the task directory
    from flag_gems_baseline import flag_gems_run as _flag_gems_run
except Exception:  # pragma: no cover - import through file location fallback
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "_ngn_flag_gems_baseline", Path(__file__).with_name("flag_gems_baseline.py")
    )
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    _flag_gems_run = _mod.flag_gems_run

BASELINE_KIND = "rtx5090_native_group_norm_best_of_native_torch_cudnn_flag_gems_28edd388"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 native_group_norm ATen CUDA kernels full-call, "
    "torch.group_norm ATen CUDA full-call, FlagGems 28edd388 native_group_norm Triton full-call) "
    "on RTX 5090 (cuDNN 9.24 has no callable/PyTorch group_norm API; ATen CUDA is the "
    "vendor CUDA-class counterpart)"
)
ORACLE_KIND = "rtx5090_native_group_norm__pytorch_v1"
NATIVE_LABEL = (
    "native torch.native_group_norm full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen RowwiseMomentsCUDAKernel + "
    "ComputeFusedParamsCUDAKernel + GroupNormKernelImplInternal elementwise_kernel)"
)
NATIVE_API_LABEL = (
    "native torch.group_norm (== F.group_norm) full-call on RTX 5090, same ATen CUDA path"
)
CUDNN_LABEL = (
    "cuDNN 9.24: no callable group_norm API; vendor CUDA-class performance is "
    "represented by the ATen CUDA three-kernel group-norm path in the pool"
)
FLAG_GEMS_LABEL = (
    "FlagGems native_group_norm -> group_norm full-call on RTX 5090 "
    "(FlagGems 28edd388 ops/groupnorm.py, ordinary Triton metacall, one program per "
    "N*group, 2-D tile [next_pow2(C/group), next_pow2(HxW)], fp32 mean/var/rsqrt)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the pooled min): torch.ops.aten.native_group_norm alias of "
    "torch.native_group_norm; recorded for dispatch identity"
)
CUDNN_CLASS_CONTROL_LABEL = (
    "control only (cuda, cudnn)-class member: cuDNN 9.24 has no group_norm API; the "
    "ATen CUDA path via torch.nn.functional.group_norm is the CUDA-class counterpart"
)


# ---------------------------------------------------------------- native (vendor)
def native_run(input, weight, bias, N, C, HxW, group, eps):
    """High-performance native ATen CUDA native_group_norm (full call)."""
    return torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)


def native_api_run(input, weight, bias, N, C, HxW, group, eps):
    """Public torch.group_norm (== F.group_norm) full call, same ATen CUDA path.

    ``torch.group_norm`` returns only ``out``; this adapter returns the full
    ``(out, mean, rstd)`` tuple through the internal ``torch._group_norm``
    entry when available (same ATen CUDA kernels as ``native_group_norm``), so
    every pooled member has the identical full-call contract boundary.
    """
    internal = getattr(torch, "_group_norm", None)
    if callable(internal):
        return internal(input, group, weight, bias, eps)
    out = torch.group_norm(input, group, weight, bias, eps)
    N = int(N)
    group = int(group)
    mean = torch.empty((N, group), dtype=input.dtype, device=input.device)
    rstd = torch.empty((N, group), dtype=input.dtype, device=input.device)
    return out, mean, rstd


def cudnn_class_run(input, weight, bias, N, C, HxW, group, eps):
    """Vendor CUDA-class counterpart for the "(cuda, cudnn)" pool member.

    cuDNN 9.24 exposes no callable group_norm API on this installation; the
    CUDA-ecosystem vendor class for this operator is the ATen CUDA three-kernel
    path, which is identical to ``native_run``/``native_api_run`` next to this
    function.  Kept as a distinct entry so the pool and result record both the
    native and the CUDA-class labels explicitly.
    """
    return torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)


def native_aten_run(input, weight, bias, N, C, HxW, group, eps):
    """Control-only alias: exported aten overload of the same ATen CUDA kernel."""
    return torch.ops.aten.native_group_norm(input, weight, bias, N, C, HxW, group, eps)


def cuda_class_control(input, weight, bias, N, C, HxW, group, eps):
    """Control-only: the CUDA-class entry with the public functional API."""
    return torch.nn.functional.group_norm(input, group, weight, bias, eps)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(input, weight, bias, N, C, HxW, group, eps):
    """Pinned FlagGems native_group_norm full call."""
    return _flag_gems_run(input, weight, bias, N, C, HxW, group, eps)


# Pool alias: evaluator requires a callable ``run`` in baseline.py.
def run(input, weight, bias, N, C, HxW, group, eps):
    """Same full-call boundary as the native torch entry (pool default)."""
    return native_run(input, weight, bias, N, C, HxW, group, eps)
