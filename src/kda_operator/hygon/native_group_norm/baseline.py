"""Pinned performance baselines for the ``native_group_norm`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of the
high-performance vendor implementation and the pinned FlagGems implementation,
and the evaluator scores against the fastest of them on each timing case:

    baseline_ms = min(native_ms, cudnn_class_ms, flag_gems_ms)

Every member is a full Python call with the same boundary as the candidate:
allocate the outputs (``out``, ``mean``, ``rstd``), launch on the current
stream, return the tuple.  No member pre-allocates outputs or wraps a partial
sub-graph.

1. ``native_run`` — native ATen HIP composite implementation:
   ``torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)`` of
   torch 2.9.0+das.opt1.dtk2604 (HIP 6.3.26045).  This is the vendor
   high-performance counterpart on the Hygon DCU backend and the exact entry
   the oracle calls.  It is the CUDA/cuDNN-class representative on this target:
   the installed DTK exposes cuDNN/MIOpen and hipDNN runtime libraries, but
   neither PyTorch nor the DTK ships a callable/PyTorch ``group_norm`` entry
   that returns the ``(out, mean, rstd)`` tuple (see ``baseline-notes.md``).

2. ``cudnn_class_run`` — "(cuda, cudnn)" high-performance class representative.
   cuDNN/hipDNN on this installation has no callable/PyTorch ``group_norm``
   API; the vendor high-performance class for this operator is therefore the
   ATen HIP kernel path, identical to ``native_run`` next to this function.
   Kept as a distinct entry so the pool and result record both the native and
   the CUDA/cuDNN-class labels explicitly.

3. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.native_group_norm.native_group_norm``, which dispatches to
   ``flag_gems.ops.groupnorm.group_norm`` (one Triton program per ``(N*group)``
   row, 2-D tile ``[next_pow2(C/group), next_pow2(HxW)]``, fp32 mean/var/rsqrt).
   Full call: the same Python boundary and semantics as ``native_run``.
   ``flag_gems.enable`` is never called and no dispatch table is monkeypatched.

``native_aten_run`` is a control-only alias (``torch.ops.aten.native_group_norm``)
recorded for dispatch identity; it is not part of the pooled minimum.  The
public ``torch.group_norm`` / ``torch.nn.functional.group_norm`` entries return
only ``out`` (no ``mean``/``rstd``) on torch 2.9.0, so they cannot satisfy the
full-call contract boundary and are not pooled.

Baseline series: ``dcu_native_group_norm_best_of_native_torch_cudnn_flag_gems_5.4.0``
(Hygon BW1000 only); never compare with CANN/Ascend, NVIDIA ``native_pytorch``
or other reference kinds.
"""
import torch

from flag_gems.ops.native_group_norm import native_group_norm as _fg_native_group_norm

BASELINE_KIND = "dcu_native_group_norm_best_of_native_torch_cudnn_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das native_group_norm ATen HIP kernels full-call, "
    "cudnn-class vendor ATen HIP full-call, FlagGems 5.4.0 native_group_norm "
    "Triton full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_native_group_norm__pytorch_v1"
NATIVE_LABEL = (
    "native torch.native_group_norm full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen HIP composite kernel)"
)
CUDNN_LABEL = (
    "cuDNN/hipDNN has no callable/PyTorch group_norm API on this stack; the "
    "vendor CUDA/cuDNN-class performance is represented by the ATen HIP "
    "native_group_norm path in the pool"
)
FLAG_GEMS_LABEL = (
    "FlagGems 5.4.0 native_group_norm -> group_norm full-call on Hygon BW1000 "
    "(ops/groupnorm.py, ordinary Triton metacall, one program per N*group, "
    "2-D tile [next_pow2(C/group), next_pow2(HxW)], fp32 mean/var/rsqrt)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the pooled min): torch.ops.aten.native_group_norm "
    "alias of torch.native_group_norm; recorded for dispatch identity"
)


# ---------------------------------------------------------------- native (vendor)
def native_run(input, weight, bias, N, C, HxW, group, eps):
    """High-performance native ATen HIP native_group_norm (full call)."""
    return torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)


def cudnn_class_run(input, weight, bias, N, C, HxW, group, eps):
    """Vendor CUDA/cuDNN-class counterpart for the "(cuda, cudnn)" pool member.

    cuDNN/hipDNN on this stack exposes no callable/PyTorch ``group_norm`` API;
    the vendor high-performance class for this operator is the ATen HIP
    kernel path, identical to ``native_run`` next to this function.  Kept as a
    distinct entry so the pool and result record both labels explicitly.
    """
    return torch.native_group_norm(input, weight, bias, N, C, HxW, group, eps)


def native_aten_run(input, weight, bias, N, C, HxW, group, eps):
    """Control-only alias: exported aten overload of the same ATen HIP kernel."""
    return torch.ops.aten.native_group_norm(input, weight, bias, N, C, HxW, group, eps)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(input, weight, bias, N, C, HxW, group, eps):
    """Installed FlagGems 5.4.0 native_group_norm full call."""
    return _fg_native_group_norm(input, weight, bias, N, C, HxW, group, eps)


# Pool alias: evaluator requires a callable ``run`` in baseline.py.
def run(input, weight, bias, N, C, HxW, group, eps):
    """Same full-call boundary as the native torch entry (pool default)."""
    return native_run(input, weight, bias, N, C, HxW, group, eps)
