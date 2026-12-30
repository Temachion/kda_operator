"""Pinned performance baselines for the ``hardshrink_backward`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned full-call implementations and the evaluator scores against the faster of
the two on each timing case (``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the vendor high-performance implementation on the target:
   ``torch.ops.aten.hardshrink_backward(grad_out, self_t, lambd)`` of torch
   2.9.0+das.opt1.dtk2604, which dispatches straight to ATen's native
   CUDA/HIP out-of-place elementwise kernel
   ``at::native::vectorized_elementwise_kernel<4, hardshrink_backward_kernel_cuda>``
   (the CUDA-class vendor counterpart on the Hygon DCU backend; cuDNN itself
   ships no ``hardshrink_backward`` API).  This is the same entry point the
   delivered oracle uses, so it is the fair full-call boundary: one Python call
   that allocates the output, launches the compiled ATen kernel on the current
   stream and returns the new tensor.  Probe (torch.profiler) confirms the
   single ATen kernel above, ~2.9 us device time on 65536 fp32 elements and
   ~12.3-12.8 us / ~79-159 us full-call for small-medium / 4096x4096 shapes.
   The ``.grad_input`` overload requires a caller-allocated buffer and returns
   the same kernel result; it is timed only as a control and is **not** in the
   baseline pool (the candidate must allocate its own output, like the native
   out-of-place call).

2. ``flag_gems_run`` — the pinned FlagGems ``hardshrink_backward``
   implementation (FlagGems master commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59``, 2026-12-25, file
   ``src/flag_gems/ops/hardshrink_backward.py``; the container's installed
   FlagGems 5.4.0 does *not* ship ``hardshrink_backward``, see
   ``baseline-notes.md``).  The pinned function does
   ``grad_out.contiguous()`` / ``self_t.contiguous()`` (identity for the
   contiguous timing inputs), ``torch.empty_like`` for the output, and a
   1-D masked ``hardshrink_backward_kernel`` (``BLOCK_SIZE=1024``,
   ``num_warps=4``, fp32-staged ``tl.abs(x32) <= lambd`` -> zero else
   ``grad_out``) launched through the ordinary Triton metacall inside
   ``torch_device_fn.device(out.device)``.  Full call: the same Python
   boundary (``fn(grad_out, self_t, lambd)``) and semantics as ``native_run``;
   measured ~68 us (small/medium) and ~79 us (16-bit 4096x4096) / ~155 us
   (fp32 4096x4096) full-call, so native always wins ``min`` here.

The pinned FlagGems function is imported from a task-local copy of the exact
FlagGems source (``provenance/flag_gems_ops_hardshrink_backward.py``, sha256
``76b98e253b7a22bf76fd0739c96ec317389170499205b24bcafea11486096aeb``) with
``flag_gems.runtime.torch_device_fn`` from the installed FlagGems 5.4.0;
``flag_gems.enable`` is never called and no dispatch table is monkeypatched.
The evaluator imports this module before any timing and times all
implementations in the same process.

Baseline series: ``dcu_hardshrink_backward__best_of_native_torch_flag_gems_5.4.0``
(Hygon BW1000 only); never compare with CANN/Ascend or NVIDIA records.
"""
import importlib.util
from pathlib import Path

import torch

from flag_gems.runtime import torch_device_fn

HERE = Path(__file__).resolve().parent
_FLAG_GEMS_PATH = HERE / "provenance" / "flag_gems_ops_hardshrink_backward.py"
_spec = importlib.util.spec_from_file_location("pinned_flag_gems_hardshrink_backward", _FLAG_GEMS_PATH)
_fg_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fg_module)
_fg_hardshrink_backward = _fg_module.hardshrink_backward
_fg_torch_device_fn = torch_device_fn

BASELINE_KIND = "dcu_hardshrink_backward__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das torch.ops.aten.hardshrink_backward ATen HIP/CUDA kernel full-call, "
    "FlagGems 28edd388 hardshrink_backward Triton full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_hardshrink_backward__pytorch_v1"
NATIVE_LABEL = (
    "native torch torch.ops.aten.hardshrink_backward full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen native CUDA/HIP "
    "vectorized_elementwise_kernel, CUDA/cuDNN-class vendor counterpart; "
    "cuDNN has no hardshrink_backward API)"
)
FLAG_GEMS_LABEL = (
    "FlagGems hardshrink_backward full-call on Hygon BW1000 "
    "(FlagGems master 28edd388 ops/hardshrink_backward.py, ordinary Triton metacall, "
    "fp32-staged tl.abs(x32) <= lambd masked kernel, BLOCK_SIZE=1024, 4 warps; "
    "installed FlagGems 5.4.0 does not ship hardshrink_backward)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.hardshrink_backward with a "
    "caller-allocated grad_input buffer, same ATen kernel but pre-allocated output"
)


# ---------------------------------------------------------------- native (vendor)
def native_run(grad_out, self_t, lambd=0.5):
    """High-performance native ATen out-of-place hardshrink_backward (full call)."""
    return torch.ops.aten.hardshrink_backward(grad_out, self_t, lambd)


def native_aten_run(grad_out, self_t, lambd=0.5):
    """Control-only: same ATen kernel with a caller-allocated output buffer.

    Not in the baseline pool.  The buffer is allocated with ``torch.empty`` per
    call so the allocation cost matches the out-of-place baseline boundary.
    """
    buf = torch.empty_like(grad_out)
    return torch.ops.aten.hardshrink_backward.grad_input(grad_out, self_t, lambd, grad_input=buf)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(grad_out, self_t, lambd=0.5):
    """Pinned FlagGems hardshrink_backward full call (out-of-place, returns new tensor)."""
    return _fg_hardshrink_backward(grad_out, self_t, lambd)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the native_aten control.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
