"""Pinned performance baselines for the ``negative_`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned full-call in-place implementations and the evaluator scores against the
faster of the two on each timing case
(``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the vendor high-performance implementation on the target:
   the Tensor-method entry ``A.neg_()`` of torch 2.9.0+das.opt1.dtk2604, which
   dispatches straight to ATen's native CUDA/HIP in-place kernel (the
   CUDA/cuDNN-class counterpart on the Hygon DCU backend; cuDNN itself ships no
   ``negative_`` / ``neg_`` API).  ``A.neg_()`` is the same entry point the
   delivered oracle uses (``getattr(a, 'neg_')()``), so it is the fair
   full-call boundary: one Python call that launches the compiled ATen kernel
   on the current stream and returns the mutated input alias, with no
   allocation.  Probe measured ~6.4-7.2 us for small/medium shapes and
   ~54 us (fp16/bf16) / ~105 us (fp32) for 4096x4096.

   The OpOverload entry ``torch.ops.aten.neg_(A)`` is a slower wrapper
   (~8.4-9.1 us for small/medium shapes on the same device) and is therefore
   **not** part of the baseline pool.  It is kept here as
   ``native_aten_run`` purely as a measurement control; the evaluator reports
   its latency next to the pool but never uses it for ``baseline_ms``.

2. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.negative_.negative_(A)``.  In the installed package
   ``ops/negative_.py`` is an API alias that dispatches to
   ``flag_gems.ops.neg.neg_(A)``, which runs the ``pointwise_dynamic``-wrapped
   ``neg_func`` Triton kernel with ``out0=A`` (in-place).  Full call: the same
   Python boundary and semantics as ``native_run``; measured ~137-143 us/call
   with flat shape dependence (dominated by the pointwise_dynamic host path),
   slower than native on all 12 timing cases.

Known deviation of the FlagGems 5.4.0 implementation: its ``-x`` Triton kernel
turns ``+0.0`` into ``+0.0`` (it does not flip the sign bit of zero) while
native ``neg_`` and IEEE negation produce ``-0.0``.  This is within the frozen
official contract tolerance (``torch.testing.assert_close`` treats ``+0`` and
``-0`` as equal) and FlagGems is only a pinned performance comparator (it never
wins ``min(native, flag_gems)`` here), but it does not satisfy the task's extra
signed-zero contract check; see ``baseline-notes.md``.

The FlagGems package is imported only for its op function; ``flag_gems.enable``
is never called and no dispatch table is monkeypatched.  Probe verified the
``aten::neg_`` dispatch dump and kernel are identical before/after the import
(native latency shows a ~5% measurement-order/state shift, so the evaluator
imports this module before any timing and times all implementations in the same
process).
"""
import torch

from flag_gems.ops.negative_ import negative_ as _fg_negative_

BASELINE_KIND = "dcu_negative__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das Tensor.neg_() ATen HIP/CUDA kernel full-call, "
    "FlagGems 5.4.0 negative_ full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_negative__pytorch_v1"
NATIVE_LABEL = (
    "native torch Tensor.neg_() full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen native CUDA/HIP kernel, "
    "CUDA/cuDNN-class vendor counterpart; cuDNN has no negative_/neg_ API)"
)
FLAG_GEMS_LABEL = (
    "FlagGems negative_ full-call on Hygon BW1000 "
    "(flag_gems 5.4.0 negative_ -> neg_ pointwise_dynamic kernel, in-place)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.neg_ OpOverload entry "
    "on Hygon BW1000, slower than Tensor.neg_() for small/medium shapes"
)


# ---------------------------------------------------------------- native (vendor)
def native_run(A):
    """High-performance native ATen in-place negation via Tensor.neg_() (full call)."""
    return A.neg_()


def native_aten_run(A):
    """Control-only OpOverload entry ``torch.ops.aten.neg_`` (not in the pool)."""
    return torch.ops.aten.neg_(A)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(A):
    """Installed FlagGems 5.4.0 ``negative_`` full call (in-place, returns A)."""
    return _fg_negative_(A)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the native_aten control.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
