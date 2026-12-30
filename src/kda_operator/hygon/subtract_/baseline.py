"""Pinned performance baselines for the ``subtract_`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned full-call implementations and the evaluator scores against the faster of
the two on each timing case (``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the vendor high-performance implementation on the target:
   the Tensor-method entry ``A.sub_(B, alpha=alpha)`` of torch
   2.9.0+das.opt1.dtk2604, which dispatches straight to ATen's native
   CUDA/HIP in-place kernel (the CUDA/cuDNN-class vendor counterpart on the
   Hygon DCU backend; cuDNN itself ships no ``subtract_``/``sub_`` API).
   ``A.sub_(B, alpha=alpha)`` is the same entry point the delivered oracle uses
   (``kwargs['A'].sub_(kwargs['B'], alpha=kwargs['alpha'])``), so it is the fair
   full-call boundary: one Python call that launches the compiled ATen kernel
   on the current stream and returns the mutated input alias, with no
   allocation.  Probe measured ~7.1-8.7 us for small/medium shapes and
   ~82 us (fp16/bf16) / ~160 us (fp32) for 4096x4096 on BW1000.

   The OpOverload entry ``torch.ops.aten.sub_`` is timed only as a control
   (``native_aten_run``) and is therefore **not** part of the baseline pool.

2. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.subtract_.subtract_(A, B, alpha=alpha)``.  In the installed
   package ``ops/subtract_.py`` is an API alias that dispatches to
   ``flag_gems.ops.sub.sub_(A, B, alpha=alpha)``, which runs the
   ``pointwise_dynamic``-wrapped ``sub_func(x, y, alpha)`` Triton kernel with
   ``out0=A`` (in-place).  Full call: the same Python boundary and semantics as
   ``native_run``; measured ~164-172 us/call with flat shape dependence
   (dominated by the pointwise_dynamic host path), slower than native on all 12
   timing cases.

Known deviation of the FlagGems 5.4.0 implementation: it computes the dense
pointwise result and writes it through the dynamic output path, which is
mathematically equivalent for NaN and signed-zero inputs only up to the float
arithmetic of ``x - y * alpha``; the evaluator therefore validates both
baselines against the frozen official tolerance and reports their exact-side
differences, but FlagGems is only a pinned performance comparator (it never
wins ``min(native, flag_gems)`` here).

The FlagGems package is imported only for its op function; ``flag_gems.enable``
is never called and no dispatch table is monkeypatched.
"""
import torch

from flag_gems.ops.subtract_ import subtract_ as _fg_subtract_

BASELINE_KIND = "dcu_subtract__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das Tensor.sub_() ATen HIP/CUDA kernel full-call, "
    "FlagGems 5.4.0 subtract_ full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_subtract__pytorch_v1"
NATIVE_LABEL = (
    "native torch Tensor.sub_() full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen native CUDA/HIP kernel, "
    "CUDA/cuDNN-class vendor counterpart; cuDNN has no subtract_/sub_ API)"
)
FLAG_GEMS_LABEL = (
    "FlagGems subtract_ full-call on Hygon BW1000 "
    "(flag_gems 5.4.0 subtract_ -> sub_ pointwise_dynamic kernel, in-place)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.sub_ OpOverload entry "
    "on Hygon BW1000"
)


# ---------------------------------------------------------------- native (vendor)
def native_run(A, B, *, alpha=1):
    """High-performance native ATen in-place subtraction via Tensor.sub_()."""
    return A.sub_(B, alpha=alpha)


def native_aten_run(A, B, *, alpha=1):
    """Control-only OpOverload entry ``torch.ops.aten.sub_`` (not in the pool)."""
    return torch.ops.aten.sub_(A, B, alpha=alpha)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(A, B, *, alpha=1):
    """Installed FlagGems 5.4.0 ``subtract_`` full call (in-place, returns A)."""
    return _fg_subtract_(A, B, alpha=alpha)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the native_aten control.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
