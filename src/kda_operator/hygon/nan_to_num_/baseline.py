"""Pinned performance baselines for the ``nan_to_num_`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned full-call in-place implementations and the evaluator scores against the
faster of the two on each timing case
(``baseline_ms = min(native_ms, flag_gems_ms)``):

1. ``native_run`` — the vendor high-performance implementation on the target:
   the Tensor-method entry ``A.nan_to_num_()`` of torch
   2.9.0+das.opt1.dtk2604, which dispatches straight to ATen's native
   CUDA/HIP in-place kernel (the CUDA/cuDNN-class counterpart on the Hygon DCU
   backend; cuDNN itself ships no ``nan_to_num_`` / ``nan_to_num`` API).  With
   default arguments the full call is ``A.nan_to_num_()``; when an explicit
   ``nan`` / ``posinf`` / ``neginf`` is supplied it is the same Tensor method
   with those arguments (``A.nan_to_num_(nan, posinf, neginf)``).  This is the
   same entry point the delivered oracle uses
   (``A.nan_to_num_(nan, posinf, neginf)``), so it is the fair full-call
   boundary: one Python call that launches the compiled ATen kernel on the
   current stream and returns the mutated input alias, with no allocation.
   The OpOverload entry ``torch.ops.aten.nan_to_num_(A, nan, posinf, neginf)``
   is a slower wrapper on this stack and is therefore **not** part of the
   baseline pool; it is kept here as ``native_aten_run`` purely as a
   measurement control, and the evaluator reports its latency next to the pool
   but never uses it for ``baseline_ms``.

2. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.nan_to_num_.nan_to_num_(A, nan, posinf, neginf)``.  In the
   installed package ``ops/nan_to_num_.py`` resolves the dtype defaults
   (``posinf=None`` -> ``finfo(dtype).max``, ``neginf=None`` ->
   ``finfo(dtype).min``, ``nan=None`` -> ``0.0``) and dispatches to
   ``ops/nan_to_num.py: nan_to_num_func(A, nan, posinf, neginf, out0=A)``, a
   ``pointwise_dynamic``-wrapped Triton kernel
   (``x = where(isnan(x), nan, x); where(x == +inf, posinf, x);
   where(x == -inf, neginf, x)``, fp32-staged) with ``out0=A`` (in-place).
   Full call: the same Python boundary and semantics as ``native_run``.

Measured baseline behaviour (probe, 2026-12-29, device index 3):

* native and FlagGems both pass all 18 frozen official correctness cases
  bit-exactly (alias, metadata, gap guards, mutation where the reference
  changes the input) at the official tolerances;
* both also match the target oracle bit-exactly on all 18 explicit-parameter
  rows (``defaults`` / ``finite=2.5,3.,-4.`` / ``nonfinite=inf,0.,-0.``) for
  float16/bfloat16/float32, contiguous and strided, including the negative-zero
  sign of an explicit ``neginf=-0.0`` replacement; **no FlagGems deviation was
  observed for this operator** (contrast the negative_ task, where FlagGems
  5.4.0 did not flip the sign bit of ``+0.0``);
* finite inputs (including fp16 subnormals, 826 of them in a 4096x4096 randn
  tensor) are passed through bit-exactly by native, FlagGems and the oracle.

Timing boundary / oracle boundary: official, fresh-stream, nan-parameter and
contract checks call every implementation through the frozen-oracle keyword
boundary ``fn(A=..., nan=0., posinf=None, neginf=None)`` (the delivered oracle
calls ``A.nan_to_num_(nan, posinf, neginf)``).  The timed loop uses one uniform
call for candidate and all baselines; the single switch is
``eval.py:TIMING_EXPLICIT_ORACLE_BOUNDARY``: ``False`` (current default) times
the default full call ``fn(t)`` -- for this module the no-argument
``A.nan_to_num_()`` -- and ``True`` times the explicit frozen-oracle boundary
``fn(t, 0.0, None, None)`` for candidate, native, FlagGems and the control
consistently.  ``native_run`` itself uses the no-argument call when all three
parameters are ``None`` and forwards explicit parameters otherwise, so both
boundaries remain one Python full call with identical semantics.

The FlagGems package is imported only for its op function; ``flag_gems.enable``
is never called and no dispatch table is monkeypatched.  The evaluator imports
this module before any timing and times all implementations in the same
process.
"""
import torch

from flag_gems.ops.nan_to_num_ import nan_to_num_ as _fg_nan_to_num_

BASELINE_KIND = "dcu_nan_to_num__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das Tensor.nan_to_num_() ATen HIP/CUDA kernel full-call, "
    "FlagGems 5.4.0 nan_to_num_ full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_nan_to_num__pytorch_v1"
NATIVE_LABEL = (
    "native torch Tensor.nan_to_num_() full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen native CUDA/HIP kernel, "
    "CUDA/cuDNN-class vendor counterpart; cuDNN has no nan_to_num_/nan_to_num API)"
)
FLAG_GEMS_LABEL = (
    "FlagGems nan_to_num_ full-call on Hygon BW1000 "
    "(flag_gems 5.4.0 nan_to_num_ -> nan_to_num pointwise_dynamic kernel, in-place)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.nan_to_num_ OpOverload entry "
    "on Hygon BW1000, slower than Tensor.nan_to_num_() for small/medium shapes"
)


# ---------------------------------------------------------------- native (vendor)
# The timed loop calls this through ``eval.py:_timing_call``; flipping
# ``eval.py:TIMING_EXPLICIT_ORACLE_BOUNDARY`` switches candidate + all baselines
# together between ``fn(t)`` (no-arg ``A.nan_to_num_()`` here) and the explicit
# oracle call ``fn(t, 0.0, None, None)``.
def native_run(A, nan=None, posinf=None, neginf=None):
    """High-performance native ATen in-place nan_to_num_ via Tensor method (full call).

    Default arguments use the canonical no-argument full call ``A.nan_to_num_()``;
    explicit parameters are forwarded to the same Tensor method.
    """
    if nan is None and posinf is None and neginf is None:
        return A.nan_to_num_()
    return A.nan_to_num_(nan, posinf, neginf)


def native_aten_run(A, nan=None, posinf=None, neginf=None):
    """Control-only OpOverload entry ``torch.ops.aten.nan_to_num_`` (not in the pool)."""
    return torch.ops.aten.nan_to_num_(A, nan, posinf, neginf)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(A, nan=None, posinf=None, neginf=None):
    """Installed FlagGems 5.4.0 ``nan_to_num_`` full call (in-place, returns A)."""
    return _fg_nan_to_num_(A, nan, posinf, neginf)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the native_aten control.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
