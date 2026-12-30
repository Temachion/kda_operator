"""Pinned performance baselines for the ``fix`` task on Hygon BW1000.

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of two
pinned full-call out-of-place implementations and the evaluator scores against
the faster of the two on each timing case:

    baseline_ms = min(native_ms, flag_gems_ms)

Every pooled member is one Python full call with the same boundary as the
candidate: allocate a fresh output, launch the device kernel on the current
stream and return the new tensor.  No member pre-allocates outputs or wraps a
partial sub-graph.

1. ``native_run`` — the vendor high-performance ATen HIP/CUDA-class entry on
   the target: ``torch.fix(self)`` of torch 2.9.0+das.opt1.dtk2604
   (HIP 6.3.26045), exactly the entry the delivered oracle calls
   (``return torch.fix(kwargs['self'])``).  On this stack ``aten::fix`` is a
   CompositeImplicitAutograd math kernel that decomposes to ``aten::trunc``;
   the traced device kernel is the compiled ATen
   ``vectorized_elementwise_kernel<4, trunc_kernel_cuda>`` on the current
   stream.  cuDNN 9.24 / hipDNN exposes no ``fix`` / ``trunc`` pointwise
   primitive or PyTorch binding (only floor/ceil mode enums), so the
   CUDA/cuDNN-class vendor counterpart for this memory-bound elementwise
   operator is the native ATen kernel (recorded in ``CUDNN_UNAVAILABLE``).
   The slower OpOverload entry ``torch.ops.aten.fix`` and the direct
   ``torch.trunc`` entry (same ATen kernel, one less composite dispatch layer)
   are kept as reported **controls only**; they never enter ``baseline_ms``.

2. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.fix.fix(self)``.  In the installed package ``ops/fix.py``
   allocates ``torch.empty_like(self)`` and launches ``_fix_trunc_kernel``
   (BLOCK_SIZE=1024, 4 warps, fp32-staged
   ``tl.where(x_fp32 >= 0, tl.floor(x_fp32), tl.ceil(x_fp32))``).  Full call:
   the same Python boundary and semantics as ``native_run``.  The pinned
   upstream implementation **asserts that input and output are contiguous**
   (``assert x.is_contiguous() and out.is_contiguous(), "Only contiguous
   tensors are supported"``).  All 12 frozen timing cases are contiguous, so
   the pinned FlagGems entry is timed faithfully on every timing case; the
   official correctness ledger also contains 9 strided cases: the 3
   ``shape=[1]`` ones pass because PyTorch treats size-1 tensors as contiguous,
   while the 6 multi-element strided cases are not supported by upstream
   FlagGems (recorded as unsupported in ``baseline-notes.md`` and in the
   evaluator baseline sanity, not silently replaced).

The FlagGems package is imported only for its op function;
``flag_gems.enable`` is never called and no dispatch table is monkeypatched
(probe verified ``aten::fix`` / ``aten::trunc`` dispatch and kernels are
identical before/after the import).  ``baseline.py`` is imported before any
timing so both implementations run in the same process.

Known deviation: FlagGems 5.4.0 ``fix`` is a Triton transcription of the same
floor/ceil truncation, so it agrees with native on all non-NaN values (signed
zeros and infinities included); NaN payload/sign bits are not part of the
frozen contract and are not compared bitwise against native (NaN positions are
compared).
"""
import torch

from flag_gems.ops.fix import fix as _fg_fix

BASELINE_KIND = "dcu_fix__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0+das torch.fix ATen HIP/CUDA trunc_kernel_cuda full-call, "
    "FlagGems 5.4.0 fix full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_fix__pytorch_v1"
NATIVE_LABEL = (
    "native torch.fix(self) full-call on Hygon BW1000 "
    "(torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045; ATen "
    "vectorized_elementwise_kernel trunc_kernel_cuda; CUDA/cuDNN-class vendor "
    "counterpart; cuDNN 9.24/hipDNN has no fix/trunc API)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 5.4.0 fix full-call on Hygon BW1000 "
    "(ops/fix.py: torch.empty_like(self) + _fix_trunc_kernel, fp32-staged "
    "tl.where(x >= 0, tl.floor(x), tl.ceil(x)), BLOCK_SIZE=1024, 4 warps; "
    "upstream asserts contiguous input)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.fix OpOverload entry "
    "on Hygon BW1000 (composite wrapper, slower than torch.fix)"
)
NATIVE_TRUNC_LABEL = (
    "control only (not in the baseline pool): torch.trunc(self) direct ATen HIP "
    "entry on Hygon BW1000 (same trunc_kernel_cuda as torch.fix)"
)
CUDNN_LABEL = (
    "cuDNN 9.24/hipDNN: no fix/trunc pointwise primitive or PyTorch binding "
    "(only floor/ceil mode enums; unavailable)"
)
CUDNN_UNAVAILABLE = {
    "name": "cudnn",
    "available": False,
    "label": CUDNN_LABEL,
    "reason": (
        "cuDNN 9.24 (torch.backends.cudnn.version() == 2018000) exposes no "
        "fix/trunc pointwise primitive or PyTorch binding: the graph backend "
        "only defines pointwise mode enums for add/mul/min/max/div/mod/pow/sub/"
        "abs/ceil/cos/exp/floor/log/neg/rsqrt/sin/sqrt/tan/erf/identity/"
        "reciprocal/atan2 and fused activations; there is no "
        "CUDNN_POINTWISE_TRUNC/FIX entry, no cudnnFix/cudnnTrunc API, and "
        "aten::fix/aten::trunc never dispatch to cuDNN.  fix is a memory-bound "
        "elementwise ATen operation, so the CUDA/cuDNN-class vendor baseline is "
        "the native ATen HIP kernel."
    ),
}


# ---------------------------------------------------------------- native (vendor)
def native_run(self):
    """High-performance native ATen out-of-place fix via torch.fix(self)."""
    return torch.fix(self)


def native_aten_run(self):
    """Control-only OpOverload entry ``torch.ops.aten.fix`` (not in the pool)."""
    return torch.ops.aten.fix(self)


def native_trunc_run(self):
    """Control-only direct entry ``torch.trunc`` (same ATen kernel, not pooled)."""
    return torch.trunc(self)


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(self):
    """Installed FlagGems 5.4.0 ``fix`` full call (out-of-place, returns new tensor)."""
    return _fg_fix(self)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the controls.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
CONTROLS = (
    ("native_aten", NATIVE_ATEN_LABEL, native_aten_run),
    ("native_trunc", NATIVE_TRUNC_LABEL, native_trunc_run),
)
