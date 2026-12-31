"""Pinned performance baselines for the ``hardswish`` task on Hygon BW1000.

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
   the target.  On this stack every native callable hardswish entry dispatches
   to the same native ATen CUDA/HIP kernel registered for ``aten::hardswish``
   (``at::native::vectorized_elementwise_kernel<8, hardswish_kernel...>``;
   ``aten::hardswish`` is a native CUDA op, not a composite decomposition).
   The callable bindings differ only in Python/dispatcher overhead:

   * ``native_f_run`` — ``torch.nn.functional.hardswish(x)``: the delivered
     oracle entry.  It is a **Python wrapper** (module
     ``torch.nn.functional``) that checks ``has_torch_function_unary`` and then
     calls ``torch._C._nn.hardswish(x)``.
   * ``native_c_nn_run`` — ``torch._C._nn.hardswish(x)``: the builtin C binding
     that ``F.hardswish`` wraps (one Python wrapper less).
   * ``native_aten_run`` — ``torch.ops.aten.hardswish(x)``: OpOverloadPacket.
   * ``native_aten_default_run`` — ``torch.ops.aten.hardswish.default(x)``:
     OpOverload entry.
   * ``native_out_run`` — ``torch.ops.aten.hardswish.out(x, out=torch.empty_like(x))``:
     out-variant full call (output allocation included in the wrapper).

   ``NATIVE_POOL_KEY`` selects the pinned pool member from the probe's
   interleaved entry-timing table (see ``baseline-notes.md``): the fastest fair
   full-call native binding (the builtin ``torch._C._nn.hardswish``).  The
   remaining native bindings are timed as **controls only** and never enter
   ``baseline_ms``.  The cuDNN API version reported by this DTK stack is
   ``2018000`` (a MIOpen/hipDNN shim, not a real cuDNN 9.24) and exposes no
   ``hardswish`` pointwise primitive or PyTorch binding (no hardswish
   attribute/symbol, no CUDNN dispatch key, no CUDNN_ACTIVATION_HARDSWISH enum,
   no MIOpen/hipDNN hardswish symbol), so the CUDA/cuDNN-class vendor
   counterpart for this memory-bound elementwise operator is the native ATen
   kernel (recorded in ``CUDNN_UNAVAILABLE``).

2. ``flag_gems_run`` — the installed FlagGems 5.4.0 implementation:
   ``flag_gems.ops.hardswish.hardswish(x)``.  In the installed package
   ``ops/hardswish.py`` materialises ``x_contig = x.contiguous()``, allocates
   ``torch.empty_like(x_contig)`` and launches ``hardswish_kernel``
   (BLOCK_SIZE=1024, fp32-staged ``xf * min(max(xf + 3, 0), 6) * (1/6)``).
   Full call: the same Python boundary and semantics as ``native_run``.  Unlike
   FlagGems 5.4.0 ``fix``, this implementation does **not** assert contiguous
   input: non-contiguous inputs are copied through ``x.contiguous()`` and the
   returned tensor is dense contiguous, so all 18 frozen official cases are
   supported and timed faithfully (all 12 timing cases are contiguous, where
   ``x.contiguous()`` is a no-op).

Controls timed by the evaluator (never pooled): ``torch.nn.functional.hardswish``
(oracle entry), ``torch.ops.aten.hardswish``, ``torch.ops.aten.hardswish.default``
and ``torch.ops.aten.hardswish.out`` with a fresh output.  ``torch.compile``
(Inductor) was measured by the probe as a **probe-only** control: a lazy
``torch_compile_run`` helper is kept here for reproducibility, but it is
deliberately **not** in ``CONTROLS`` because per-dtype/shape Inductor compile is
slow and fragile on this DCU stack; the evaluator never invokes it.

The FlagGems package is imported only for its op function;
``flag_gems.enable`` is never called and no dispatch table is monkeypatched
(probe verified the ``aten::hardswish`` / ``aten::hardswish_`` dispatch dumps
are byte-identical before/after the import; importing FlagGems only overrides
the unrelated ``aten::cudnn_convolution`` registration).
"""
import torch
import torch.nn.functional as F

from flag_gems.ops.hardswish import hardswish as _fg_hardswish

BASELINE_KIND = "dcu_hardswish__best_of_native_torch_flag_gems_5.4.0"
BASELINE_LABEL = (
    "min(native torch 2.9.0 torch._C._nn.hardswish ATen HIP/CUDA hardswish kernel full-call, "
    "FlagGems 5.4.0 hardswish full-call) on Hygon BW1000"
)
ORACLE_KIND = "dcu_hardswish__pytorch_v1"
NATIVE_F_LABEL = (
    "control only (not in the baseline pool): native torch.nn.functional.hardswish(x) "
    "full-call on Hygon BW1000 (the delivered oracle entry; Python wrapper around "
    "torch._C._nn.hardswish; same ATen CUDA/HIP hardswish kernel)"
)
NATIVE_C_NN_LABEL = (
    "native torch._C._nn.hardswish(x) full-call on Hygon BW1000 "
    "(torch 2.9.0, HIP 6.3.26045; builtin C binding; ATen CUDA/HIP "
    "vectorized_elementwise_kernel<8, hardswish_kernel...>; CUDA/cuDNN-class "
    "vendor counterpart; cuDNN API version reported 2018000 (MIOpen shim on DTK) / "
    "hipDNN has no hardswish API)"
)
NATIVE_ATEN_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.hardswish OpOverloadPacket "
    "entry on Hygon BW1000 (same ATen CUDA kernel, extra dispatcher layer)"
)
NATIVE_ATEN_DEFAULT_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.hardswish.default OpOverload "
    "entry on Hygon BW1000 (same ATen CUDA kernel, extra dispatcher layer)"
)
NATIVE_OUT_LABEL = (
    "control only (not in the baseline pool): torch.ops.aten.hardswish.out with a fresh "
    "torch.empty_like(x) output per call on Hygon BW1000 (out-variant full call; same ATen kernel)"
)
TORCH_COMPILE_LABEL = (
    "probe-only control (never pooled, NOT in evaluator CONTROLS): "
    "torch.compile(F.hardswish) Inductor-compiled full call on Hygon BW1000 "
    "(lazy compile; compile time outside the timed window)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 5.4.0 hardswish full-call on Hygon BW1000 "
    "(ops/hardswish.py: x.contiguous() + torch.empty_like + hardswish_kernel, "
    "fp32-staged x*min(max(x+3,0),6)*(1/6), BLOCK_SIZE=1024; supports strided input)"
)
CUDNN_LABEL = (
    "cuDNN API version reported 2018000 (MIOpen/hipDNN shim on DTK): no hardswish pointwise primitive or PyTorch binding "
    "(no hardswish attribute/symbol/CUDNN dispatch key/activation enum; unavailable)"
)
CUDNN_UNAVAILABLE = {
    "name": "cudnn",
    "available": False,
    "label": CUDNN_LABEL,
    "reason": (
        "The DTK stack reports torch.backends.cudnn.version() == 2018000 "
        "(enabled/available), but this is a MIOpen/hipDNN shim, not a real "
        "cuDNN 9.24, and it exposes no hardswish pointwise primitive or "
        "PyTorch binding: torch.backends.cudnn has no hardswish/swish attribute "
        "(only internal 'm'); torch._C has no hardswish symbol and no cuDNN "
        "graph API binding; the dispatch table for aten::hardswish has no CUDNN "
        "key (CPU/CUDA/Autograd/Meta/Tracer/FuncTorchBatched only); "
        "/opt/dtk/include/miopen/cudnn_mocker.hpp activation modes are "
        "SIGMOID/RELU/TANH/CLIPPED_RELU/ELU/IDENTITY/SWISH with no HARDSWISH; "
        "MIOpen activation enums and the hipDNN headers/libs (libMIOpen.so, "
        "libhipdnn.so) contain no hardswish symbol.  hardswish is a memory-bound "
        "elementwise ATen operation, so the CUDA/cuDNN-class vendor baseline is "
        "the native ATen HIP kernel."
    ),
}
FLAG_GEMS_UNSUPPORTED_CASES = ()
FLAG_GEMS_UNSUPPORTED_REASON = (
    "FlagGems 5.4.0 ops.hardswish.hardswish supports all 18 official cases: it "
    "materialises non-contiguous inputs through x.contiguous() before launching "
    "the flat hardswish_kernel and returns a dense contiguous output.  All 12 "
    "timing cases are contiguous, where x.contiguous() is a no-op."
)


# ---------------------------------------------------------------- native (vendor)
def native_f_run(x):
    """Oracle entry ``torch.nn.functional.hardswish(x)`` (Python wrapper)."""
    return F.hardswish(x)


def native_c_nn_run(x):
    """Direct builtin binding ``torch._C._nn.hardswish(x)`` (what F.hardswish wraps)."""
    return torch._C._nn.hardswish(x)


def native_aten_run(x):
    """OpOverloadPacket entry ``torch.ops.aten.hardswish(x)``."""
    return torch.ops.aten.hardswish(x)


def native_aten_default_run(x):
    """OpOverload entry ``torch.ops.aten.hardswish.default(x)``."""
    return torch.ops.aten.hardswish.default(x)


def native_out_run(x):
    """Out-variant full call with a fresh ``torch.empty_like(x)`` output."""
    return torch.ops.aten.hardswish.out(x, out=torch.empty_like(x))


# Probe-only torch.compile helper (kept for reproducibility of probe evidence; it
# is intentionally NOT listed in CONTROLS and never invoked by the evaluator).
_COMPILED = None
_COMPILE_ERROR = None


def _get_compiled():
    global _COMPILED, _COMPILE_ERROR
    if _COMPILED is None and _COMPILE_ERROR is None:
        try:
            _COMPILED = torch.compile(F.hardswish)
        except Exception as exc:  # noqa: BLE001
            _COMPILE_ERROR = f"{type(exc).__name__}: {exc}"
    return _COMPILED


def torch_compile_run(x):
    """Probe-only Inductor-compiled ``F.hardswish`` full call (lazy compile)."""
    compiled = _get_compiled()
    if compiled is None:
        raise RuntimeError(f"torch.compile(F.hardswish) unavailable: {_COMPILE_ERROR}")
    return compiled(x)


NATIVE_ENTRY_FUNCS = {
    "native_f": (NATIVE_F_LABEL, native_f_run),
    "native_c_nn": (NATIVE_C_NN_LABEL, native_c_nn_run),
    "native_aten": (NATIVE_ATEN_LABEL, native_aten_run),
    "native_aten_default": (NATIVE_ATEN_DEFAULT_LABEL, native_aten_default_run),
    "native_out": (NATIVE_OUT_LABEL, native_out_run),
}
# Probe-selected pool member (see baseline-notes.md): the fastest fair full-call
# native binding.  The probe's interleaved entry timing identifies
# torch._C._nn.hardswish (builtin C binding, one Python wrapper less than
# F.hardswish) as the fastest callable ATen hardswish entry; F.hardswish remains
# the correctness-oracle entry and is timed as a control.  Change this one key
# if a re-probe selects a different fair native binding.
NATIVE_POOL_KEY = "native_c_nn"
NATIVE_LABEL = NATIVE_ENTRY_FUNCS[NATIVE_POOL_KEY][0]
native_run = NATIVE_ENTRY_FUNCS[NATIVE_POOL_KEY][1]


# ---------------------------------------------------------------- FlagGems impl
def flag_gems_run(x):
    """Installed FlagGems 5.4.0 ``hardswish`` full call (out-of-place, new tensor)."""
    return _fg_hardswish(x)


# ``run`` is the primary high-performance baseline; the evaluator times both pool
# entries and the controls.
run = native_run

BASELINES = (
    ("native", NATIVE_LABEL, native_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
# Other native bindings are reported controls only and never enter baseline_ms.
# torch.compile is intentionally absent: it is probe-only evidence (see above).
CONTROLS = tuple(
    (key, label, fn)
    for key, (label, fn) in NATIVE_ENTRY_FUNCS.items()
    if key != NATIVE_POOL_KEY
)
