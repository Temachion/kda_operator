"""Pinned performance baselines for ``hardswish`` on RTX 5090 (CUDA).

This module is the **performance baseline** (the speedup denominator), not the
correctness oracle (``reference.py``).  The task baseline is a *pool* of pinned
full-call out-of-place implementations and the evaluator scores against the
faster entry on each timing case:

    baseline_ms = min(native_functional_ms, native_c_nn_ms, native_aten_ms,
                      flag_gems_ms)

1. Native ATen CUDA — three pinned entries from ``torch 2.14.1+cu130``
   (CUDA 13.0, RTX 5090 / sm_120).  All three dispatch to the same compiled
   ATen CUDA out-of-place elementwise kernel
   ``at::native::vectorized_elementwise_kernel<4,
   at::native::hardswish_kernel(...)::{lambda(c10::Half)#1}, ...>`` on the
   current stream, allocate a fresh output, and return it; their Python entry
   overhead differs slightly, so all three are pinned and the per-case minimum
   is used:
   * ``native_functional_run`` — ``torch.nn.functional.hardswish(x)`` (the same
     entry as the delivered oracle ``F.hardswish(kwargs['x'])``);
   * ``native_c_nn_run`` — ``torch._C._nn.hardswish(x)`` (the ATen binding
     called by the functional entry; avoids the Python wrapper);
   * ``native_aten_run`` — ``torch.ops.aten.hardswish(x)`` (ATen OpOverload
     entry; slower Python wrapper on the target).

   ``torch.nn.Hardswish()(x)`` and ``torch.ops.aten.hardswish.out(x, out=...)``
   are reported as timed **controls only** (``CONTROLS``); they never enter
   ``baseline_ms``.

   cuDNN 9.24 (``torch.backends.cudnn.version() == 92400``) is installed and
   available as a library, but it exposes **no hardswish pointwise primitive or
   PyTorch binding**: ``cudnn_graph.h`` / ``cudnn_ops.h`` define activation
   modes ``CUDNN_ACTIVATION_SIGMOID=0, RELU=1, TANH=2, CLIPPED_RELU=3, ELU=4,
   IDENTITY=5, SWISH=6`` only (no ``HARD_SWISH``) and pointwise modes
   ``ADD/MUL/MIN/MAX/DIV/MOD/POW/SUB``, unary math, and activation forwards
   ``RELU/TANH/SIGMOID/ELU/GELU/SOFTPLUS/SWISH/GELU_APPROX_TANH`` (no hardswish
   mode); there is no ``cudnnHardSwish`` API, the ``cudnn``/``cudnn_frontend``
   Python packages are not installed in the evaluation venv, and
   ``aten::hardswish`` dispatches to the ATen CUDA kernel, never to cuDNN.  A
   multi-node composition (``add -> max -> min -> mul -> mul``) is not a cuDNN
   hardswish primitive: it needs intermediate tensors, a cuDNN graph
   driver/frontend binding that is not installed, and is not a single-call
   vendor op.  ``hardswish`` is a memory-bound elementwise ATen operation, so
   the CUDA ATen kernel is the CUDA/cuDNN-class vendor counterpart.  This is
   recorded in ``CUDNN_UNAVAILABLE`` and in every evaluator result; full
   evidence is in ``provenance/cudnn-ncu-analysis.md``.

2. ``flag_gems_run`` — pinned FlagGems implementation at commit
   ``28edd388faff9e982e7fbb3a196e54a2eda30e59`` (2026-12-25):

     * ``flag_gems.ops.hardswish.hardswish(x)`` normalises
       ``x_contig = x.contiguous()`` (a no-op for the contiguous timing
       inputs), allocates ``out = torch.empty_like(x_contig)`` and launches
       ``hardswish_kernel`` (``BLOCK_SIZE = 1024``, default 4 warps);
     * the kernel is a flat masked elementwise kernel computing in fp32:
       ``xf = x.to(tl.float32); inner = tl.minimum(tl.maximum(xf + 3.0, 0.0),
       6.0); y = (xf * inner * (1.0 / 6.0)).to(x.dtype)``.

Upstream FlagGems cannot be imported standalone in the evaluation venv
(optional ``sqlalchemy`` missing), so ``flag_gems_baseline.py`` is a
self-contained transcription of the pinned FlagGems ``ops/hardswish.py``
source and kernel.  The FlagGems package is never imported and
``flag_gems.enable`` is never called, so torch dispatch is untouched.
Provenance copies live in ``provenance/``; measured behaviour is documented in
``baseline-notes.md``.  Unlike ``fix``, upstream ``hardswish`` supports
non-contiguous inputs via ``x.contiguous()``, so all official cases are
supported by the FlagGems baseline.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

BASELINE_KIND = "rtx5090_best_of_native_hardswish_entries_and_flag_gems_hardswish"
BASELINE_LABEL = (
    "min(native torch 2.14.1+cu130 F.hardswish(x), torch._C._nn.hardswish(x), "
    "torch.ops.aten.hardswish(x) ATen CUDA hardswish_kernel_cuda full-calls, "
    "FlagGems 28edd388 hardswish full-call) on RTX 5090 (cuDNN 9.24 has no "
    "hardswish primitive or PyTorch binding)"
)
ORACLE_KIND = "pytorch"
NATIVE_FUNCTIONAL_LABEL = (
    "native F.hardswish(x) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen vectorized_elementwise_kernel "
    "hardswish_kernel; CUDA/cuDNN-class vendor counterpart; same entry as the "
    "delivered oracle)"
)
NATIVE_C_NN_LABEL = (
    "native torch._C._nn.hardswish(x) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen binding entry, same "
    "hardswish_kernel_cuda kernel as F.hardswish)"
)
NATIVE_ATEN_LABEL = (
    "native torch.ops.aten.hardswish(x) full-call on RTX 5090 "
    "(torch 2.14.1+cu130, CUDA 13.0; ATen OpOverload entry, same "
    "hardswish_kernel_cuda kernel)"
)
FLAG_GEMS_LABEL = (
    "FlagGems 28edd388 hardswish full-call on RTX 5090 "
    "(ops/hardswish.py: x.contiguous() + torch.empty_like + BLOCK_SIZE=1024 "
    "4-warp flat masked kernel, fp32-staged x*min(max(x+3,0),6)*(1/6); "
    "self-contained transcription; all layouts supported via x.contiguous())"
)
NATIVE_NN_MODULE_LABEL = (
    "control only (not in the baseline pool): torch.nn.Hardswish()(x) module "
    "call on RTX 5090 (same ATen hardswish_kernel_cuda kernel)"
)
NATIVE_ATEN_OUT_LABEL = (
    "control only (not in the baseline pool): "
    "torch.ops.aten.hardswish.out(x, out=torch.empty_like(x)) full-call on "
    "RTX 5090 (explicit output buffer, same ATen kernel)"
)
CUDNN_LABEL = (
    "cuDNN 9.24: no hardswish activation/pointwise primitive or PyTorch binding "
    "(activation modes SIGMOID/RELU/TANH/CLIPPED_RELU/ELU/IDENTITY/SWISH only; "
    "pointwise mode set has no HARD_SWISH; no cudnn/cudnn_frontend Python "
    "binding; unavailable)"
)


# ---------------------------------------------------------------- native (vendor)
def native_functional_run(x):
    """High-performance native ATen out-of-place hardswish via F.hardswish(x)."""
    return F.hardswish(x)


def native_c_nn_run(x):
    """High-performance native ATen out-of-place hardswish via torch._C._nn.hardswish(x)."""
    return torch._C._nn.hardswish(x)


def native_aten_run(x):
    """High-performance native ATen out-of-place hardswish via torch.ops.aten.hardswish(x)."""
    return torch.ops.aten.hardswish(x)


_HARDSWISH_MODULE = torch.nn.Hardswish()


def native_nn_module_control(x):
    """Control-only nn.Hardswish module call (not in the pool)."""
    return _HARDSWISH_MODULE(x)


def native_aten_out_control(x):
    """Control-only ATen ``hardswish.out`` full call with a fresh output tensor."""
    out = torch.empty_like(x)
    return torch.ops.aten.hardswish.out(x, out=out)


# ---------------------------------------------------------------- FlagGems impl
def _load_flag_gems_adapter():
    path = Path(__file__).resolve().parent / "flag_gems_baseline.py"
    spec = importlib.util.spec_from_file_location(
        "hardswish_flag_gems_baseline", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load FlagGems baseline adapter from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FLAG_GEMS_ADAPTER = _load_flag_gems_adapter()
flag_gems_run = _FLAG_GEMS_ADAPTER.flag_gems_run
flag_gems_available = _FLAG_GEMS_ADAPTER.flag_gems_available


# ``run`` is the primary high-performance baseline (oracle entry); the evaluator
# times every entry in ``BASELINES`` and uses the per-case minimum.
run = native_functional_run

BASELINES = (
    ("native_functional", NATIVE_FUNCTIONAL_LABEL, native_functional_run),
    ("native_c_nn", NATIVE_C_NN_LABEL, native_c_nn_run),
    ("native_aten", NATIVE_ATEN_LABEL, native_aten_run),
    ("flag_gems", FLAG_GEMS_LABEL, flag_gems_run),
)
CONTROLS = (
    ("native_nn_module", NATIVE_NN_MODULE_LABEL, native_nn_module_control),
    ("native_aten_out", NATIVE_ATEN_OUT_LABEL, native_aten_out_control),
)
CUDNN_UNAVAILABLE = {
    "name": "cudnn",
    "available": False,
    "label": CUDNN_LABEL,
    "reason": (
        "cuDNN 9.24 (torch.backends.cudnn.version() == 92400) exposes no "
        "hardswish activation or pointwise primitive and no PyTorch binding: "
        "cudnn_graph.h defines CUDNN_ACTIVATION_SIGMOID=0, RELU=1, TANH=2, "
        "CLIPPED_RELU=3, ELU=4, IDENTITY=5, SWISH=6 only (no HARD_SWISH) and "
        "CUDNN_POINTWISE_* modes for add/mul/min/max/div/mod/pow/sub/abs/ceil/"
        "cos/exp/floor/log/neg/rsqrt/sin/sqrt/tan/erf/identity/reciprocal/"
        "atan2 plus RELU/TANH/SIGMOID/ELU/GELU/SOFTPLUS/SWISH/GELU_APPROX_TANH "
        "forwards (no hardswish mode); there is no cudnnHardSwish API, the "
        "cudnn and cudnn_frontend Python packages are not installed in the "
        "evaluation venv, and aten::hardswish dispatches to the ATen CUDA "
        "kernel at::native::vectorized_elementwise_kernel<4, "
        "hardswish_kernel(...)>, never to cuDNN.  A 5-node composition "
        "(add -> max -> min -> mul -> mul) is not a cuDNN hardswish primitive, "
        "needs intermediate tensors and an unavailable cuDNN graph binding, "
        "and is not a fair single-call vendor counterpart.  Internal engine "
        "libraries contain CUTLASS-epilogue tag strings (kHardSwish/hard_swish/"
        "ScaledHardSwish in libcudnn_engines_precompiled.so.9 and "
        "libcudnn_engines_tensor_ir.so.9), but these are internal strings only: "
        "no public cuDNN header enum/attribute, exported symbol or Python "
        "binding can request a standalone hardswish op.  hardswish is a "
        "memory-bound elementwise ATen operation, so the CUDA/cuDNN-class "
        "baseline is the native ATen CUDA hardswish_kernel_cuda."
    ),
}
