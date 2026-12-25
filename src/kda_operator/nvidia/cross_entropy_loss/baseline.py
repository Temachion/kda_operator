#!/usr/bin/env python3
"""Performance baseline adapter: community SOTA quack-kernels CrossEntropy.

This is the **timed performance baseline** (denominator of speedup / score) for
the CrossEntropyLoss task under the updated HG-KDA skill
(`references/performance-baseline.md`, 2026-12-23).  Correctness oracle remains
``reference.py`` (CANNBench v2.1.1 golden).

Pinned provenance
-----------------
* Package: quack-kernels 0.6.5 (PyPI), CrossEntropy forward
  ``quack.cross_entropy.cross_entropy`` (CUTE DSL / CuTe kernel; online softmax
  reduction over classes with CTA-cluster reductions on sm_120).
* Host copy: ``/home/songpl/.local/share/Trash/files/vllm-decode-pilot/.venv/
  lib/python3.10/site-packages/quack/cross_entropy.py`` (sha256
  ``e69483657c1272bb3b2ef7ea5839f9e81f64ebd1b1a03966158b46d3ace12fe0``), also
  pinned as ``baseline_quack_cross_entropy.py``.
* Why community SOTA: quack-kernels is the maintained CUDA-kernel library
  (Dao-AILab / Wentao Guo & Ted Zadouri) shipping an exact same-contract
  CrossEntropy forward with hard-label support, ignore_index, none/sum/mean
  reductions, f16/bf16/f32; on RTX 5090 it is the fastest available full-call
  community implementation checked in this campaign (CANNBench golden PyTorch
  is the oracle, not a performance baseline; FlagGems 2026-11-20 snapshot was
  also measured and is slower on RTX 5090 for most cases).
* Full-call boundary: ``baseline.cross_entropy_loss(input, target, reduction,
  ignore_index)`` includes all host layout adaptation (class-last flatten for
  rank>2, C-pow2 padding when quack requires it), output allocation, kernel
  compilation cache lookup and the reduction (`none` returns per-row losses;
  ``sum``/``mean`` perform quack's own full-call reduction).  No caching or
  precomputed work.
* Device: NVIDIA GeForce RTX 5090 (sm_120), task venv torch 2.14.1+cu130; the
  pinned quack package and its cutlass/tvm/cuda dependencies are bundled under
  ``baseline_deps/`` (extracted from the host vLLM 0.19.0 / torch 2.10 pilot
  environment; quack 0.6.5 source is unchanged).

Correctness note (oracle remains reference.py): quack's forward is numerically
correct for all shapes (M, C) with power-of-2 C and returns values matching
fp64 golden for 19/20 official cases; case 17 (`reduction="none"`, C=511)
passes CANNBench's small/cancel/normal fallback but has raw MARE 0.70 from
exact cancellation rows, and non-power-of-two C needs an internal -inf padding
adapter.  These are known gaps of the community source, documented in
PROVENANCE.md §5b; the candidate acceptance criterion is unchanged.
"""

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import torch

BASELINE_NAME = "quack_kernels_cross_entropy"
BASELINE_LABEL = (
    "community SOTA quack-kernels 0.6.5 CrossEntropy forward (CUTE DSL, online "
    "softmax, sm_120 cluster reduction) full-call baseline on RTX 5090; "
    "pinned as baseline_quack_cross_entropy.py"
)
BASELINE_REFERENCE_KIND = "quack_kernels_cross_entropy_0_6_5"
BASELINE_VERSION = "quack-kernels==0.6.5"

HERE = Path(__file__).resolve().parent
PINNED = HERE / "baseline_quack_cross_entropy.py"
DEPS = HERE / "baseline_deps"
EXPECTED_SHA = "e69483657c1272bb3b2ef7ea5839f9e81f64ebd1b1a03966158b46d3ace12fe0"

_CROSS_ENTROPY = None


def _install_baseline_deps():
    """Put pinned quack/cutlass deps on sys.path and set CUTE_DSL_LIBS."""
    paths = [
        str(DEPS / "quack_pkg"),
        str(DEPS / "nvidia_cutlass_dsl" / "dsl_packages"),
        str(DEPS / "torch_c_dlpack_ext"),
        str(DEPS / "tvm_ffi_pkg"),
    ]
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    lib = DEPS / "nvidia_cutlass_dsl" / "cu12" / "lib" / "libcute_dsl_runtime.so"
    if "CUTE_DSL_LIBS" not in os.environ and lib.is_file():
        os.environ["CUTE_DSL_LIBS"] = str(lib)


def _load_impl():
    global _CROSS_ENTROPY
    if _CROSS_ENTROPY is not None:
        return _CROSS_ENTROPY
    if not PINNED.is_file():
        raise RuntimeError(f"pinned baseline missing at {PINNED}")
    digest = hashlib.sha256(PINNED.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise RuntimeError(
            f"pinned baseline sha mismatch: {digest} != {EXPECTED_SHA}"
        )
    _install_baseline_deps()
    from quack.cross_entropy import cross_entropy as _qce  # noqa: WPS433

    _CROSS_ENTROPY = _qce
    return _CROSS_ENTROPY


def provenance():
    """Return a JSON-serializable provenance record for the baseline."""
    return {
        "name": BASELINE_NAME,
        "label": BASELINE_LABEL,
        "reference_kind": BASELINE_REFERENCE_KIND,
        "version": BASELINE_VERSION,
        "pinned_path": str(PINNED),
        "pinned_sha256": EXPECTED_SHA,
        "source": (
            "quack-kernels 0.6.5 PyPI (quack.cross_entropy.cross_entropy); "
            "host copy in vllm-decode-pilot venv; deps bundled in baseline_deps/"
        ),
        "entry": "baseline_pinned quack.cross_entropy.cross_entropy",
        "full_call_boundary": (
            "full cross_entropy_loss(input, target, reduction, ignore_index) call: "
            "layout flatten/padding adapter, output allocation, quack CUTE forward "
            "and quack reduction; no caching or precomputed work"
        ),
        "gpu": "NVIDIA GeForce RTX 5090 (cc 12.0, sm_120)",
        "torch": torch.__version__,
    }


def _call_quack(x, t, reduction, ignore_index):
    qce = _load_impl()
    if x.dim() == 2:
        xf = x
        tf = t
    else:
        C = x.shape[1]
        M = x.numel() // C
        perm = [0] + list(range(2, x.dim())) + [1]
        xf = x.permute(*perm).reshape(M, C).contiguous()
        tf = t.reshape(M).contiguous()
    C = xf.shape[1]
    if C & (C - 1):
        Cpad = 1 << (C - 1).bit_length()
        xp = torch.full((xf.shape[0], Cpad), float("-inf"), dtype=xf.dtype, device=xf.device)
        xp[:, :C] = xf
        xf = xp
    out = qce(xf, tf, ignore_index=int(ignore_index), reduction=reduction)
    return out


def cross_entropy_loss(input, target, reduction="mean", ignore_index=-100):
    """Timed baseline: quack-kernels 0.6.5 CrossEntropy full call."""
    return _call_quack(input, target, reduction, ignore_index)
