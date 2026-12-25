#!/usr/bin/env python3
"""Performance baseline adapter: community SOTA FlagGems Triton ``gcd``.

This is the **timed performance baseline** (the denominator of `speedup` /
`score`) for the Gcd task in the 2026-12-23 re-run under the updated HG-KDA
skill (`references/performance-baseline.md`).  The correctness oracle stays
`reference.py` (the frozen CANNBench v2.1.1 golden).  See `PROVENANCE.md` and
`references/performance-baseline.md`.

Pinned provenance
-----------------
* Name: FlagGems ``gcd`` Triton implementation (FlagOS / FlagGems community
  function library, Apache-2.0).
* Source on this host:
  ``/home/songpl/result/hgkda-nvidia/FlagGems/src/flag_gems/ops/gcd.py``
  (snapshot from 2026-12-21; the Ascend-Optimization vendored copy under
  ``development/dependencies/third_party/FlagGems`` is byte-identical).
* Pinned copy: ``baseline_pinned.py`` (byte-identical copy of that file),
  sha256 ``ef34191e22eb74ce70e0ae32b20c030561b4b2e7b37a2fa0b634d15455b1aa88``
  (verified on load against ``EXPECTED_SHA``).
* Entry used at timing: ``baseline_pinned.gcd(x1, x2)`` -- the module-level
  ``gcd(self, other)`` in FlagGems' ``ops/gcd.py``: broadcast-tensor
  materialisation (``torch.broadcast_tensors`` + ``.contiguous()`` on both
  operands), then the traced ``_launch_gcd`` call to
  ``gcd_kernel_i16`` / ``gcd_kernel_i32`` / ``gcd_kernel_i64`` (binary GCD,
  ``libdevice.ffs`` ctz, ``while tl.sum(active) > 0`` loop; int16 uses a
  sentinel + LUT path for ``INT16_MIN``).
* Why this is the community-best performance baseline: no NVIDIA-published
  single-call community kernel for the exact ``gcd(x1, x2)`` contract (with
  int16/int32/int64 and the INT_MIN wrap convention) exists as of this run
  (vLLM / FlashInfer / SGLang sgl-kernel have no gcd op; PyTorch's
  ``torch.gcd`` is the CANNBench golden's own compute and is the correctness
  oracle, not a community baseline).  FlagGems is the maintained community
  Triton operator library and ships a same-contract ``gcd`` for CUDA.
* Full-call boundary: the callable timed is ``baseline.gcd(x1, x2)`` -- the
  full ``flag_gems.ops.gcd.gcd`` Python call including its broadcast +
  contiguous materialisation, output allocation and kernel launch, on the
  same inputs and device as the candidate.  No caching, no precomputed work.
* Device: NVIDIA GeForce RTX 5090 (sm_120), torch 2.14.1+cu130, Triton 3.8.0.

Correctness note (not the acceptance criterion; oracle stays reference.py):
on the 20 official cases this baseline matches the CANNBench golden exactly
on 19/20; case 4 (int16 full range, 8192x8192) has ~1006/67M elements where a
negative ``INT16_MIN`` sentinel path returns a negative gcd (e.g. gcd(-32768,
-28910) -> -2 instead of 2).  That is a known gap of the pinned community
source, not of the candidate; it is documented in PROVENANCE.md.

The module is imported lazily by ``eval.py`` in ``run_evaluate`` only so that
``preflight`` (correctness only) does not load the baseline.
"""

import hashlib
import importlib.util
from pathlib import Path

import torch

BASELINE_NAME = "flag_gems_gcd"
BASELINE_LABEL = (
    "community SOTA FlagGems Triton gcd (FlagOS/FlagGems 2026-12-21 snapshot, "
    "Apache-2.0) full-call baseline on RTX 5090: broadcast_tensors + contiguous "
    "materialisation + gcd_kernel_i16/i32/i64 (binary GCD, libdevice.ffs); "
    "pinned as baseline_pinned.py"
)
BASELINE_REFERENCE_KIND = "flag_gems_gcd_r1"
BASELINE_VERSION = "flag_gems_gcd_2026-12-21"

HERE = Path(__file__).resolve().parent
PINNED = HERE / "baseline_pinned.py"
EXPECTED_SHA = "ef34191e22eb74ce70e0ae32b20c030561b4b2e7b37a2fa0b634d15455b1aa88"

_FUNC = None


def _load_pinned():
    global _FUNC
    if _FUNC is not None:
        return _FUNC
    if not PINNED.is_file():
        raise RuntimeError(f"pinned baseline missing at {PINNED}")
    digest = hashlib.sha256(PINNED.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA:
        raise RuntimeError(
            f"pinned baseline sha mismatch: {digest} != {EXPECTED_SHA}"
        )
    spec = importlib.util.spec_from_file_location("gcd_baseline_pinned", str(PINNED))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import pinned baseline from {PINNED}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "gcd", None)
    if not callable(fn):
        raise RuntimeError("pinned baseline does not define gcd")
    _FUNC = fn
    return _FUNC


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
            "FlagOS/FlagGems src/flag_gems/ops/gcd.py (Apache-2.0), host snapshot "
            "/home/songpl/result/hgkda-nvidia/FlagGems/src/flag_gems/ops/gcd.py "
            "(2026-12-21); byte-identical vendored copy in "
            "Ascend-Optimization/development/dependencies/third_party/FlagGems"
        ),
        "entry": "baseline_pinned.gcd (flag_gems.ops.gcd.gcd)",
        "full_call_boundary": (
            "full gcd(x1, x2) call incl. torch.broadcast_tensors + .contiguous() "
            "materialisation, output allocation and gcd_kernel_i16/i32/i64 launch; "
            "no caching or precomputed work"
        ),
        "gpu": "NVIDIA GeForce RTX 5090 (cc 12.0, sm_120)",
        "torch": torch.__version__,
    }


def gcd(x1, x2):
    """Timed baseline: FlagGems Triton gcd full call."""
    return _load_pinned()(x1, x2)
