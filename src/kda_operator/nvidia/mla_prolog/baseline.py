#!/usr/bin/env python3
"""Performance baseline adapter: community-best MlaProlog implementation on RTX 5090.

This is the **timed performance baseline** (the denominator of `speedup` / `score`)
for the MlaProlog task in the 2026-12-23 re-run.  The correctness oracle stays
`reference.py` (CANNBench official-tasks v2.1.1 golden, CPU fp64).  See HG-KDA
skill `references/performance-baseline.md`.

Pinned provenance
-----------------
* Name: community-best MlaProlog single-file Triton implementation for NVIDIA
  RTX 5090 (sm_120), pinned as `baseline_pinned.py`.
* Origin: the best validated candidate from the 2026-12-17 MlaProlog optimization
  campaign (`runs-mlaprolog/mla-prolog-r1`, source sha256
  `8aa762e68aac342e36ed12fe8fcb675b68a62bc550a466610c6511e4d110afa4`,
  formal point `formal-8aa762e68aac`, 3.8834x geomean vs golden, 145.0us
  geomean full-call on 20 official cases, 20/20 + 8/8 correct, frozen and
  independently reviewed).
* Why this is the community-best baseline: no published single-call community
  implementation of the exact 9-input MlaProlog operator exists for NVIDIA as of
  this run.  Checked on this host: vLLM 0.19.0 (`fused_qkv_a_proj`,
  `q_a_layernorm`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_a_layernorm`,
  `rotary_emb` are separate ops; `dsv3_fused_a_gemm` is sm90/sm100-only and
  fails on RTX 5090 with cudaErrorNoKernelImageForDevice; vLLM C extension is
  compiled for torch 2.10 and not importable in the task venv's torch 2.14),
  FlashInfer 0.6.6 (no MLA-prologue entry; its MLA APIs are decode-with-cache),
  SGLang sgl-kernel 0.3.21 wheel (no prolog op; built for a different torch ABI),
  cann-bench repo (golden + NPU `npu_mla_prolog_v3` only), CANNBench API/bundle
  (golden/cases/proto only).  The fastest available same-operator, same-backend
  full-call implementation is therefore the pinned prior optimized candidate.
* Full-call boundary: the callable timed is `mla_prolog(...)` from `baseline_pinned.py`
  with the exact task contract signature, all allocations/kernel launches and
  outputs included; same inputs, same device, same protocol as the candidate.
  No caching, no precomputed work, no hidden fast path.
* Device: NVIDIA GeForce RTX 5090 (sm_120), torch 2.14.1+cu130, triton 3.8.0.

The module is imported lazily by `eval.py` in `run_evaluate` only so that
`preflight` (correctness only) does not load the timing baseline.
"""

import hashlib
import importlib.util
from pathlib import Path

import torch

BASELINE_NAME = "community_best_mla_prolog_rtx5090"
BASELINE_LABEL = (
    "community-best MlaProlog single-file Triton candidate (prior optimized "
    "campaign best, sha 8aa762e6, 3.8834x golden, 145.0us geomean) on RTX 5090"
)
BASELINE_REFERENCE_KIND = "community_best_mla_prolog_rtx5090_r1"
BASELINE_VERSION = "mla_prolog_triton_8aa762e6"

HERE = Path(__file__).resolve().parent
PINNED = HERE / "baseline_pinned.py"
EXPECTED_SHA = "8aa762e68aac342e36ed12fe8fcb675b68a62bc550a466610c6511e4d110afa4"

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
    spec = importlib.util.spec_from_file_location("mla_prolog_baseline_pinned", str(PINNED))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import pinned baseline from {PINNED}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "mla_prolog", None)
    if not callable(fn):
        raise RuntimeError("pinned baseline does not define mla_prolog")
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
            "prior MlaProlog optimization campaign best (runs-mlaprolog/mla-prolog-r1 "
            "formal-8aa762e68aac, frozen & independently reviewed); no published "
            "single-call NVIDIA community op exists (see baseline.py docstring)"
        ),
        "entry": "baseline_pinned.mla_prolog",
        "full_call_boundary": (
            "full mla_prolog(token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr, gamma_cq, "
            "gamma_ckv, rope_sin, rope_cos, n_heads=..., eps...) call incl. all "
            "allocations/kernels; no caching or precomputed work"
        ),
        "gpu": "NVIDIA GeForce RTX 5090 (cc 12.0, sm_120)",
        "torch": torch.__version__,
    }


def mla_prolog(
    token_x,
    w_dq,
    w_uq_qr,
    w_uk,
    w_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    n_heads,
    rmsnorm_epsilon_cq=1e-5,
    rmsnorm_epsilon_ckv=1e-5,
):
    """Timed baseline: pinned community-best MlaProlog full call."""
    return _load_pinned()(
        token_x,
        w_dq,
        w_uq_qr,
        w_uk,
        w_dkv_kr,
        rmsnorm_gamma_cq,
        rmsnorm_gamma_ckv,
        rope_sin,
        rope_cos,
        n_heads=n_heads,
        rmsnorm_epsilon_cq=rmsnorm_epsilon_cq,
        rmsnorm_epsilon_ckv=rmsnorm_epsilon_ckv,
    )
