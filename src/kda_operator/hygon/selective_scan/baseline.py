#!/usr/bin/env python3
"""Performance baseline adapter: community upstream `mamba-ssm` selective scan on Hygon BW1000.

This is the **timed performance baseline** (the denominator of `speedup` /
`score`) for the SelectiveScan task on Hygon BW1000 (DCU), per HG-KDA skill
`references/performance-baseline.md`.  It is *not* the correctness oracle: the
correctness oracle stays `reference.py` (the CANNBench v2.1.1 golden, see
`eval.py`).

Pinned provenance (also reported by :func:`provenance` in every result JSON)
--------------------------------------------------------------------------
* Package: `mamba-ssm==2.3.2.post1` (PyPI sdist, upstream
  state-spaces/mamba, Tri Dao / Albert Gu:
  https://github.com/state-spaces/mamba), sha256 of sdist recorded below.
* Entry used at timing:
  `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`
  -> `SelectiveScanFn.apply` -> compiled `selective_scan_cuda.fwd`
  (`csrc/selective_scan/selective_scan_fwd_kernel.cuh`).
* Locally built for the target device (gfx936 / Hygon BW) inside container
  `kda-torchprof-bw1000` on `baai-bw1000` with DTK 26.04 hipcc (dcc 25.10),
  torch 2.9.0 / HIP 6.3.26045:
      MAMBA_FORCE_BUILD=TRUE HIP_ARCHITECTURES=gfx936 python3 setup.py build_ext --inplace
  Build of the extension is done once; the importable package layout lives at
  the pinned site dir (`/work/kda-ss/mamba-build/site-packages`), and the
  compiled extension `.so` is pinned by SHA-256 below (verified at load).
* Local build adaptations (documented in `PROVENANCE.md` §5 and
  `baseline-notes.md`):
  1. `setup.py`: Hygon DTK `hipcc --version` prints `dcc version ...`, so the
     upstream `get_hip_version()` returns None; fall back to `torch.version.hip`
     for the ROCm-version check.
  2. Missing `gflags`/`glog` headers in the container (torch wheel references
     `C10_USE_GFLAGS`) were provided from the host overlay into `/usr/local`.
  3. The forward kernel is built with `kIsEvenLen=false` (guarded load/store) —
     the upstream vectorized even-length path was found to produce
     non-deterministic wrong outputs on this stack for L multiple of 2048
     (see baseline-notes.md); the guarded path is numerically verified against
     the CPU fp64 oracle for all 20 official cases and is used for timing.
* Case mapping (the task contract is `[B, L, D]`; mamba-ssm expects
  `[B, D, L]` inside kernels and 4D `[B, G, N, L]` for variable B/C):
    - `u`, `delta`, `z`: `.transpose(1,2).contiguous()` -> `[B, D, L]`
    - `B_mat`, `C_mat`: `.transpose(1,2).contiguous()` -> `[B, N, L]` (3D,
      kernel expands to `[B, 1, N, L]`, n_groups=1)
    - `A`, `D_skip`: `.float()` (the upstream kernel requires fp32 weights)
    - `delta_bias=None`, `delta_softplus=False` (the contract inputs already
      provide strictly positive delta; no bias term exists in the contract)
    - output: `.transpose(1,2).contiguous()` -> `[B, L, D]` in `u.dtype`
* Full-call boundary: all layout transposes/casts + selective_scan_fn forward
  (+ its SiLU z gate) + contiguous `[B, L, D]` output; no caching or
  precomputed work.  Same contract inputs/dtype/device as the candidate.
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path

import torch

# Pinned importable layout of the locally built mamba-ssm 2.3.2.post1 package.
DEFAULT_SITE = "/work/kda-ss/mamba-build/site-packages"
BASELINE_SITE_ENV = "KDA_MAMBA_BASELINE_SITE"

PACKAGE = "mamba-ssm"
VERSION = "2.3.2.post1"
SDIST_URL = (
    "https://files.pythonhosted.org/packages/af/48/"
    "aa7bec0efc7453fa0512276c0069c854bf684219050294266534bfef34bb/"
    "mamba_ssm-2.3.2.post1.tar.gz"
)
SDIST_SHA256 = "104cc47e9101e5401a675fa2b784f2952b9b037f3b1dd83b5ac544394e95d028"
ENTRY = "mamba_ssm.ops.selective_scan_interface.selective_scan_fn"
KERNEL_SOURCE = "csrc/selective_scan/selective_scan_fwd_kernel.cuh"
EXPECTED_EXTENSION_SHA256 = "52aeb09fb47f25c4963b697142ffdf16965f4fa1336795ef09567cf5f795f312"
EXPECTED_EXTENSION_NAME = "selective_scan_cuda.cpython-310-x86_64-linux-gnu.so"
BUILD_NOTES = (
    "mamba-ssm 2.3.2.post1 built locally on Hygon BW1000 (gfx936) with DTK 26.04 "
    "hipcc, torch 2.9.0/HIP 6.3.26045; setup.py ROCm-version fallback for DTK "
    "hipcc output; gflags/glog headers supplied for C10_USE_GFLAGS; forward "
    "kernel built with guarded load/store (kIsEvenLen=false) because the "
    "vectorized even-length path was non-deterministically wrong for L%2048==0 "
    "on this stack (see baseline-notes.md)."
)


def _site_dir() -> Path:
    return Path(os.environ.get(BASELINE_SITE_ENV, DEFAULT_SITE)).resolve()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@functools.lru_cache(maxsize=1)
def _load_entry():
    site = _site_dir()
    if not (site / "mamba_ssm").is_dir():
        raise RuntimeError(
            f"pinned mamba-ssm baseline package not found at {site}; "
            f"set {BASELINE_SITE_ENV} or rebuild (see baseline-notes.md)"
        )
    if str(site) not in os.sys.path:
        os.sys.path.insert(0, str(site))
    import selective_scan_cuda  # noqa: F401  (pinned extension import check)
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    ext = Path(selective_scan_cuda.__file__).resolve()
    actual = _sha256_file(ext)
    if EXPECTED_EXTENSION_SHA256 != "PLACEHOLDER_EXT_SHA256" and actual != EXPECTED_EXTENSION_SHA256:
        raise RuntimeError(
            "mamba-ssm baseline extension SHA mismatch: "
            f"{actual} != pinned {EXPECTED_EXTENSION_SHA256} ({ext})"
        )
    return selective_scan_fn


def selective_scan(u, delta, A, B_mat, C_mat, D_skip, z):
    """Timed baseline: mamba-ssm selective_scan_fn with the full-call adapter.

    Positional signature matches the task/candidate contract:
        selective_scan(u, delta, A, B_mat, C_mat, D_skip, z) -> y [B, L, D]
    """
    fn = _load_entry()
    u_t = u.transpose(1, 2).contiguous()
    delta_t = delta.transpose(1, 2).contiguous()
    z_t = z.transpose(1, 2).contiguous()
    B_t = B_mat.transpose(1, 2).contiguous()
    C_t = C_mat.transpose(1, 2).contiguous()
    A_f = A.float()
    D_f = D_skip.float()
    out = fn(
        u_t,
        delta_t,
        A_f,
        B_t,
        C_t,
        D_f,
        z_t,
        delta_bias=None,
        delta_softplus=False,
    )
    return out.transpose(1, 2).contiguous()


@functools.lru_cache(maxsize=1)
def provenance() -> dict:
    """Pinned provenance of the timed performance baseline."""
    site = _site_dir()
    ext = site / EXPECTED_EXTENSION_NAME
    ext_sha = _sha256_file(ext) if ext.is_file() else None
    return {
        "kind": "community_sota_mamba_ssm",
        "package": PACKAGE,
        "version": VERSION,
        "sdist_url": SDIST_URL,
        "sdist_sha256": SDIST_SHA256,
        "entry": ENTRY,
        "kernel_source": KERNEL_SOURCE,
        "upstream": "https://github.com/state-spaces/mamba (Tri Dao / Albert Gu)",
        "site_dir": str(site),
        "extension": {
            "path": str(ext),
            "sha256": ext_sha,
            "pinned_sha256": EXPECTED_EXTENSION_SHA256,
        },
        "build": BUILD_NOTES,
        "device": "Hygon BW1000 (gfx936, 80 CUs, 68.7 GB)",
        "toolchain": {
            "torch": "2.9.0",
            "hip": "6.3.26045",
            "dtk_hipcc": "dcc 25.10.0 (DTK 26.04)",
            "triton": "3.6.0",
        },
        "adapter": (
            "full-call [B,L,D] adapter: u/delta/z transpose(1,2).contiguous(); "
            "B/C transpose(1,2).contiguous() (3D [B,N,L], n_groups=1); A and "
            "D_skip float32 casts; delta_bias=None, delta_softplus=False; output "
            "transpose(1,2).contiguous() to [B,L,D] in u.dtype"
        ),
        "full_call_boundary": (
            "includes all layout transposes/casts + selective_scan_fn forward "
            "(+ SiLU z gate) + contiguous [B,L,D] output; no caching or "
            "precomputed work"
        ),
        "torch_version_runtime": torch.__version__,
        "hip_version_runtime": torch.version.hip,
    }
