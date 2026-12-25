#!/usr/bin/env python3
"""Performance baseline adapter: community-selected `mamba-ssm` selective scan.

This is the **timed performance baseline** for the SelectiveScan task (the
denominator of `speedup` / `score`).  It is *not* the correctness oracle: the
correctness oracle stays `reference.py` (the CANNBench v2.1.1 golden; see
`eval.py`).  See HG-KDA skill `references/performance-baseline.md` and
`PROVENANCE.md` §5 (community baseline).

Pinned provenance
-----------------
* Package: `mamba-ssm==2.3.2.post1` (PyPI sdist, the Tri Dao / Albert Gu
  upstream Mamba implementation: <https://github.com/state-spaces/mamba>).
* Entry used at timing: `mamba_ssm.ops.selective_scan_interface.selective_scan_fn`
  -> `SelectiveScanFn.apply` -> compiled `selective_scan_cuda.fwd`
  (`csrc/selective_scan/selective_scan_fwd_kernel.cuh`).
* Built locally on this host for the target GPU:
    - CUDA toolkit: nvidia/cu13 (nvcc 13.5.37) from the task venv
      `nvidia-cu13` wheels + `nvidia-cuda-cccl` 13.3.5.0.6 headers;
      `-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`; `-std=c++20`;
      `-gencode` for sm_75/80/87/90/100/120/103/110/121 (sm_120 = RTX 5090);
    - torch 2.14.1+cu130; driver 580.196.07; GPU RTX 5090 (cc 12.0).
* Case mapping (the task contract is `[B, L, D]`; mamba-ssm expects
  `[B, D, L]` inside kernels and 4D `[B, G, N, L]` for variable B/C):
    - `u`, `delta`, `z`: `[B, L, D]` -> `transpose(1, 2).contiguous()`
    - `B_mat`, `C_mat`:  `[B, L, N]` -> `transpose(1, 2).contiguous()`
      (mamba-ssm wraps 3D `[B, N, L]` as `[B, 1, N, L]`, n_groups=1)
    - `A`: `[D, N]` float32 (the kernel requires weight_type float32; the
      contract's A comes in u.dtype, so this is an input cast)
    - `D_skip`: `[D]` float32 (same requirement)
    - `delta_bias=None`, `delta_softplus=False` (the contract's `delta` is
      already strictly positive; golden has no softplus)
    - output: `selective_scan_fn` returns `[B, D, L]`, cast to `[B, L, D]`
      contiguous (the candidate contract requires a contiguous output, so the
      final transpose+contiguous copy is part of the fair full-call boundary).

Full-call boundary: the callable timed is `selective_scan(u, delta, A,
B_mat, C_mat, D_skip, z)` below -- all real tensor layout adaptation,
input-dtype casts the kernel requires, the mamba-ssm forward (selective scan
+ D skip + SiLU gate), and producing a contiguous `[B, L, D]` output in
`u.dtype` are inside the timed region, exactly like the candidate's
`selective_scan`.  No caching, no precomputed work, no hidden fast path.

This module is imported lazily by `eval.py` so `preflight` (correctness only)
does not depend on the community baseline.
"""

import torch

BASELINE_NAME = "mamba_ssm_selective_scan"
BASELINE_LABEL = (
    "community SOTA mamba-ssm 2.3.2.post1 selective_scan_fn (selective_scan_cuda "
    "CUDA kernel, locally built for RTX 5090/sm_120), full-call [B,L,D] adapter"
)
BASELINE_REFERENCE_KIND = "mamba_ssm_selective_scan"
BASELINE_VERSION = "mamba-ssm==2.3.2.post1"


def provenance():
    """Return a JSON-serializable provenance record for the baseline."""
    try:
        import mamba_ssm  # noqa: F401

        version = getattr(mamba_ssm, "__version__", "unknown")
    except Exception:  # noqa: BLE001
        version = "unavailable"
    return {
        "name": BASELINE_NAME,
        "label": BASELINE_LABEL,
        "reference_kind": BASELINE_REFERENCE_KIND,
        "package": BASELINE_VERSION,
        "installed_version": version,
        "entry": "mamba_ssm.ops.selective_scan_interface.selective_scan_fn",
        "kernel": "selective_scan_cuda.fwd (csrc/selective_scan/selective_scan_fwd_kernel.cuh)",
        "source": "https://github.com/state-spaces/mamba (PyPI mamba-ssm 2.3.2.post1)",
        "adapter": (
            "u/delta/z [B,L,D]->transpose(1,2).contiguous(); B/C [B,L,N]->"
            "transpose(1,2).contiguous() (3D -> [B,1,N,L]); A,D -> float32; "
            "delta_bias=None, delta_softplus=False; output transpose(1,2).contiguous()"
        ),
        "full_call_boundary": (
            "includes all layout transposes/casts + selective_scan_fn forward + "
            "contiguous [B,L,D] output; no caching or precomputed work"
        ),
        "gpu": "NVIDIA GeForce RTX 5090 (cc 12.0, sm_120)",
        "cuda_toolkit": "nvcc 13.5.37 (nvidia/cu13 wheel in task venv)",
        "torch": torch.__version__,
    }


def _load_entry():
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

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
