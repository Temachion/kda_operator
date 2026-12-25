"""Pinned performance baseline adapter for the Gcd task (not the correctness oracle).

Baseline identity: ``flag_gems_5.4.0_gcd``
  * Implementation: FlagGems 5.4.0 built-in Triton Gcd
    (``flag_gems.ops.gcd.gcd``, package file
    ``/flagos/lib/python3.10/site-packages/flag_gems/ops/gcd.py``, sha256
    ``ef34191e22eb74ce70e0ae32b20c030561b4b2e7b37a2fa0b634d15455b1aa88``),
    invoked as one full call.
  * Selection: user-specified implementation (user asked to re-run using
    FlagGems 5.4.0's built-in Triton gcd).  FlagGems 5.4.0 is the community
    operator library shipped in this FlagOS image; see ``baseline-notes.md``.
  * Platform compatibility shim (does not modify FlagGems files): the installed
    FlagTree 3.6.0/HIP stack maps ``triton.language.extra.libdevice`` to
    ``triton.language.extra.hip.libdevice``, which lacks ``ffs``, while FlagGems'
    ``_ctz`` calls ``libdevice.ffs``.  Before importing FlagGems, this adapter
    installs an equivalent ``ffs`` overload on the HIP libdevice module,
    implemented with the AMD ``v_ffbl_b32`` instruction (1-based position of
    the least significant set bit, 0 for input 0; int32/int64 overloads).
    FlagGems source bytes are untouched.
  * Full-call boundary: one ``baseline.run(x1, x2)`` call is
    ``flag_gems.ops.gcd.gcd(x1, x2)`` including its Python dtype promotion,
    ``torch.broadcast_tensors`` + ``.contiguous()`` materialization of
    broadcast operands, output allocation (``torch.empty_like``), Triton JIT
    dispatch and kernel launch.  That matches the candidate's
    ``gcd(x1, x2)`` full-call boundary in ``eval.py``.
  * Known contract deviations (declared in ``KNOWN_DEVIATIONS``, reported by
    ``eval.py`` but not fatal to the baseline's timing role): FlagGems 5.4.0's
    int16 path builds a LUT with CPU ``torch.gcd`` on int16, whose INT16_MIN
    results carry a negative sign, and its int32/int64 special path returns
    signed Euclidean remainders.  Pairs involving INT_MIN therefore differ from
    the golden oracle only by sign: official case 4 (int16 full range, 1006 of
    67,108,864 elements) and supplementary S_int16_edges / S_int32_edges /
    S_int64_edges (2 elements each).  All other cases (19/20 official, 30/33
    supplementary) are bit-exact.  The candidate must still match the oracle on
    all 53 cases and all 9 contract checks.
"""

import hashlib
from pathlib import Path

import torch
import triton
import triton.language as tl

BASELINE_KIND = "flag_gems_5.4.0_gcd"
BASELINE_LABEL = (
    "FlagGems 5.4.0 built-in Triton gcd (flag_gems.ops.gcd.gcd, full-call) on "
    "Hygon BW1000 with HIP libdevice ffs shim"
)
ORACLE_KIND = "dcu_cannbench_gcd_golden_v2.1.1"

FLAG_GEMS_VERSION = "5.4.0"
FLAG_GEMS_GCD_PATH = "/flagos/lib/python3.10/site-packages/flag_gems/ops/gcd.py"
FLAG_GEMS_GCD_SHA256 = "ef34191e22eb74ce70e0ae32b20c030561b4b2e7b37a2fa0b634d15455b1aa88"

# Declared known deviations of FlagGems 5.4.0 gcd from the golden oracle
# (sign-only mismatches on INT_MIN pairs).  Expected mismatch counts per case;
# eval.py reports them and only fails the baseline on unexpected deviations.
KNOWN_DEVIATIONS = {
    "official": {"4": 1006},
    "supplementary": {"S_int16_edges": 2, "S_int32_edges": 2, "S_int64_edges": 2},
}
KNOWN_DEVIATION_NOTE = (
    "FlagGems 5.4.0 gcd returns -gcd instead of +gcd for some INT_MIN pairs "
    "(int16 LUT built from CPU torch.gcd int16; int32/int64 signed Euclidean "
    "remainder special path). Mismatches are sign-only; timing is unaffected."
)


# ---------------------------------------------------------------------------
# ffs shim for the missing HIP libdevice.ffs (AMD v_ffbl_b32; 1-based).
# ---------------------------------------------------------------------------
@triton.jit
def _ffs_u32(u):
    c = tl.inline_asm_elementwise("v_ffbl_b32 $0, $1;", "=v,v", [u],
                                  dtype=tl.uint32, is_pure=True, pack=1)
    return tl.where(u == 0, tl.zeros_like(u).to(tl.int32), c.to(tl.int32) + 1)


@triton.jit
def _ffs_shim(x):
    if x.dtype == tl.int64:
        u = x.to(tl.uint64, bitcast=True)
        lo = u.to(tl.uint32)
        hi = (u >> 32).to(tl.uint32)
        clo = _ffs_u32(lo)
        chi = _ffs_u32(hi)
        r = tl.where(lo != 0, clo, tl.where(hi != 0, 32 + chi, 0))
        return r.to(tl.int64)
    else:
        u = x.to(tl.uint32, bitcast=True)
        return _ffs_u32(u)


def _install_ffs_shim():
    import triton.language.extra.hip.libdevice as _hip_libdevice

    if not hasattr(_hip_libdevice, "ffs"):
        _hip_libdevice.ffs = _ffs_shim
    return _hip_libdevice


_install_ffs_shim()

import importlib  # noqa: E402

_flag_gems_gcd = importlib.import_module("flag_gems.ops.gcd")  # noqa: E402  (after the shim)

_flag_gems_gcd_path = Path(getattr(_flag_gems_gcd, "__file__", FLAG_GEMS_GCD_PATH))
_actual_sha = hashlib.sha256(_flag_gems_gcd_path.read_bytes()).hexdigest() if _flag_gems_gcd_path.is_file() else FLAG_GEMS_GCD_SHA256
if _actual_sha != FLAG_GEMS_GCD_SHA256:  # pragma: no cover - provenance guard
    raise RuntimeError(
        f"FlagGems gcd source changed: expected {FLAG_GEMS_GCD_SHA256}, got {_actual_sha}"
    )

_fg_gcd = _flag_gems_gcd.gcd


def run(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Full-call performance baseline: FlagGems 5.4.0 built-in Triton gcd."""
    return _fg_gcd(x1, x2)
