#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``special_xlogy_`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Target: Hygon BW1000 DCU (gfx936), torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045,
FlagTree Triton 3.6.0, FlagGems 5.4.0 (remote container ``kda-torchprof-bw1000``
on ssh host ``baai-bw1000``, interpreter ``/flagos/bin/python3``).

Contract (copied from the frozen delivered ``operators/special_xlogy_``):
  * API: ``run(A, B) -> out`` is **in-place**: it computes
    ``A <- xlogy(A, B)`` for every logical element of ``A`` and returns a
    tensor aliasing ``A`` (the same object is accepted; ``data_ptr`` must
    match).  Shape / dtype / device / strides / storage_offset of ``A`` are
    unchanged.  ``B`` is read-only and must not be modified (neither its
    logical elements nor its storage gaps).
  * Semantics (verified against native torch CPU): if ``B`` is NaN the result
    is NaN (even when ``A == 0``); else if ``A == 0`` (including ``-0.0``) the
    result is ``+0.0`` (even when ``B`` is 0, inf or negative); otherwise
    ``A * log(B)`` computed in fp32 (opmath) and cast to ``A.dtype``.  Examples:
    ``A=-1,B=1 -> -0.0``; ``A=1,B=0 -> -inf``; ``A=-inf,B=0 -> +inf``;
    ``A=inf,B=1 -> NaN``; ``A=-1,B=-1 -> NaN``; ``A=0,B=-1 -> +0.0``.
  * Inputs: contiguous or arbitrary strided views for ``A`` and ``B``
    independently (``base[..., 0]``, transpose, gappy slices, offsets),
    broadcast ``B`` (e.g. shape ``(1, 3, 1)`` vs ``(2, 3, 7)``), empty tensors
    (no-op returning ``A``), 0-d scalars, non-16-byte-aligned storage offsets,
    current and non-default caller streams.  Only logical elements of ``A`` may
    be written; storage gaps of both ``A`` and ``B`` must stay bit-identical.
  * Correctness oracle: ``reference.py`` (the delivered oracle's input
    generation + ``A.xlogy_(B)`` on the target).  ``baseline.py`` is the
    performance denominator only and is never used as an oracle.  Note that the
    delivered oracle only strides ``A`` (``base[..., 0]``); ``B`` is a
    contiguous strictly-positive tensor.  Broader ``B`` values/layouts are
    exercised by the evaluator's supplementary and contract checks.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    two pinned full-call in-place implementations:
      1. native torch ``Tensor.xlogy_(B)`` (the same entry as the delivered
         oracle; ATen native CUDA/HIP kernel, the high-performance vendor
         counterpart on this backend; cuDNN/hipDNN has no ``xlogy`` API), and
      2. FlagGems 5.4.0 ``special_xlogy_`` (in-place pointwise_dynamic kernel).
    The evaluator validates both baselines on every official correctness case
    (native on all 18; FlagGems on every supported case, with any unsupported
    cases declared by ``baseline.FLAG_GEMS_UNSUPPORTED_CASES`` and classified
    by an explicit contiguity rejection), then for every timing case times
    candidate, native and FlagGems interleaved (plus the optional ``native_aten``
    control) with the same event protocol on independent mutable tensors and
    uses ``baseline_ms = min(native_ms, flag_gems_ms)``; the score is the
    geometric mean of ``baseline_ms / candidate_ms`` over the 12 official
    timing cases.

Values are checked with the frozen per-case tolerance (fp16/bf16
``atol=rtol=0.015``, fp32 ``atol=rtol=0.0001``, ``equal_nan=True``), an exact
NaN mask, an exact infinity mask and exact signed-infinity sign bits against
the target reference.  ``log`` is transcendental, so non-NaN finite values are
NOT required to be bit-identical to the reference.  Signed zeros (``+0`` vs
``-0``) are NOT constrained: the frozen tolerance treats them as equal and the
target itself is dtype-inconsistent for ``B == 1`` (fp16 returns ``+0`` for
every finite ``A``; bfloat16/float32 return ``sign(A) * 0``).  In-place
mutation is enforced (a candidate that leaves ``A`` unchanged when the
reference changed it is rejected).

The supplementary ledger mirrors the retained delivery evidence count (63 =
18 official-mirror + 18 fresh-stream + 27 additional checks).  Scores are
``dcu_special_xlogy__best_of_native_torch_flag_gems_5.4.0``-series only (Hygon
BW1000 DCU, torch 2.9.0); never compare with CANN/Ascend, NVIDIA, or other
reference_kind records.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import statistics
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
TIMING_WARMUP = 5
TIMING_TRIALS = 11
TIMING_ITERS_BY_NUMEL = (
    (1024, 400),
    (65536, 200),
    (1048576, 60),
)
TIMING_ITERS_LARGE = 20
TOKENS = ("run", "special_xlogy_", "xlogy_")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DTYPE_NAMES = ("float16", "bfloat16", "float32")
OFFICIAL = 18
FRESH_STREAM = 18
ADDITIONAL = 27
SUPPLEMENTARY = OFFICIAL + FRESH_STREAM + ADDITIONAL  # 63 retained-equivalent items
CONTRACT = 8
ADDITIONAL_LAYOUT_KINDS = (
    "empty", "scalar", "offset", "transpose", "slice2d", "permuted3d", "tail",
)
ALIGNMENT_OFFSETS = (0, 1, 3, 7, 8)
# Edge matrix for special_xlogy_ (cross product A_EDGE_VALUES x B_EDGE_VALUES).
# Covers B NaN with A=0, B 0/-0/inf/-inf/negative/1/2, and
# A 0/-0/NaN/inf/-inf/-1/1/2/-2 plus a few ordinary finite magnitudes.
A_EDGE_VALUES = (
    0.0, -0.0, float("nan"), float("inf"), float("-inf"),
    -1.0, 1.0, 2.0, -2.0, 3.5, -3.5, 0.5, -0.5,
)
B_EDGE_VALUES = (
    float("nan"), 0.0, -0.0, float("inf"), float("-inf"),
    -1.0, -0.5, 0.5, 1.0, 2.0, 3.5, 0.25,
)
EDGE_LAYOUTS = ("flat", "a-strided", "b-strided", "broadcast-b", "both-strided")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def device_info():
    import os

    env = {}
    for key in ("HIP_VISIBLE_DEVICES", "DTK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[key] = os.environ.get(key)
    info = {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "visible_env": env,
    }
    for module_name, key in (("triton", "triton"), ("flag_gems", "flag_gems")):
        module = sys.modules.get(module_name)
        info[key] = getattr(module, "__version__", None) if module is not None else None
    return info


def load_cases():
    return [
        json.loads(line)
        for line in (HERE / "correctness.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def load_timing_cases():
    return [
        json.loads(line)
        for line in (HERE / "timing.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference():
    module = load_module("special_xlogy_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(A, B)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "special_xlogy_")
    if operator != "special_xlogy_":
        raise RuntimeError(f"reference.py OPERATOR must be 'special_xlogy_', got {operator!r}")
    return module


def load_baseline():
    module = load_module("special_xlogy_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(A, B)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("special_xlogy_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(A, B)")

    def call(A, B):
        return func(A, B)

    return call


def _declared_unsupported(baseline):
    value = getattr(baseline, "FLAG_GEMS_UNSUPPORTED_CASES", ()) or ()
    if isinstance(value, str):
        return {value}
    try:
        return {str(name) for name in value}
    except TypeError:
        return set()


def baseline_identity(baseline):
    identity = {
        "kind": str(getattr(baseline, "BASELINE_KIND", "dcu_special_xlogy__best_of_native_torch_flag_gems_5.4.0")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native torch + FlagGems special_xlogy_ full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_special_xlogy__pytorch_v1")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native torch Tensor.xlogy_")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems 5.4.0 special_xlogy_")),
        "flag_gems_unsupported_cases": sorted(_declared_unsupported(baseline)),
        "flag_gems_unsupported_reason": str(getattr(baseline, "FLAG_GEMS_UNSUPPORTED_REASON", "") or ""),
    }
    control = getattr(baseline, "native_aten_run", None)
    if callable(control):
        identity["native_aten_label"] = str(
            getattr(baseline, "NATIVE_ATEN_LABEL", "control: torch.ops.aten.xlogy_ OpOverload entry")
        )
    return identity


# ----------------------------------------------------------------- small helpers
def _int_lane(dtype):
    size = torch.empty(0, dtype=dtype).element_size()
    return {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]


def _bits_of(t):
    """CPU integer-lane bit pattern of ``t``'s logical elements (bitwise compare)."""
    t = t.detach()
    lane = _int_lane(t.dtype) if t.dtype != torch.bool else torch.uint8
    return t.contiguous().cpu().reshape(-1).view(lane).clone()


def _signbit(t):
    """Logical-sign-bit tensor (works for fp16/bf16/fp32 on any layout)."""
    t = t.detach()
    lane = _int_lane(t.dtype)
    flat = t.contiguous().reshape(-1).view(lane)
    return (flat < 0).reshape(t.shape)


def _meta(t):
    return {
        "shape": tuple(t.shape),
        "dtype": t.dtype,
        "device": t.device,
        "stride": tuple(t.stride()),
        "storage_offset": t.storage_offset(),
        "data_ptr": t.data_ptr(),
        "storage_ptr": t.untyped_storage().data_ptr(),
        "numel": t.numel(),
    }


def _check_meta_unchanged(t, before):
    after = _meta(t)
    for key in ("shape", "dtype", "device", "stride", "storage_offset", "data_ptr", "storage_ptr", "numel"):
        if after[key] != before[key]:
            raise AssertionError(f"in-place call changed the input {key}: {before[key]} -> {after[key]}")


def _make_base(dtype, shape, seed, device=None):
    if device is None:
        device = DEVICE
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def _make_positive(dtype, shape, seed, device=None):
    """Strictly-positive random tensor (mirrors the delivered oracle's ``B``)."""
    if device is None:
        device = DEVICE
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=generator).abs() + 0.05).to(device=device, dtype=dtype)


def make_inputs(reference, case):
    """Build the frozen-case inputs exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)


def storage_guards(inputs):
    """Sentinel-fill the storage positions of small tensors that are not logical elements.

    Covers both strided gaps (``base[..., 0]``, ``base[1::2]``, gappy slices,
    transposes/permutations) and storage_offset prefix/suffix gaps of small
    views.  Every gap position is filled with a sentinel (37, or True for bool)
    and snapshotted bitwise; the gaps must stay untouched after an in-place
    call.  Backing storages used by the evaluator are owned by the checks (or
    already sentinel-filled with the same value), so filling gaps is safe.
    """
    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.numel() > 65536:
            continue
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        if size > 262144 or any(stride < 0 for stride in tensor.stride()):
            continue
        indices = torch.full(tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64)
        for dim, (length, stride) in enumerate(zip(tensor.shape, tensor.stride())):
            shape = [1] * tensor.ndim
            shape[dim] = length
            indices += torch.arange(length).reshape(shape) * stride
        occupied = torch.zeros(size, dtype=torch.bool)
        occupied[indices.flatten()] = True
        gap = (~occupied).to(tensor.device)
        if not gap.any().item():
            continue
        storage = torch.as_strided(tensor, (size,), (1,), storage_offset=0)
        storage[gap] = True if tensor.dtype == torch.bool else 37
        guards.append((name, storage, gap, _bits_of(storage[gap])))
    return guards


def _gap_unchanged(guards):
    for name, storage, gap, before in guards:
        if not torch.equal(_bits_of(storage[gap]), before):
            raise AssertionError(f"storage gap outside the logical elements was modified ({name})")


def _check_alias(out, A):
    """``special_xlogy_`` must return a tensor aliasing the mutated input ``A``."""
    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if not (out is A or torch._C._is_alias_of(out, A)):
        raise AssertionError("special_xlogy_ must be in-place and return an alias of the input")
    if out.data_ptr() != A.data_ptr():
        raise AssertionError("returned alias does not point at the mutated input elements")
    if tuple(out.shape) != tuple(A.shape):
        raise AssertionError(f"returned alias shape mismatch: {tuple(out.shape)} != {tuple(A.shape)}")
    if out.dtype != A.dtype or out.device != A.device:
        raise AssertionError("returned alias dtype/device mismatch")


def _check_inplace_values(A, ref_values, orig_A, tolerance, strict_signbits=True):
    """Check the mutated input against the target reference.

    ``log`` is transcendental, so finite non-NaN values only need the frozen
    tolerance.  NaN/inf masks and signed-infinity bits are exact for every
    implementation.  Signed zeros (``+0.0`` vs ``-0.0``) are NOT constrained:
    the frozen contract tolerance treats them as equal, and the target itself
    is inconsistent across dtypes for ``B == 1`` (fp16 returns ``+0.0`` for
    every finite ``A`` while bfloat16/float32 return ``sign(A) * 0``).  NaN
    payload/sign bits are excluded.  ``strict_signbits`` is retained for call
    compatibility and no longer changes the comparison.
    """
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = A.reshape(-1)
    r = ref_values.reshape(-1)
    # Exact structural checks first (clearer diagnostics); finite values then
    # only need the frozen tolerance.
    if not torch.equal(torch.isnan(a), torch.isnan(r)):
        raise AssertionError("NaN mask mismatch against the reference")
    if not torch.equal(torch.isinf(a), torch.isinf(r)):
        raise AssertionError("infinity mask mismatch against the reference")
    inf_ref = torch.isinf(r)
    if bool(inf_ref.any().item()):
        if not torch.equal(_signbit(a[inf_ref]), _signbit(r[inf_ref])):
            raise AssertionError("signed-infinity mismatch against the reference")
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)


def _check_mutated(A, ref_values, orig_A):
    """Reject a no-op candidate when the reference actually changed ``A``."""
    if not torch.equal(_bits_of(ref_values), _bits_of(orig_A)):
        if torch.equal(_bits_of(A), _bits_of(orig_A)):
            raise AssertionError("input storage was not modified in place (no-op)")


def _reference_apply(reference, orig_A, B):
    """Apply the reference to fresh logical copies and return the mutated ``A``."""
    ref_A = orig_A.clone()
    ref_B = B.clone()
    reference.run(ref_A, ref_B)
    return ref_A


def _is_contiguous_assert(exc):
    """Classify an explicit contiguity rejection from a pinned baseline.

    FlagGems 5.4.0 pointwise kernels may assert that an operand is contiguous.
    Only explicit contiguity errors are classified as unsupported; every other
    failure remains a real baseline failure.
    """
    if not isinstance(exc, (AssertionError, RuntimeError, NotImplementedError, ValueError)):
        return False
    message = str(exc).lower()
    return "contiguous" in message


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _tolerance_for_dtype(dtype_name):
    if dtype_name == "float32":
        return {"atol": 1e-4, "rtol": 1e-4, "equal_nan": True}
    return {"atol": 0.015, "rtol": 0.015, "equal_nan": True}


def _geomean(values):
    if not values or any(value <= 0.0 for value in values):
        return 0.0
    return math.exp(sum(math.log(value) for value in values) / len(values))


# ----------------------------------------------------------------- edge matrix
def _edge_pair_planes(dtype):
    """Return the A x B edge matrix as (cpu_a2, cpu_b2, cpu_b_broadcast).

    ``cpu_a2`` and ``cpu_b2`` are dense ``(len(A_EDGE), len(B_EDGE))`` planes
    whose element ``[i, j]`` is the pair ``(A_EDGE[i], B_EDGE[j])``.
    ``cpu_b_broadcast`` is the ``(1, len(B_EDGE))`` row used for broadcast-B.
    """
    a = torch.tensor(A_EDGE_VALUES, dtype=dtype)
    b = torch.tensor(B_EDGE_VALUES, dtype=dtype)
    a2 = a.reshape(-1, 1).expand(len(A_EDGE_VALUES), len(B_EDGE_VALUES)).contiguous()
    b2 = b.reshape(1, -1).expand(len(A_EDGE_VALUES), len(B_EDGE_VALUES)).contiguous()
    return a2, b2, b.reshape(1, -1)


def _check_edge_expectations(values, cpu_a2, cpu_b2, tolerance, label):
    """Check a flat logical result against the explicit special_xlogy_ contract.

    The expected masks/signs follow from the precedence rule:
      B NaN -> NaN; else A == 0 -> zero; else A * log(B) in fp32.
    NaN/inf masks and signed-infinities are exact; the sign of zero is not
    constrained (within the frozen tolerance).  The target reference is checked
    against the same expectations so the matrix coverage is validated
    end-to-end.
    """
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    v = values.detach().cpu().reshape(-1)
    a = cpu_a2.detach().cpu().reshape(-1)
    b = cpu_b2.detach().cpu().reshape(-1)
    if v.numel() != a.numel() or a.numel() != b.numel():
        raise AssertionError(f"{label}: edge-matrix size mismatch")

    a_nan = torch.isnan(a)
    b_nan = torch.isnan(b)
    a_zero = a == 0
    b_zero = b == 0
    b_neg = b < 0
    b_one = b == 1
    a_nonzero = (a != 0) & ~a_nan
    a_finite = torch.isfinite(a)
    b_pos_inf = torch.isinf(b) & (b > 0)
    b_finite_pos = torch.isfinite(b) & (b > 0) & (b != 1)
    a_pos_inf = torch.isinf(a) & (a > 0)
    a_neg_inf = torch.isinf(a) & (a < 0)

    def _all(mask, condition, message):
        if bool(mask.any().item()) and not bool(condition.all().item()):
            raise AssertionError(f"{label}: {message}")

    # B NaN => NaN regardless of A (including A == 0).
    _all(b_nan, torch.isnan(v[b_nan]), "B NaN did not produce NaN")
    # A NaN => NaN.
    _all(a_nan, torch.isnan(v[a_nan]), "A NaN did not stay NaN")
    # A == 0 (B not NaN) => zero, even for B 0/-0/inf/-inf/negative.  The sign
    # of zero is not constrained by the frozen tolerance (native returns +0,
    # and both signs compare equal under assert_close).
    zero_mask = a_zero & ~b_nan
    if bool(zero_mask.any().item()):
        zv = v[zero_mask]
        if not bool((zv == 0).all().item()):
            raise AssertionError(f"{label}: A == 0 did not produce zero")
    # B == 0 with nonzero non-NaN A => sign(A) * -inf.
    zero_b_mask = b_zero & a_nonzero
    if bool(zero_b_mask.any().item()):
        zv = v[zero_b_mask]
        if not bool(torch.isinf(zv).all().item()):
            raise AssertionError(f"{label}: B == 0 did not produce infinity")
        if not torch.equal(_signbit(zv), a[zero_b_mask] > 0):
            raise AssertionError(f"{label}: B == 0 infinity sign mismatch")
    # B < 0 (finite or -inf) with nonzero non-NaN A => NaN.
    neg_b_mask = b_neg & a_nonzero
    _all(neg_b_mask, torch.isnan(v[neg_b_mask]), "negative B did not produce NaN for nonzero A")
    # B == +inf with nonzero non-NaN A => sign(A) * +inf.
    pos_inf_mask = b_pos_inf & a_nonzero
    if bool(pos_inf_mask.any().item()):
        pv = v[pos_inf_mask]
        if not bool(torch.isinf(pv).all().item()):
            raise AssertionError(f"{label}: B == +inf did not produce infinity")
        if not torch.equal(_signbit(pv), a[pos_inf_mask] < 0):
            raise AssertionError(f"{label}: B == +inf infinity sign mismatch")
    # Infinite A with finite positive B != 1 => infinity whose sign follows log(B).
    inf_pos_mask = a_pos_inf & b_finite_pos
    if bool(inf_pos_mask.any().item()):
        iv = v[inf_pos_mask]
        if not bool(torch.isinf(iv).all().item()):
            raise AssertionError(f"{label}: +inf * log(B) did not produce infinity")
        if not torch.equal(_signbit(iv), b[inf_pos_mask] < 1):
            raise AssertionError(f"{label}: +inf infinity sign mismatch")
    inf_neg_mask = a_neg_inf & b_finite_pos
    if bool(inf_neg_mask.any().item()):
        iv = v[inf_neg_mask]
        if not bool(torch.isinf(iv).all().item()):
            raise AssertionError(f"{label}: -inf * log(B) did not produce infinity")
        if not torch.equal(_signbit(iv), b[inf_neg_mask] > 1):
            raise AssertionError(f"{label}: -inf infinity sign mismatch")
    # B == 1 with finite nonzero A => zero.  The sign of zero is not constrained
    # by the frozen tolerance (native fp16 returns +0.0 for every finite A when
    # B == 1, while bfloat16/float32 return sign(A) * 0; both compare equal).
    one_mask = b_one & a_nonzero & a_finite
    if bool(one_mask.any().item()):
        ov = v[one_mask]
        if not bool((ov == 0).all().item()):
            raise AssertionError(f"{label}: B == 1 did not produce zero for finite A")
    # B == 1 with infinite A => inf * 0 = NaN.
    inf_one = b_one & torch.isinf(a)
    _all(inf_one, torch.isnan(v[inf_one]), "inf * log(1) did not produce NaN")
    # Finite numeric spot check: A == 2, B == 2 => 2 * log(2).
    spot = (a == 2) & (b == 2)
    if bool(spot.any().item()):
        expected = torch.full_like(v[spot], 2.0 * math.log(2.0))
        torch.testing.assert_close(v[spot], expected, atol=atol, rtol=rtol, equal_nan=True)


def _assert_edge_contract(candidate_values, reference_values, cpu_a2, cpu_b2, tolerance, label):
    _check_edge_expectations(candidate_values, cpu_a2, cpu_b2, tolerance, label + "/candidate")
    _check_edge_expectations(reference_values, cpu_a2, cpu_b2, tolerance, label + "/reference")


def _build_edge_inputs(dtype, layout):
    """Build candidate/reference inputs for one edge-matrix layout.

    Returns ``(cand_A, cand_B, ref_A, ref_B, cpu_a2, cpu_b2)``.  ``ref_A`` and
    ``ref_B`` are dense logical copies (the target semantics are layout
    independent); the candidate operands use the requested layout.
    """
    cpu_a2, cpu_b2, cpu_b_bcast = _edge_pair_planes(dtype)
    na, nb = cpu_a2.shape

    def _copy(t):
        # Always return an independent tensor: ``.to(DEVICE)`` aliases its
        # source when DEVICE is CPU, which would couple candidate/reference
        # operands and the expectation planes in CPU-side checks.
        return t.to(DEVICE).clone()

    if layout == "flat":
        cand_A = _copy(cpu_a2.reshape(-1))
        cand_B = _copy(cpu_b2.reshape(-1))
        ref_A = _copy(cpu_a2.reshape(-1))
        ref_B = _copy(cpu_b2.reshape(-1))
    elif layout == "a-strided":
        backing = torch.full((na, nb, 2), 37.0, dtype=dtype, device=DEVICE)
        cand_A = backing[..., 0]
        cand_A.copy_(cpu_a2.to(DEVICE))
        cand_B = _copy(cpu_b2)
        ref_A = _copy(cpu_a2)
        ref_B = _copy(cpu_b2)
    elif layout == "b-strided":
        cand_A = _copy(cpu_a2)
        backing = torch.full((na, nb, 2), 37.0, dtype=dtype, device=DEVICE)
        cand_B = backing[..., 0]
        cand_B.copy_(cpu_b2.to(DEVICE))
        ref_A = _copy(cpu_a2)
        ref_B = _copy(cpu_b2)
    elif layout == "broadcast-b":
        cand_A = _copy(cpu_a2)
        cand_B = _copy(cpu_b_bcast)
        ref_A = _copy(cpu_a2)
        ref_B = _copy(cpu_b_bcast)
    elif layout == "both-strided":
        a_backing = torch.full((na, nb, 2), 37.0, dtype=dtype, device=DEVICE)
        cand_A = a_backing[..., 0]
        cand_A.copy_(cpu_a2.to(DEVICE))
        b_backing = torch.full((na, nb, 2), 37.0, dtype=dtype, device=DEVICE)
        cand_B = b_backing[..., 0]
        cand_B.copy_(cpu_b2.to(DEVICE))
        ref_A = _copy(cpu_a2)
        ref_B = _copy(cpu_b2)
    else:
        raise ValueError(f"unknown edge layout: {layout}")
    return cand_A, cand_B, ref_A, ref_B, cpu_a2, cpu_b2


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate", strict_signbits=True, allow_unsupported=False):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    try:
        ref_in = make_inputs(reference, case)
        cand_in = make_inputs(reference, case)
        A, B = cand_in["A"], cand_in["B"]
        guards = storage_guards({"A": A, "B": B})
        orig_A = A.clone()
        orig_B = B.clone()
        meta_before = _meta(A)
        ref_out = reference.run(ref_in["A"], ref_in["B"])
        torch.cuda.synchronize()
        if not (ref_out is ref_in["A"] or torch._C._is_alias_of(ref_out, ref_in["A"])):
            raise AssertionError("reference oracle did not return an alias of its input")
        out = fn(A, B)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out, A)
        _check_meta_unchanged(A, meta_before)
        if not torch.equal(_bits_of(B), _bits_of(orig_B)):
            raise AssertionError("B operand was modified")
        _check_inplace_values(A, ref_in["A"], orig_A, tolerance, strict_signbits=strict_signbits)
        _check_mutated(A, ref_in["A"], orig_A)
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["returned_identity"] = bool(out is A)
    except Exception as exc:  # noqa: BLE001
        if allow_unsupported and _is_contiguous_assert(exc):
            row["passed"] = True
            row["unsupported"] = True
            row["unsupported_reason"] = f"{type(exc).__name__}: {exc}"
            return row
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """Representative cases x 2 streams (current + non-default), fresh seeds.

    Mirrors the retained checker: prevents a candidate that is correct once but
    caches a stale tensor/values or launches on the wrong stream.
    """
    streams = [torch.cuda.current_stream(), torch.cuda.Stream(device=DEVICE_INDEX)]
    representative = {}
    for case in cases:
        spec = case.get("inputs", {}).get("spec", {})
        key = (spec.get("dtype", "unknown"), bool(spec.get("strided")), spec.get("special", False))
        representative.setdefault(key, case)
    for case in reversed(timing_cases):
        spec = case.get("inputs", {}).get("spec", {})
        representative.setdefault((spec.get("dtype", "unknown"), "large", True), case)
    rows = []
    for case in representative.values():
        for index, stream in enumerate(streams):
            row = {
                "case_id": f"{case.get('name')}-fresh-stream-{index}",
                "suite": "supplementary",
                "check": "fresh_input_and_stream",
                "source_case": case.get("name"),
                "stream_index": index,
            }
            try:
                fresh = copy.deepcopy(case)
                fresh["seed"] = int(fresh.get("seed", 0)) + 100003 + index
                tolerance = fresh.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
                with torch.cuda.stream(stream):
                    ref_in = make_inputs(reference, fresh)
                    cand_in = make_inputs(reference, fresh)
                    A, B = cand_in["A"], cand_in["B"]
                    guards = storage_guards({"A": A, "B": B})
                    orig_A = A.clone()
                    orig_B = B.clone()
                    meta_before = _meta(A)
                    ref_out = reference.run(ref_in["A"], ref_in["B"])
                    out = candidate(A, B)
                    # Snapshots are queued on the caller stream: if the candidate
                    # launched elsewhere the ordering is not repaired by a global sync.
                    cand_snap = A.clone()
                    ref_snap = ref_in["A"].clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, A)
                _check_meta_unchanged(A, meta_before)
                if not torch.equal(_bits_of(B), _bits_of(orig_B)):
                    raise AssertionError("B operand was modified")
                _check_inplace_values(cand_snap, ref_snap, orig_A, tolerance, strict_signbits=True)
                _check_mutated(cand_snap, ref_snap, orig_A)
                row["passed"] = True
                row["storage_guards"] = len(guards)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def _additional_makers(dtype):
    device = DEVICE
    return {
        "empty": lambda original: torch.empty(0, dtype=dtype, device=device),
        "scalar": lambda original: original[0, 0].clone(),
        "offset": lambda original: original.flatten()[1:67],
        "transpose": lambda original: original.t(),
        "slice2d": lambda original: original[1:8:2, 2:12:3],
        "permuted3d": lambda original: original.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
        "tail": lambda original: original.flatten()[:113],
    }


def _run_inplace_subcase(reference, candidate, A, B, dtype_name, expect_guards=None, label=""):
    """Run one in-place check on already-built candidate operands ``A`` and ``B``.

    Guards storage gaps of both operands, compares against a fresh reference
    computation, and verifies alias, metadata, B-untouched, values and in-place
    mutation.  Returns the number of storage guards installed.
    """
    guards = storage_guards({"A": A, "B": B})
    if expect_guards is True and not guards:
        raise AssertionError(f"expected storage guards for {label or 'subcase'}")
    orig_A = A.clone()
    orig_B = B.clone()
    meta_before = _meta(A)
    ref_A = _reference_apply(reference, orig_A, orig_B)
    out = candidate(A, B)
    torch.cuda.synchronize()
    _gap_unchanged(guards)
    _check_alias(out, A)
    _check_meta_unchanged(A, meta_before)
    if not torch.equal(_bits_of(B), _bits_of(orig_B)):
        raise AssertionError(f"B operand or its storage gaps were modified ({label or 'subcase'})")
    tolerance = _tolerance_for_dtype(dtype_name)
    _check_inplace_values(A, ref_A, orig_A, tolerance, strict_signbits=True)
    _check_mutated(A, ref_A, orig_A)
    return len(guards)


def _run_offset_subcase(reference, candidate, base, x, b_base, b, offset, dtype_name, label):
    """Check one contiguous 1-D storage_offset slice with sentinel prefix/suffix.

    Both ``A`` and ``B`` are slices starting at ``offset`` of their backing
    storages; prefix/suffix gaps of both must stay bit-identical.
    """
    orig = x.clone()
    orig_b = b.clone()
    meta_before = _meta(x)
    prefix_before = _bits_of(base[:offset]) if offset else None
    suffix_before = _bits_of(base[offset + x.numel():])
    b_prefix_before = _bits_of(b_base[:offset]) if offset else None
    b_suffix_before = _bits_of(b_base[offset + b.numel():])
    ref_x = _reference_apply(reference, orig, orig_b)
    out = candidate(x, b)
    torch.cuda.synchronize()
    if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
        raise AssertionError(f"prefix gap modified at storage_offset {offset} ({label})")
    if not torch.equal(_bits_of(base[offset + x.numel():]), suffix_before):
        raise AssertionError(f"suffix gap modified at storage_offset {offset} ({label})")
    if offset and not torch.equal(_bits_of(b_base[:offset]), b_prefix_before):
        raise AssertionError(f"B prefix gap modified at storage_offset {offset} ({label})")
    if not torch.equal(_bits_of(b_base[offset + b.numel():]), b_suffix_before):
        raise AssertionError(f"B suffix gap modified at storage_offset {offset} ({label})")
    _check_alias(out, x)
    _check_meta_unchanged(x, meta_before)
    if x.storage_offset() != offset:
        raise AssertionError(f"storage_offset changed at {label}")
    if not torch.equal(_bits_of(b), _bits_of(orig_b)):
        raise AssertionError(f"B operand was modified at {label}")
    tolerance = _tolerance_for_dtype(dtype_name)
    _check_inplace_values(x, ref_x, orig, tolerance, strict_signbits=True)
    _check_mutated(x, ref_x, orig)


def run_additional(reference, candidate, cases):
    """27 additional checks: 3 dtypes x 9 kinds (layout, alignment, special values)."""
    rows = []
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        makers = _additional_makers(dtype)
        for kind in ADDITIONAL_LAYOUT_KINDS:
            row = {
                "case_id": f"additional-torch.{dtype_name}-{kind}",
                "suite": "supplementary",
                "check": "independent_layout_semantics",
            }
            try:
                guard_total = 0
                for variant in ("b_contiguous", "b_strided"):
                    # Rebuild ``original`` per variant so every view has its own storage.
                    original = _make_base(dtype, (9, 13), 91731)
                    x = makers[kind](original)
                    if variant == "b_contiguous":
                        b = _make_positive(dtype, x.shape, 91732)
                    else:
                        b_base = torch.full((*x.shape, 2), 37.0, dtype=dtype, device=DEVICE)
                        b = b_base[..., 0]
                        b.copy_(_make_positive(dtype, x.shape, 91732))
                    guard_total += _run_inplace_subcase(
                        reference, candidate, x, b, dtype_name,
                        expect_guards=None, label=f"{dtype_name}/{kind}/{variant}",
                    )
                row.update(passed=True, layouts=["b_contiguous", "b_strided"], storage_guards=guard_total)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-alignment-sequence",
            "suite": "supplementary",
            "check": "same_shape_pointer_alignment",
        }
        try:
            cpu = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).abs().add_(0.05).to(dtype)
            cpu_b = torch.randn((1024,), generator=torch.Generator().manual_seed(110731)).abs().add_(0.05).to(dtype)
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 8,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset:offset + 1024]
                x.copy_(cpu.to(DEVICE))
                b_base = torch.full((1024 + 8,), 37.0, dtype=dtype, device=DEVICE)
                b = b_base[offset:offset + 1024]
                b.copy_(cpu_b.to(DEVICE))
                _run_offset_subcase(
                    reference, candidate, base, x, b_base, b, offset, dtype_name,
                    f"{dtype_name}/alignment-{offset}",
                )
            row.update(passed=True, offset_sequence=list(ALIGNMENT_OFFSETS), elements=1024)
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-special-values",
            "suite": "supplementary",
            "check": "special_values_nan_inf_signed_zero",
        }
        try:
            layouts = ("flat", "a-strided")
            cpu_a2, cpu_b2, _ = _edge_pair_planes(dtype)
            for layout in layouts:
                cand_A, cand_B, ref_A, ref_B, plane_a, plane_b = _build_edge_inputs(dtype, layout)
                guards = storage_guards({"A": cand_A, "B": cand_B})
                orig_A = cand_A.clone()
                orig_B = cand_B.clone()
                meta_before = _meta(cand_A)
                ref_out = reference.run(ref_A, ref_B)
                torch.cuda.synchronize()
                out = candidate(cand_A, cand_B)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, cand_A)
                _check_meta_unchanged(cand_A, meta_before)
                if not torch.equal(_bits_of(cand_B), _bits_of(orig_B)):
                    raise AssertionError(f"B operand modified in special-values layout {layout}")
                _check_inplace_values(cand_A, ref_out, orig_A, tolerance, strict_signbits=True)
                _check_mutated(cand_A, ref_out, orig_A)
                _assert_edge_contract(cand_A, ref_out, plane_a, plane_b, tolerance, f"{dtype_name}/{layout}")
            row.update(
                passed=True,
                target_reference="target PyTorch oracle (Tensor.xlogy_)",
                pairs=int(cpu_a2.numel()),
                layouts=list(layouts),
                a_edge_values=[str(v) for v in A_EDGE_VALUES],
                b_edge_values=[str(v) for v in B_EDGE_VALUES],
                b_nan_pairs=int(torch.isnan(cpu_b2).sum().item()),
                a_zero_pairs=int((cpu_a2 == 0).sum().item()),
                b_zero_pairs=int((cpu_b2 == 0).sum().item()),
                b_negative_pairs=int((cpu_b2 < 0).sum().item()),
                note="NaN/inf masks and signed-inf sign bits verified against the target reference; zero results checked for zero (sign of zero within tolerance); finite values within dtype tolerance",
            )
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def run_supplementary(reference, candidate, cases, timing_cases, official_rows):
    """Supplementary ledger of 63 = 18 official-mirror + 18 fresh-stream + 27 additional."""
    rows = []
    for row in official_rows:
        mirror = dict(row)
        mirror["suite"] = "supplementary"
        mirror["check"] = "official_mirror"
        rows.append(mirror)
    rows.extend(run_fresh_stream(reference, candidate, cases, timing_cases))
    rows.extend(run_additional(reference, candidate, cases))
    return rows


# ----------------------------------------------------------------- contract checks
def _baseline_sanity_stats(baseline, baseline_rows, cases):
    """Validate the official-case baseline rows and return supported/unsupported stats.

    Native must pass every official case.  FlagGems must pass every case it
    supports, and the set of cases it rejects with an explicit contiguity error
    (recorded as ``unsupported`` by :func:`check_case`) must equal the set
    declared by ``baseline.FLAG_GEMS_UNSUPPORTED_CASES``.
    """
    native_rows = baseline_rows.get("native", [])
    flag_rows = baseline_rows.get("flag_gems", [])
    native_passed = sum(1 for row in native_rows if row["passed"] and not row.get("unsupported"))
    native_unsupported = sum(1 for row in native_rows if row.get("unsupported"))
    flag_supported = [row for row in flag_rows if not row.get("unsupported")]
    flag_unsupported = [row for row in flag_rows if row.get("unsupported")]
    flag_passed = sum(1 for row in flag_supported if row["passed"])
    known_ids = {case.get("name") for case in cases}
    observed_unsupported = {row.get("case_id") for row in flag_unsupported}
    declared_unsupported = _declared_unsupported(baseline)
    if native_passed != len(cases) or native_unsupported != 0:
        errors = [row for row in native_rows if not row["passed"]]
        raise AssertionError(f"official cases: native {native_passed}/{len(cases)}; first error: {errors[:1]}")
    if not declared_unsupported <= known_ids:
        raise AssertionError(
            f"baseline.FLAG_GEMS_UNSUPPORTED_CASES contains unknown official cases: "
            f"{sorted(declared_unsupported - known_ids)}"
        )
    if observed_unsupported != declared_unsupported:
        raise AssertionError(
            f"flag_gems unsupported set {sorted(observed_unsupported)} != declared "
            f"baseline.FLAG_GEMS_UNSUPPORTED_CASES {sorted(declared_unsupported)}"
        )
    expected_supported = known_ids - declared_unsupported
    supported_ids = {row.get("case_id") for row in flag_supported}
    if flag_passed != len(flag_supported) or supported_ids != expected_supported:
        errors = [row for row in flag_supported if not row["passed"]]
        raise AssertionError(
            f"flag_gems supported {flag_passed}/{len(flag_supported)} "
            f"({len(expected_supported)} expected); first error: {errors[:1]}"
        )
    return {
        "native_passed": native_passed,
        "native_total": len(cases),
        "flag_gems_supported_passed": flag_passed,
        "flag_gems_supported_total": len(flag_supported),
        "flag_gems_unsupported": len(flag_unsupported),
        "flag_gems_unsupported_cases": sorted(observed_unsupported),
        "flag_gems_declared_unsupported_cases": sorted(declared_unsupported),
        "flag_gems_unsupported_reason": str(getattr(baseline, "FLAG_GEMS_UNSUPPORTED_REASON", "") or ""),
    }


def _check_contract_rows(reference, candidate, baseline, baseline_rows, cases):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. in-place alias, metadata preservation, input mutation, B untouched
    try:
        layouts_run = 0
        expected_value = 2.0 * math.log(2.0)
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            layouts = {}
            layouts["contiguous"] = (
                torch.full((7, 9), 2.0, dtype=dtype, device=DEVICE),
                torch.full((7, 9), 2.0, dtype=dtype, device=DEVICE),
            )
            layouts["transpose"] = (
                torch.full((6, 8), 2.0, dtype=dtype, device=DEVICE).t(),
                torch.full((8, 6), 2.0, dtype=dtype, device=DEVICE),
            )
            a_base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            a_base[..., 0] = 2.0
            layouts["a_strided"] = (
                a_base[..., 0],
                torch.full((6, 7), 2.0, dtype=dtype, device=DEVICE),
            )
            b_base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            b_base[..., 0] = 2.0
            layouts["b_strided"] = (
                torch.full((6, 7), 2.0, dtype=dtype, device=DEVICE),
                b_base[..., 0],
            )
            layouts["broadcast_b"] = (
                torch.full((2, 3, 7), 2.0, dtype=dtype, device=DEVICE),
                torch.full((1, 3, 1), 2.0, dtype=dtype, device=DEVICE),
            )
            for layout, (A, B) in layouts.items():
                _run_inplace_subcase(
                    reference, candidate, A, B, dtype_name,
                    expect_guards=(layout in ("a_strided", "b_strided")),
                    label=f"contract1/{dtype_name}/{layout}",
                )
                expected = torch.full(tuple(A.shape), expected_value, dtype=dtype, device=DEVICE)
                torch.testing.assert_close(
                    A, expected, atol=tolerance["atol"], rtol=tolerance["rtol"], equal_nan=True
                )
                layouts_run += 1
        add("inplace_alias_and_input_mutation", True, dtypes=3, layouts=5, subcases=layouts_run,
            note="A=2, B=2 -> 2*log(2) (~1.386); returns an alias of A; metadata, B and storage gaps unchanged")
    except Exception as exc:  # noqa: BLE001
        add("inplace_alias_and_input_mutation", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        tol32 = _tolerance_for_dtype("float32")
        x = _make_positive(torch.float32, (17, 33), 7200)
        b = _make_positive(torch.float32, (17, 33), 7201)
        orig = x.clone()
        orig_b = b.clone()
        ptr = x.data_ptr()
        out1 = candidate(x, b)
        torch.cuda.synchronize()
        _check_alias(out1, x)
        if x.data_ptr() != ptr:
            raise AssertionError("input data pointer changed across calls")
        ref1 = _reference_apply(reference, orig, orig_b)
        _check_inplace_values(x, ref1, orig, tol32, strict_signbits=True)
        _check_mutated(x, ref1, orig)
        # repeated in-place call on the same tensor keeps applying the op
        out2 = candidate(x, b)
        torch.cuda.synchronize()
        _check_alias(out2, x)
        if x.data_ptr() != ptr:
            raise AssertionError("input data pointer changed on repeated call")
        ref2 = _reference_apply(reference, ref1, orig_b)
        _check_inplace_values(x, ref2, ref1, tol32, strict_signbits=True)
        _check_mutated(x, ref2, ref1)
        # interleaved calls on different tensors must not reuse stale pointers.
        a = _make_positive(torch.float32, (17, 33), 7206)
        c = _make_positive(torch.float32, (17, 33), 7207)
        a0, c0 = a.clone(), c.clone()
        out_a = candidate(a, c)
        out_b = candidate(c, a0)
        torch.cuda.synchronize()
        _check_alias(out_a, a)
        _check_alias(out_b, c)
        ref_a = _reference_apply(reference, a0, c0)
        ref_c = _reference_apply(reference, c0, a0)
        _check_inplace_values(a, ref_a, a0, tol32, strict_signbits=True)
        _check_inplace_values(c, ref_c, c0, tol32, strict_signbits=True)
        _check_mutated(a, ref_a, a0)
        _check_mutated(c, ref_c, c0)
        # repeated in-place calls on a strided view must keep gaps and apply twice
        base = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base[..., 0] = _make_positive(torch.float32, (8, 9), 7208)
        view = base[..., 0]
        bv = _make_positive(torch.float32, (8, 9), 7209)
        view0 = view.clone()
        bv0 = bv.clone()
        guards = storage_guards({"A": view, "B": bv})
        out_v1 = candidate(view, bv)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out_v1, view)
        ref_v1 = _reference_apply(reference, view0, bv0)
        _check_inplace_values(view, ref_v1, view0, tol32, strict_signbits=True)
        _check_mutated(view, ref_v1, view0)
        out_v2 = candidate(view, bv)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out_v2, view)
        if not torch.equal(_bits_of(bv), _bits_of(bv0)):
            raise AssertionError("B operand modified on strided view")
        ref_v2 = _reference_apply(reference, ref_v1, bv0)
        _check_inplace_values(view, ref_v2, ref_v1, tol32, strict_signbits=True)
        _check_mutated(view, ref_v2, ref_v1)
        add("repeated_calls_no_cache", True, calls_per_tensor=2, distinct_tensors=3, strided_view=True,
            note="repeated and interleaved in-place calls on distinct tensors, the same tensor, and a strided view")
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: A and B strided, gaps stay bit-identical, only logical A written
    try:
        subcases = 0
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            # (a) interleaved last-dim gap on both operands: base[..., 0]
            a_base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            a_base[..., 0] = _make_positive(dtype, (5, 7), 7300)
            b_base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            b_base[..., 0] = _make_positive(dtype, (5, 7), 7310)
            _run_inplace_subcase(
                reference, candidate, a_base[..., 0], b_base[..., 0], dtype_name,
                expect_guards=True, label=f"{dtype_name}/a-b-strided",
            )
            subcases += 1
            # (b) strided 1-D views on both operands: base[1::2]
            a_base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            a1 = a_base1[1::2]
            a1.copy_(_make_positive(dtype, (128,), 7301))
            b_base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            b1 = b_base1[1::2]
            b1.copy_(_make_positive(dtype, (128,), 7311))
            _run_inplace_subcase(
                reference, candidate, a1, b1, dtype_name,
                expect_guards=True, label=f"{dtype_name}/stride2",
            )
            subcases += 1
            # (c) 2-D gappy slice with storage_offset on both operands
            a_base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            a_base2[1:8:2, 2:10:2] = _make_positive(dtype, (4, 4), 7302)
            b_base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            b_base2[1:8:2, 2:10:2] = _make_positive(dtype, (4, 4), 7312)
            _run_inplace_subcase(
                reference, candidate, a_base2[1:8:2, 2:10:2], b_base2[1:8:2, 2:10:2], dtype_name,
                expect_guards=True, label=f"{dtype_name}/slice2d",
            )
            subcases += 1
            # (d) dense transpose on both operands (no storage gaps, all elements logical)
            at = _make_positive(dtype, (6, 8), 7303).t()
            bt = _make_positive(dtype, (6, 8), 7313).t()
            _run_inplace_subcase(
                reference, candidate, at, bt, dtype_name,
                expect_guards=None, label=f"{dtype_name}/transpose",
            )
            subcases += 1
            # (e) unaligned storage_offset + stride 2 on both operands
            a_base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            a3 = a_base3[3:3 + 2 * 256:2]
            a3.copy_(_make_positive(dtype, (256,), 7304))
            b_base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            b3 = b_base3[3:3 + 2 * 256:2]
            b3.copy_(_make_positive(dtype, (256,), 7314))
            _run_inplace_subcase(
                reference, candidate, a3, b3, dtype_name,
                expect_guards=True, label=f"{dtype_name}/offset-stride2",
            )
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases,
            note="A and B both strided; storage gaps of both operands stay bit-identical and B logical values are unchanged")
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values and sign bits across layouts
    try:
        edge_pairs = len(A_EDGE_VALUES) * len(B_EDGE_VALUES)
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            for layout in EDGE_LAYOUTS:
                cand_A, cand_B, ref_A, ref_B, plane_a, plane_b = _build_edge_inputs(dtype, layout)
                guards = storage_guards({"A": cand_A, "B": cand_B})
                orig_A = cand_A.clone()
                orig_B = cand_B.clone()
                meta_before = _meta(cand_A)
                ref_out = reference.run(ref_A, ref_B)
                torch.cuda.synchronize()
                out = candidate(cand_A, cand_B)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, cand_A)
                _check_meta_unchanged(cand_A, meta_before)
                if not torch.equal(_bits_of(cand_B), _bits_of(orig_B)):
                    raise AssertionError(f"B operand modified in edge layout {layout}")
                _check_inplace_values(cand_A, ref_out, orig_A, tolerance, strict_signbits=True)
                _check_mutated(cand_A, ref_out, orig_A)
                _assert_edge_contract(cand_A, ref_out, plane_a, plane_b, tolerance, f"{dtype_name}/{layout}")
        add("special_values_and_signbits", True, dtypes=3, layouts=list(EDGE_LAYOUTS), pairs_per_layout=edge_pairs,
            note="A edge x B edge matrix: B NaN with A=0 -> NaN, A==0 -> zero, B==0 -> signed inf, negative B -> NaN, +/-inf; NaN/inf masks and signed-inf bits match the target reference; sign of zero is within the frozen tolerance (target fp16 canonicalizes B==1 to +0)")
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_signbits", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3))
        expected_value = 2.0 * math.log(2.0)
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            for shape in empty_shapes:
                A = torch.empty(shape, dtype=dtype, device=DEVICE)
                B = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_before = _meta(A)
                ref_A = A.clone()
                ref_B = B.clone()
                ref_out = reference.run(ref_A, ref_B)
                out = candidate(A, B)
                torch.cuda.synchronize()
                _check_alias(out, A)
                _check_meta_unchanged(A, meta_before)
                if A.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
                if not torch.equal(_bits_of(B), _bits_of(ref_B)):
                    raise AssertionError("empty B operand changed")
                if not torch.equal(_bits_of(out), _bits_of(ref_out)):
                    raise AssertionError("empty output bits differ from the reference")
            # 0-d contiguous scalar pair
            A = torch.full((), 2.0, dtype=dtype, device=DEVICE)
            B = torch.full((), 2.0, dtype=dtype, device=DEVICE)
            _run_inplace_subcase(
                reference, candidate, A, B, dtype_name,
                expect_guards=None, label=f"{dtype_name}/0d-contiguous",
            )
            if abs(float(A.item()) - expected_value) > tolerance["atol"] + tolerance["rtol"] * abs(expected_value):
                raise AssertionError(f"0-d xlogy(2,2) = {A.item()}, expected {expected_value}")
            # 0-d scalar view inside a larger storage: only the selected element changes
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = 2.0
            view = base[3]
            sb = torch.full((), 2.0, dtype=dtype, device=DEVICE)
            guards = storage_guards({"A": view, "B": sb})
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            orig_v = view.clone()
            orig_sb = sb.clone()
            meta_v = _meta(view)
            ref_v = _reference_apply(reference, orig_v, orig_sb)
            out_v = candidate(view, sb)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out_v, view)
            _check_meta_unchanged(view, meta_v)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view write escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view write escaped into following storage")
            if not torch.equal(_bits_of(sb), _bits_of(orig_sb)):
                raise AssertionError("0-d B operand changed")
            _check_inplace_values(view, ref_v, orig_v, tolerance, strict_signbits=True)
            _check_mutated(view, ref_v, orig_v)
            if abs(float(view.item()) - expected_value) > tolerance["atol"] + tolerance["rtol"] * abs(expected_value):
                raise AssertionError(f"0-d view xlogy(2,2) = {view.item()}, expected {expected_value}")
        add("empty_and_scalar", True, dtypes=3, empty_shapes=list(empty_shapes), scalar_views=True)
    except Exception as exc:  # noqa: BLE001
        add("empty_and_scalar", False, f"{type(exc).__name__}: {exc}")

    # 6. storage offsets / non-16-byte-aligned offsets across dtypes
    try:
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            cpu_a = torch.randn((1024,), generator=torch.Generator().manual_seed(7400)).abs().add_(0.05).to(dtype)
            cpu_b = torch.randn((1024,), generator=torch.Generator().manual_seed(7401)).abs().add_(0.05).to(dtype)
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 16,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset:offset + 1024]
                x.copy_(cpu_a.to(DEVICE))
                b_base = torch.full((1024 + 16,), 37.0, dtype=dtype, device=DEVICE)
                b = b_base[offset:offset + 1024]
                b.copy_(cpu_b.to(DEVICE))
                _run_offset_subcase(
                    reference, candidate, base, x, b_base, b, offset, dtype_name,
                    f"{dtype_name}/offset-{offset}",
                )
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_positive(dtype, (6, 31), 7410))
            b2 = _make_positive(dtype, (6, 31), 7411)
            _run_inplace_subcase(
                reference, candidate, view, b2, dtype_name,
                expect_guards=True, label=f"{dtype_name}/offset2d",
            )
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 1024:2]
            view3.copy_(_make_positive(dtype, (1024,), 7420))
            b3 = _make_positive(dtype, (1024,), 7421)
            _run_inplace_subcase(
                reference, candidate, view3, b3, dtype_name,
                expect_guards=True, label=f"{dtype_name}/offset-stride2",
            )
        add("storage_offset_and_alignment", True, dtypes=3,
            offsets=list(ALIGNMENT_OFFSETS), offset_2d=True, unaligned_strided=True)
    except Exception as exc:  # noqa: BLE001
        add("storage_offset_and_alignment", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default stream is honoured
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        stream_id = int(stream.cuda_stream)
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            tolerance = _tolerance_for_dtype(dtype_name)
            with torch.cuda.stream(stream):
                x = _make_positive(dtype, (8, 17), 7500)
                ref_x = _make_positive(dtype, (8, 17), 7500)
                b = _make_positive(dtype, (8, 17), 7501)
                orig = x.clone()
                orig_b = b.clone()
                meta_before = _meta(x)
                reference.run(ref_x, b.clone())
                out = candidate(x, b)
                # Queued on the caller stream; sync only that stream below.
                cand_snap = x.clone()
                ref_snap = ref_x.clone()
            stream.synchronize()
            _check_alias(out, x)
            _check_meta_unchanged(x, meta_before)
            if not torch.equal(_bits_of(b), _bits_of(orig_b)):
                raise AssertionError("B operand was modified on the non-default stream")
            _check_inplace_values(cand_snap, ref_snap, orig, tolerance, strict_signbits=True)
            _check_mutated(cand_snap, ref_snap, orig)
        add("non_default_stream", True, dtypes=3, stream_id=stream_id)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. baselines pass the official cases; FlagGems unsupported set is declared
    try:
        stats = _baseline_sanity_stats(baseline, baseline_rows, cases)
        add("baseline_sanity", True, **stats,
            note="native passes all official cases; FlagGems passes every supported official case and its observed unsupported set (explicit contiguity rejection) equals baseline.FLAG_GEMS_UNSUPPORTED_CASES")
    except Exception as exc:  # noqa: BLE001
        add("baseline_sanity", False, f"{type(exc).__name__}: {exc}")

    return rows


# ----------------------------------------------------------------- timing
def timing_iters(numel):
    for limit, iters in TIMING_ITERS_BY_NUMEL:
        if numel <= limit:
            return iters
    return TIMING_ITERS_LARGE


def batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def bench_pool(fns, labels, iters, resets=None, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    """Interleaved full-call timing; odd trials run in reverse order.

    ``special_xlogy_`` is in-place and non-idempotent (repeated application
    multiplies A by ``log(B)`` every call), so each entry's mutable A is
    restored from a pristine copy before every warmup round and trial (outside
    the timed region).  This matches the probe protocol and keeps every trial
    starting from the same input distribution; without it A degenerates to
    zeros/infinities within the first few dozen calls.
    """
    if resets is None:
        resets = [None] * len(fns)
    for _ in range(warmup):
        for fn, reset in zip(fns, resets):
            if reset is not None:
                reset()
            fn()
    torch.cuda.synchronize()
    samples = {label: [] for label in labels}
    for trial in range(trials):
        order = list(range(len(fns)))
        if trial % 2:
            order.reverse()
        for index in order:
            reset = resets[index]
            if reset is not None:
                reset()
            samples[labels[index]].append(batch_ms(fns[index], iters))
    medians = {label: statistics.median(values) for label, values in samples.items()}
    return medians, samples


def _baseline_summary(baseline, baseline_rows, cases, identity):
    native_rows = baseline_rows.get("native", [])
    flag_rows = baseline_rows.get("flag_gems", [])
    native_passed = sum(1 for row in native_rows if row["passed"] and not row.get("unsupported"))
    native_unsupported = sum(1 for row in native_rows if row.get("unsupported"))
    flag_supported = [row for row in flag_rows if not row.get("unsupported")]
    flag_unsupported = [row for row in flag_rows if row.get("unsupported")]
    flag_passed = sum(1 for row in flag_supported if row["passed"])
    return {
        **identity,
        "passed": native_passed + flag_passed,
        "total": len(cases) + len(flag_supported),
        "native": {
            "label": str(getattr(baseline, "NATIVE_LABEL", "native torch Tensor.xlogy_")),
            "passed": native_passed,
            "total": len(cases),
            "unsupported": native_unsupported,
        },
        "flag_gems": {
            "label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems 5.4.0 special_xlogy_")),
            "passed": flag_passed,
            "total": len(flag_supported),
            "official_total": len(cases),
            "unsupported": len(flag_unsupported),
            "unsupported_cases": sorted(row.get("case_id") for row in flag_unsupported),
            "declared_unsupported_cases": sorted(_declared_unsupported(baseline)),
            "unsupported_reason": str(getattr(baseline, "FLAG_GEMS_UNSUPPORTED_REASON", "") or ""),
        },
    }


def _collect_failures(official, supplementary, contract, baseline_rows):
    failures = [row for row in official + supplementary if not row["passed"]]
    failures += [row for row in contract if not row["passed"]]
    for member in ("native", "flag_gems"):
        failures += [
            dict(row, suite=f"baseline_{member}")
            for row in baseline_rows.get(member, [])
            if not row["passed"]
        ]
    return failures


def _summaries(cases, official, supplementary, contract, baseline_rows, baseline):
    identity = baseline_identity(baseline)
    breakdown = {
        "official_mirror": sum(1 for row in supplementary if row.get("check") == "official_mirror"),
        "fresh_stream": sum(1 for row in supplementary if row.get("check") == "fresh_input_and_stream"),
        "additional": sum(
            1 for row in supplementary
            if row.get("check") not in ("official_mirror", "fresh_input_and_stream")
        ),
    }
    return {
        "official": {"passed": sum(1 for row in official if row["passed"]), "total": len(cases)},
        "supplementary": {
            "passed": sum(1 for row in supplementary if row["passed"]),
            "total": len(supplementary),
            **breakdown,
        },
        "contract_checks": {"passed": sum(1 for row in contract if row["passed"]), "total": len(contract)},
        "baseline": _baseline_summary(baseline, baseline_rows, cases, identity),
    }


def _checks_block(result, cases):
    baseline = result["baseline"]
    return {
        "official": {
            "status": "passed" if result["official"]["passed"] == len(cases) else "failed",
            "passed": result["official"]["passed"],
            "total": len(cases),
        },
        "supplementary": {
            "status": "passed" if result["supplementary"]["passed"] == result["supplementary"]["total"] else "failed",
            "passed": result["supplementary"]["passed"],
            "total": result["supplementary"]["total"],
        },
        "contract": {
            "status": "passed" if result["contract_checks"]["passed"] == result["contract_checks"]["total"] else "failed",
            "passed": result["contract_checks"]["passed"],
            "total": result["contract_checks"]["total"],
        },
        "baseline_native": {
            "status": "passed" if baseline["native"]["passed"] == baseline["native"]["total"] else "failed",
            "passed": baseline["native"]["passed"],
            "total": baseline["native"]["total"],
        },
        "baseline_flag_gems": {
            "status": "passed" if baseline["flag_gems"]["passed"] == baseline["flag_gems"]["total"] else "failed",
            "passed": baseline["flag_gems"]["passed"],
            "total": baseline["flag_gems"]["total"],
            "official_total": len(cases),
            "unsupported": baseline["flag_gems"]["unsupported"],
            "unsupported_cases": baseline["flag_gems"]["unsupported_cases"],
            "unsupported_reason": baseline["flag_gems"]["unsupported_reason"],
        },
    }


def _initial_result(mode, cases, identity, baseline, source_path):
    result = {
        "mode": mode,
        "status": "failed",
        "passed": 0,
        "total": len(cases) + SUPPLEMENTARY + CONTRACT,
        "cases": [],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
                          "fresh_stream": FRESH_STREAM, "additional": ADDITIONAL},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {**identity, "passed": 0, "total": 2 * len(cases),
                     "native": {"label": str(getattr(baseline, "NATIVE_LABEL", "native")), "passed": 0, "total": len(cases)},
                     "flag_gems": {"label": str(getattr(baseline, "FLAG_GEMS_LABEL", "flag_gems")), "passed": 0, "total": len(cases)}},
        "source_sha256": sha256_file(source_path),
        "failed_cases": [],
        **device_info(),
    }
    if mode == "evaluate":
        result.update({
            "full_passed": False,
            "score": 0.0,
            "raw_score": 0.0,
            "timed_cases": 0,
        })
    return result


def _run_correctness(reference, baseline, candidate, cases, timing_cases):
    baseline_rows = {
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native",
                              strict_signbits=False) for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems",
                                 strict_signbits=False, allow_unsupported=True) for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    return baseline_rows, official, supplementary, contract


def run_preflight(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    result = _initial_result("preflight", cases, identity, baseline, source_path)
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "preflight.json", result)
        print("[preflight] candidate load failed: " + result["error"])
        return 1
    # Candidate import may have loaded triton; refresh runtime versions.
    result.update(device_info())

    baseline_rows, official, supplementary, contract = _run_correctness(
        reference, baseline, candidate, cases, timing_cases
    )
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    result["cases"] = official
    result["contract_rows"] = contract
    result["failed_cases"] = failures
    result["status"] = "passed" if not failures else "failed"
    if failures:
        result["error"] = "correctness or contract check failed"
        result["reason"] = "task preflight: correctness/contract failure"
    result["checks"] = _checks_block(result, cases)
    write_json(Path(args.output) / "preflight.json", result)
    print(
        f"[preflight] SUMMARY status={result['status']} passed={result['passed']}/{result['total']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"contract={result['contract_checks']['passed']}/{result['contract_checks']['total']} "
        f"baseline={result['baseline']['passed']}/{result['baseline']['total']}"
    )
    if failures:
        print(f"[preflight] FAILURES: {json.dumps(failures)[:1500]}")
    return 0 if result["status"] == "passed" else 1


def run_evaluate(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    result = _initial_result("evaluate", cases, identity, baseline, source_path)
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "result.json", result)
        print("[evaluate] candidate load failed: " + result["error"])
        return 1
    # Candidate import may have loaded triton; refresh runtime versions.
    result.update(device_info())

    baseline_rows, official, supplementary, contract = _run_correctness(
        reference, baseline, candidate, cases, timing_cases
    )
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["cases"] = official
    result["supplementary_cases"] = supplementary
    result["contract_rows"] = contract
    result["failed_cases"] = failures
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    if failures:
        result["error"] = "correctness or contract check failed"
        result["reason"] = "task evaluator: correctness/contract failure"
        write_json(Path(args.output) / "result.json", result)
        print(f"[evaluate] correctness failed: {json.dumps(failures)[:1500]}")
        return 1

    control = getattr(baseline, "native_aten_run", None)
    controls = [("candidate", candidate), ("native", baseline.native_run),
                ("flag_gems", baseline.flag_gems_run)]
    if callable(control):
        controls.append(("native_aten", control))

    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
        # Reference expectation from a dedicated fresh input.
        ref_in = make_inputs(reference, case)
        ref_out = reference.run(ref_in["A"], ref_in["B"])
        torch.cuda.synchronize()
        # Validate candidate, both baselines and the optional control on fresh inputs.
        for label, fn in controls:
            try:
                probe_in = make_inputs(reference, case)
                probe_A, probe_B = probe_in["A"], probe_in["B"]
                orig = probe_A.clone()
                orig_b = probe_B.clone()
                meta_before = _meta(probe_A)
                out = fn(probe_A, probe_B)
                torch.cuda.synchronize()
                _check_alias(out, probe_A)
                _check_meta_unchanged(probe_A, meta_before)
                if not torch.equal(_bits_of(probe_B), _bits_of(orig_b)):
                    raise AssertionError("B operand was modified")
                _check_inplace_values(probe_A, ref_out, orig, tolerance, strict_signbits=(label == "candidate"))
                _check_mutated(probe_A, ref_out, orig)
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                result["reason"] = "task evaluator: timed-input validation failure"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        # Independent mutable tensor pairs per implementation: an error in one
        # impl must never contaminate the data another impl is timed on.
        inputs = {label: make_inputs(reference, case) for label, _fn in controls}
        pristine = {label: inputs[label]["A"].clone() for label, _fn in controls}
        numel = int(inputs["candidate"]["A"].numel())
        iters = timing_iters(numel)

        def mk(label, fn):
            def call():
                return fn(inputs[label]["A"], inputs[label]["B"])
            return call

        def mk_reset(label):
            def reset():
                inputs[label]["A"].copy_(pristine[label])
            return reset

        pool_fns = [
            mk("candidate", candidate),
            mk("native", baseline.native_run),
            mk("flag_gems", baseline.flag_gems_run),
        ]
        pool_labels = ["candidate", "native", "flag_gems"]
        pool_resets = [
            mk_reset("candidate"),
            mk_reset("native"),
            mk_reset("flag_gems"),
        ]
        if callable(control):
            pool_fns.append(mk("native_aten", control))
            pool_labels.append("native_aten")
            pool_resets.append(mk_reset("native_aten"))
        medians, samples = bench_pool(pool_fns, pool_labels, iters, resets=pool_resets)
        cand_ms = medians["candidate"]
        native_ms = medians["native"]
        flag_gems_ms = medians["flag_gems"]
        baseline_ms = min(native_ms, flag_gems_ms)
        ratio = baseline_ms / cand_ms if cand_ms > 0 else 0.0
        row = {
            "name": case.get("name"),
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
            "numel": numel,
            "iters": iters,
            "tolerance": tolerance,
            "baseline_ms": round(baseline_ms, 6),
            "candidate_ms": round(cand_ms, 6),
            "speedup": round(ratio, 4),
            "native_ms": round(native_ms, 6),
            "native_speedup": round(native_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "flag_gems_ms": round(flag_gems_ms, 6),
            "flag_gems_speedup": round(flag_gems_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "baseline_source": "native" if native_ms <= flag_gems_ms else "flag_gems",
            "samples": {
                "candidate_ms": [round(v, 6) for v in samples["candidate"]],
                "native_ms": [round(v, 6) for v in samples["native"]],
                "flag_gems_ms": [round(v, 6) for v in samples["flag_gems"]],
            },
            "_ratio": ratio,
            "_native_ratio": native_ms / cand_ms if cand_ms > 0 else 0.0,
            "_flag_gems_ratio": flag_gems_ms / cand_ms if cand_ms > 0 else 0.0,
        }
        if callable(control):
            native_aten_ms = medians.get("native_aten")
            if native_aten_ms is not None:
                row["native_aten_ms"] = round(native_aten_ms, 6)
                row["native_aten_speedup"] = round(native_aten_ms / cand_ms if cand_ms > 0 else 0.0, 4)
                row["samples"]["native_aten_ms"] = [round(v, 6) for v in samples["native_aten"]]
                row["_native_aten_ratio"] = native_aten_ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append(row)
        print(
            f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} shape={spec.get('shape')} numel={numel} "
            f"iters={iters} native={native_ms:.4f}ms flag_gems={flag_gems_ms:.4f}ms cand={cand_ms:.4f}ms "
            f"speedup={ratio:.3f}"
            + (f" native_aten={medians['native_aten']:.4f}ms" if "native_aten" in medians else "")
        )

    ratios = [row.pop("_ratio") for row in per_case]
    native_ratios = [row.pop("_native_ratio") for row in per_case]
    flag_gems_ratios = [row.pop("_flag_gems_ratio") for row in per_case]
    native_aten_ratios = [row.pop("_native_aten_ratio") for row in per_case if "_native_aten_ratio" in row]
    raw_score = _geomean(ratios)
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["timing_protocol"] = {
        "warmup_rounds": TIMING_WARMUP,
        "trials": TIMING_TRIALS,
        "iters_by_numel": [list(x) for x in TIMING_ITERS_BY_NUMEL],
        "large_iters": TIMING_ITERS_LARGE,
        "timing": "torch.cuda.Event around a batch of iters calls, divided by iters; median of 11 trials; odd trials reversed",
        "inplace_reset": "mutable A restored from a pristine copy before each warmup round and each trial (outside the timed region)",
        "note": "special_xlogy_ is in-place and non-idempotent; without a reset A degenerates to zeros/infinities after a few dozen calls",
    }
    result["raw_score"] = round(raw_score, 6)
    result["score"] = round(raw_score, 4)
    result["native_geo_mean"] = round(_geomean(native_ratios), 4)
    result["flag_gems_geo_mean"] = round(_geomean(flag_gems_ratios), 4)
    if native_aten_ratios:
        result["native_aten_geo_mean"] = round(_geomean(native_aten_ratios), 4)
    result["min_speedup"] = round(min(ratios), 4) if ratios else 0.0
    checks = _checks_block(result, cases)
    checks["task_evaluate"] = {"status": "passed"}
    result["checks"] = checks
    result["status"] = "passed"
    result["full_passed"] = True
    write_json(Path(args.output) / "result.json", result)
    print(
        f"[evaluate] SUMMARY status=passed score={result['score']} raw_score={result['raw_score']} "
        f"native_geo={result['native_geo_mean']} flag_gems_geo={result['flag_gems_geo_mean']} "
        f"timed_cases={result['timed_cases']}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="special_xlogy_ trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("HIP/ROCm (torch.cuda) device is required for special_xlogy_ task evaluation")
        torch.cuda.set_device(DEVICE_INDEX)
        if args.mode == "preflight":
            return run_preflight(args)
        return run_evaluate(args)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        payload = {
            "mode": args.mode,
            "status": "failed",
            "passed": 0,
            "full_passed": False,
            "score": 0.0,
            "raw_score": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "failed_cases": [{"case_id": None, "suite": args.mode, "error": f"{type(exc).__name__}: {exc}"}],
            "source_sha256": sha256_file(Path(args.source).resolve()) if Path(args.source).is_file() else "",
        }
        name = "preflight.json" if args.mode == "preflight" else "result.json"
        write_json(Path(args.output) / name, payload)
        return 1


if __name__ == "__main__":
    sys.exit(main())
