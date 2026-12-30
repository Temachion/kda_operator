#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``negative_`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract (copied from the frozen delivered ``operators/negative_``):
  * API: ``run(A) -> out`` is **in-place**: it negates every logical element of
    ``A`` and returns a tensor aliasing ``A`` (the same data pointer / mutated
    input; PyTorch returns ``A`` itself).  It must not allocate a new tensor and
    must not change shape / dtype / device / strides / storage_offset of ``A``.
  * Semantics: exact IEEE sign-bit flip.  ``+0.0 <-> -0.0``, ``+inf <-> -inf``;
    non-NaN values are the exact negation of the input; NaN positions stay NaN.
    NaN *sign bits* are intentionally NOT compared with the native reference
    (torch 2.9.0's bf16 ``aten.neg_`` does not flip the NaN sign bit while
    fp16/fp32 do); the contract only requires NaN positions to remain NaN.
  * Non-contiguous views (``base[..., 0]``, transpose/permute, gappy slices,
    offset slices) only touch logical elements: the storage gaps between them
    are sentinel-filled and must stay bit-identical.  Empty tensors are a no-op
    that still returns ``A``; 0-d scalars are supported; any storage_offset
    (including non-16-byte-aligned offsets) is supported; the current stream
    (including a non-default caller stream) must be honoured.
  * Correctness oracle: ``reference.py`` (the delivered oracle's input
    generation + ``torch.ops.aten.neg_`` on the target).  Official cases use
    the frozen per-case tolerances; supplementary/contract checks additionally
    require exact non-NaN negation and exact sign bits for zeros/infinities.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    two pinned full-call in-place implementations:
      1. native torch ``Tensor.neg_()`` (the same entry as the delivered oracle;
         ATen native CUDA/HIP kernel, the high-performance vendor counterpart on
         this backend; cuDNN has no ``negative_``/``neg_`` API).  The slower
         OpOverload entry ``torch.ops.aten.neg_`` is timed only as a control and
         is not part of the pool, and
      2. FlagGems 5.4.0 ``flag_gems.ops.negative_.negative_`` (in-place
         ``neg_`` pointwise_dynamic kernel).
    The evaluator validates both baselines on every official correctness case
    (official contract tolerance level: ``assert_close`` + NaN/inf masks, alias,
    metadata, gap guards and in-place mutation; FlagGems 5.4.0 does not flip the
    sign bit of ``+0.0``, which is within the frozen tolerance but is reported
    and excluded from the baseline sanity gate), then for every timing case
    times candidate, native and FlagGems interleaved (plus the native_aten
    control) with the same event protocol on independent mutable tensors and
    uses ``baseline_ms = min(native_ms, flag_gems_ms)``; the score is the
    geometric mean of ``baseline_ms / candidate_ms`` over the 12 official
    timing cases.

The supplementary ledger mirrors the retained delivery evidence count (63 =
18 official-mirror + 18 fresh-stream + 27 additional checks).  Scores are
``dcu_negative__best_of_native_torch_flag_gems_5.4.0``-series only (Hygon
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
TOKENS = ("run", "negative_", "negative")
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
    module = load_module("negative_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(A)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "negative_")
    if operator != "negative_":
        raise RuntimeError(f"reference.py OPERATOR must be 'negative_', got {operator!r}")
    return module


def load_baseline():
    module = load_module("negative_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(A)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("negative_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(A)")
    return func


def baseline_identity(baseline):
    identity = {
        "kind": str(getattr(baseline, "BASELINE_KIND", "dcu_negative__best_of_native_torch_flag_gems_5.4.0")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native torch + FlagGems negative_ full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_negative__pytorch_v1")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native torch aten.neg_")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems negative_")),
    }
    control = getattr(baseline, "native_aten_run", None)
    if callable(control):
        identity["native_aten_label"] = str(
            getattr(baseline, "NATIVE_ATEN_LABEL", "control: torch.ops.aten.neg_ OpOverload entry")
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


def _make_base(dtype, shape, seed, device=DEVICE):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def make_input(reference, case):
    """Build the frozen-case input exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)["A"]


def storage_guards(inputs):
    """Sentinel-fill the storage gaps of small non-contiguous views.

    Mirrors the retained delivery checker: every storage position of a
    non-contiguous view that is *not* one of its logical elements is filled with
    a sentinel (37, or True for bool) and snapshotted bitwise.  The gaps must be
    untouched after an in-place call.
    """
    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.is_contiguous() or tensor.numel() > 65536:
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
    """``negative_`` must return a tensor aliasing the mutated input ``A``."""
    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if not (out is A or torch._C._is_alias_of(out, A)):
        raise AssertionError("negative_ must be in-place and return an alias of the input")
    if out.data_ptr() != A.data_ptr():
        raise AssertionError("returned alias does not point at the mutated input elements")
    if tuple(out.shape) != tuple(A.shape):
        raise AssertionError(f"returned alias shape mismatch: {tuple(out.shape)} != {tuple(A.shape)}")
    if out.dtype != A.dtype or out.device != A.device:
        raise AssertionError("returned alias dtype/device mismatch")


def _check_inplace_values(A, ref_values, orig, tolerance, strict_signbits=True):
    """Check the mutated input against reference values and the IEEE negation.

    ``orig`` is the logical snapshot of the input before the call.  NaN sign
    bits are excluded from the comparison with the native reference on purpose
    (torch bf16 ``aten.neg_`` does not flip them); NaN positions must stay NaN.

    With ``strict_signbits=True`` (all candidate checks) the sign bits of every
    non-NaN element -- signed zeros and signed infinities included -- must be
    the exact flip of the input.  With ``strict_signbits=False`` (used only for
    the baseline sanity rows) signed-zero sign bits are not required to match
    the native reference, because the pinned FlagGems 5.4.0 baseline's ``-x``
    kernel returns ``+0.0`` for both zeros (within the frozen official contract
    tolerance); non-zero elements must still be exact negations.
    """
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = A.reshape(-1)
    r = ref_values.reshape(-1)
    o = orig.reshape(-1)
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    if not torch.equal(torch.isnan(a), torch.isnan(r)):
        raise AssertionError("NaN mask mismatch against the reference")
    if not torch.equal(torch.isinf(a), torch.isinf(r)):
        raise AssertionError("infinity mask mismatch against the reference")
    inf_ref = torch.isinf(r)
    if bool(inf_ref.any().item()):
        if not torch.equal(_signbit(a[inf_ref]), _signbit(r[inf_ref])):
            raise AssertionError("signed-infinity mismatch against the reference")
    if strict_signbits:
        zero_ref = r == 0
        if bool(zero_ref.any().item()):
            if not torch.equal(_signbit(a[zero_ref]), _signbit(r[zero_ref])):
                raise AssertionError("signed-zero mismatch against the reference")
    nonnan_orig = ~torch.isnan(o)
    if bool(nonnan_orig.any().item()):
        # Every non-NaN element must be the exact IEEE negation of the original
        # input (including the sign flip of zeros and infinities); this also
        # proves the input storage was actually modified in place.
        if not torch.equal(a[nonnan_orig], -o[nonnan_orig]):
            raise AssertionError("non-NaN values are not the exact negation of the input")
        if strict_signbits:
            if not torch.equal(_signbit(a[nonnan_orig]), ~_signbit(o[nonnan_orig])):
                raise AssertionError("sign bits of non-NaN elements did not flip")
        else:
            nonzero_orig = nonnan_orig & (o != 0)
            if bool(nonzero_orig.any().item()):
                if not torch.equal(_signbit(a[nonzero_orig]), ~_signbit(o[nonzero_orig])):
                    raise AssertionError("sign bits of non-zero elements did not flip")


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate", strict_signbits=True):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    try:
        ref_in = make_input(reference, case)
        cand_in = make_input(reference, case)
        orig = cand_in.clone()
        meta_before = _meta(cand_in)
        guards = storage_guards({"A": cand_in})
        ref_out = reference.run(ref_in)
        torch.cuda.synchronize()
        if not (ref_out is ref_in or torch._C._is_alias_of(ref_out, ref_in)):
            raise AssertionError("reference oracle did not return an alias of its input")
        out = fn(cand_in)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out, cand_in)
        _check_meta_unchanged(cand_in, meta_before)
        _check_inplace_values(cand_in, ref_in, orig, tolerance, strict_signbits=strict_signbits)
        # ``negative_`` must not be a no-op: the input storage has to change.
        if cand_in.numel() > 0 and torch.equal(_bits_of(cand_in), _bits_of(orig)):
            raise AssertionError("input storage was not modified in place (no-op)")
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["returned_identity"] = bool(out is cand_in)
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _exact_tolerance():
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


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
                    ref_in = make_input(reference, fresh)
                    cand_in = make_input(reference, fresh)
                    orig = cand_in.clone()
                    meta_before = _meta(cand_in)
                    guards = storage_guards({"A": cand_in})
                    reference.run(ref_in)
                    out = candidate(cand_in)
                    # Snapshots are queued on the caller stream: if the candidate
                    # launched elsewhere the ordering is not repaired by a global sync.
                    cand_snap = cand_in.clone()
                    ref_snap = ref_in.clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, cand_in)
                _check_meta_unchanged(cand_in, meta_before)
                _check_inplace_values(cand_snap, ref_snap, orig, tolerance)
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


def run_additional(reference, candidate, cases):
    """27 additional checks: 3 dtypes x 9 kinds (layout, alignment, signed zero)."""
    rows = []
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        tolerance = _tolerance_for(cases, dtype_name)
        makers = _additional_makers(dtype)
        # Rebuild ``original`` per case so every view has its own storage.
        for kind in ADDITIONAL_LAYOUT_KINDS:
            row = {
                "case_id": f"additional-torch.{dtype_name}-{kind}",
                "suite": "supplementary",
                "check": "independent_layout_semantics",
            }
            try:
                original = _make_base(dtype, (9, 13), 91731)
                x = makers[kind](original)
                orig = x.clone()
                meta_before = _meta(x)
                guards = storage_guards({"A": x})
                ref_x = x.clone()
                reference.run(ref_x)
                out = candidate(x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                _check_inplace_values(x, ref_x, orig, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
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
            cpu = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).to(dtype=dtype)
            base = torch.full((1024 + 8,), 37.0, dtype=dtype, device=DEVICE)
            for offset in ALIGNMENT_OFFSETS:
                base.fill_(37.0)
                x = base[offset:offset + 1024]
                x.copy_(cpu)
                orig = x.clone()
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref_x = x.clone()
                reference.run(ref_x)
                out = candidate(x)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
                _check_inplace_values(x, ref_x, orig, tolerance)
            row.update(passed=True, offset_sequence=list(ALIGNMENT_OFFSETS), elements=1024)
        except Exception as exc:  # noqa: BLE001
            row["passed"] = False
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

        row = {
            "case_id": f"additional-torch.{dtype_name}-signed-zero",
            "suite": "supplementary",
            "check": "signed_zero_and_extremes",
        }
        try:
            values = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), 1.0, -1.0]
            cpu = torch.tensor(values, dtype=dtype)
            x = cpu.to(DEVICE)
            ref_x = cpu.to(DEVICE)
            reference.run(ref_x)
            out = candidate(x)
            torch.cuda.synchronize()
            _check_alias(out, x)
            a = x.reshape(-1)
            r = ref_x.reshape(-1)
            # NaN sign is not compared with the native target reference.
            torch.testing.assert_close(a, r, atol=0.0, rtol=0.0, equal_nan=True)
            if not torch.equal(torch.isnan(a), torch.isnan(r)):
                raise AssertionError("NaN mask mismatch in signed-zero check")
            if not torch.equal(torch.isinf(a), torch.isinf(r)):
                raise AssertionError("infinity mask mismatch in signed-zero check")
            zero_mask = r == 0
            candidate_zero_signbits = _signbit(a[zero_mask]).tolist()
            target_zero_signbits = _signbit(r[zero_mask]).tolist()
            cpu_zero_signbits = _signbit((-cpu)[zero_mask.cpu()]).tolist()
            if candidate_zero_signbits != [True, False]:
                raise AssertionError(f"negation of [+0, -0] must be [-0, +0], got signbits {candidate_zero_signbits}")
            if candidate_zero_signbits != target_zero_signbits or target_zero_signbits != cpu_zero_signbits:
                raise AssertionError("signed-zero signbits disagree with the target/CPU IEEE reference")
            inf_mask = torch.isinf(r)
            candidate_inf_signbits = _signbit(a[inf_mask]).tolist()
            if candidate_inf_signbits != [True, False]:
                raise AssertionError(f"negation of [+inf, -inf] must be [-inf, +inf], got signbits {candidate_inf_signbits}")
            if a[5].item() != -1.0 or a[6].item() != 1.0:
                raise AssertionError("negation of [-1, 1] is not [1, -1]")
            if not bool(torch.isnan(a[2]).item()):
                raise AssertionError("NaN input no longer NaN after negative_")
            row.update(
                passed=True,
                target_reference="target PyTorch oracle (torch.ops.aten.neg_)",
                candidate_zero_signbits=candidate_zero_signbits,
                target_zero_signbits=target_zero_signbits,
                cpu_ieee_zero_signbits=cpu_zero_signbits,
                candidate_nan_signbit=bool(_signbit(a[2:3]).item()),
                nan_signbit_excluded_from_reference_match=True,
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
def _check_contract_rows(reference, candidate, baseline, baseline_rows, cases):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. in-place alias, metadata preservation, input mutation
    try:
        for dtype in DTYPES:
            layouts = {
                "contiguous": _make_base(dtype, (7, 9), 7102),
                "transpose": _make_base(dtype, (6, 8), 7103).t(),
            }
            base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (6, 7), 7101)
            layouts["strided"] = base[..., 0]
            for layout, x in layouts.items():
                orig = x.clone()
                meta_before = _meta(x)
                guards = storage_guards({"A": x})
                out = candidate(x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                _check_inplace_values(x, -orig, orig, _exact_tolerance())
                if not torch.equal(_signbit(x), ~_signbit(orig)):
                    raise AssertionError(f"sign bits did not flip for {layout}")
                if torch.equal(_bits_of(x), _bits_of(orig)):
                    raise AssertionError(f"input storage was not modified in place for {layout}")
                if not bool(out is x or torch._C._is_alias_of(out, x)):
                    raise AssertionError("returned tensor is not an alias")
        add("inplace_alias_and_input_mutation", True, dtypes=3, layouts=3,
            note="returns an alias of A (identity accepted or equivalent alias view); metadata and gaps unchanged")
    except Exception as exc:  # noqa: BLE001
        add("inplace_alias_and_input_mutation", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching (negating twice restores the input)
    try:
        x = _make_base(torch.float32, (17, 33), 7200)
        orig = x.clone()
        ptr = x.data_ptr()
        out1 = candidate(x)
        torch.cuda.synchronize()
        _check_alias(out1, x)
        if x.data_ptr() != ptr:
            raise AssertionError("input data pointer changed across calls")
        torch.testing.assert_close(x, -orig, atol=0.0, rtol=0.0, equal_nan=True)
        out2 = candidate(x)
        torch.cuda.synchronize()
        _check_alias(out2, x)
        torch.testing.assert_close(x, orig, atol=0.0, rtol=0.0, equal_nan=True)
        # Interleaved calls on different tensors with the same shape/seed-free data
        # must not reuse stale pointers or stale values.
        a = _make_base(torch.float32, (17, 33), 7201)
        b = _make_base(torch.float32, (17, 33), 7202)
        a0, b0 = a.clone(), b.clone()
        out_a = candidate(a)
        out_b = candidate(b)
        torch.cuda.synchronize()
        _check_alias(out_a, a)
        _check_alias(out_b, b)
        torch.testing.assert_close(a, -a0, atol=0.0, rtol=0.0, equal_nan=True)
        torch.testing.assert_close(b, -b0, atol=0.0, rtol=0.0, equal_nan=True)
        if a.data_ptr() == b.data_ptr():
            raise AssertionError("test tensors unexpectedly share a pointer")
        out_a2 = candidate(a)
        torch.cuda.synchronize()
        _check_alias(out_a2, a)
        torch.testing.assert_close(a, a0, atol=0.0, rtol=0.0, equal_nan=True)
        torch.testing.assert_close(b, -b0, atol=0.0, rtol=0.0, equal_nan=True)
        # Repeated in-place calls on a strided view must also restore it and keep gaps.
        base = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base[..., 0] = _make_base(torch.float32, (8, 9), 7203)
        view = base[..., 0]
        view0 = view.clone()
        guards = storage_guards({"A": view})
        out_v1 = candidate(view)
        out_v2 = candidate(view)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out_v1, view)
        _check_alias(out_v2, view)
        torch.testing.assert_close(view, view0, atol=0.0, rtol=0.0, equal_nan=True)
        add("repeated_calls_no_cache", True, calls_per_tensor=2, distinct_tensors=3)
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are written
    try:
        subcases = 0
        for dtype in DTYPES:
            # (a) interleaved last-dim gap: base[..., 0]
            base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (5, 7), 7300)
            view = base[..., 0]
            orig = view.clone()
            guards = storage_guards({"A": view})
            out = candidate(view)
            torch.cuda.synchronize()
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _gap_unchanged(guards)
            _check_alias(out, view)
            _check_inplace_values(view, -orig, orig, _exact_tolerance())
            subcases += 1
            # (b) strided 1-D view: base[1::2]
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7301))
            orig1 = view1.clone()
            guards1 = storage_guards({"A": view1})
            out = candidate(view1)
            torch.cuda.synchronize()
            if not guards1:
                raise AssertionError("expected storage guards for base[1::2]")
            _gap_unchanged(guards1)
            _check_alias(out, view1)
            _check_inplace_values(view1, -orig1, orig1, _exact_tolerance())
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7302)
            view2 = base2[1:8:2, 2:10:2]
            orig2 = view2.clone()
            guards2 = storage_guards({"A": view2})
            out = candidate(view2)
            torch.cuda.synchronize()
            if not guards2:
                raise AssertionError("expected storage guards for slice2d")
            _gap_unchanged(guards2)
            _check_alias(out, view2)
            _check_inplace_values(view2, -orig2, orig2, _exact_tolerance())
            subcases += 1
            # (d) dense transpose: no gap, every logical element must be covered
            transposed = _make_base(dtype, (6, 8), 7303).t()
            orig_t = transposed.clone()
            guards_t = storage_guards({"A": transposed})
            out = candidate(transposed)
            torch.cuda.synchronize()
            _gap_unchanged(guards_t)
            _check_alias(out, transposed)
            _check_inplace_values(transposed, -orig_t, orig_t, _exact_tolerance())
            subcases += 1
            # (e) unaligned storage_offset + stride 2: only the logical positions change
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 256:2]
            view3.copy_(_make_base(dtype, (256,), 7304))
            orig3 = view3.clone()
            guards3 = storage_guards({"A": view3})
            out = candidate(view3)
            torch.cuda.synchronize()
            if not guards3:
                raise AssertionError("expected storage guards for offset+stride view")
            _gap_unchanged(guards3)
            _check_alias(out, view3)
            _check_inplace_values(view3, -orig3, orig3, _exact_tolerance())
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (+-0, +-inf, NaN, +-1) and exact sign bits
    try:
        values = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0]
        for dtype in DTYPES:
            cpu = torch.tensor(values, dtype=dtype)
            x = cpu.to(DEVICE)
            ref_x = cpu.to(DEVICE)
            reference.run(ref_x)
            out = candidate(x)
            torch.cuda.synchronize()
            _check_alias(out, x)
            a = x.reshape(-1)
            r = ref_x.reshape(-1)
            # NaN sign is intentionally excluded from the native-reference match:
            # torch bf16 aten.neg_ keeps the NaN sign bit, fp16/fp32 flip it.
            torch.testing.assert_close(a, r, atol=0.0, rtol=0.0, equal_nan=True)
            if not torch.equal(torch.isnan(a), torch.isnan(r)):
                raise AssertionError("NaN mask mismatch in special values")
            if not torch.equal(torch.isinf(a), torch.isinf(r)):
                raise AssertionError("infinity mask mismatch in special values")
            zero_mask = r == 0
            if _signbit(a[zero_mask]).tolist() != [True, False]:
                raise AssertionError("negation of [+0, -0] must have signbits [True, False]")
            if not torch.equal(_signbit(a[zero_mask]), _signbit(r[zero_mask])):
                raise AssertionError("signed-zero signbits differ from the target reference")
            inf_mask = torch.isinf(r)
            if _signbit(a[inf_mask]).tolist() != [True, False]:
                raise AssertionError("negation of [+inf, -inf] must have signbits [True, False]")
            if not torch.equal(_signbit(a[inf_mask]), _signbit(r[inf_mask])):
                raise AssertionError("signed-infinity signbits differ from the target reference")
            if a[5].item() != 1.0 or a[6].item() != -1.0:
                raise AssertionError("negation of [-1, 1] is not [1, -1]")
            if not bool(torch.isnan(a[2]).item()):
                raise AssertionError("NaN input no longer NaN")
            # Same special values through a strided view with sentinel gap.
            base = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(cpu.to(DEVICE))
            orig = view.clone()
            guards = storage_guards({"A": view})
            ref_v = view.clone()
            reference.run(ref_v)
            out = candidate(view)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, view)
            _check_inplace_values(view, ref_v, orig, _exact_tolerance())
        add("special_values_and_signbits", True, dtypes=3,
            note="NaN sign bit is not compared with the native reference; NaN positions, signed zeros and signed infinities are checked")
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_signbits", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3))
        for dtype in DTYPES:
            for shape in empty_shapes:
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_before = _meta(x)
                out = candidate(x)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if x.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
            # 0-d contiguous scalar
            scalar = _make_base(dtype, (), 7300)
            orig = scalar.clone()
            meta_before = _meta(scalar)
            out = candidate(scalar)
            torch.cuda.synchronize()
            _check_alias(out, scalar)
            _check_meta_unchanged(scalar, meta_before)
            _check_inplace_values(scalar, -orig, orig, _exact_tolerance())
            # 0-d scalar view inside a larger storage: only the selected element changes
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = -2.5
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            view = base[3]
            meta_before = _meta(view)
            out = candidate(view)
            torch.cuda.synchronize()
            _check_alias(out, view)
            _check_meta_unchanged(view, meta_before)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view write escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view write escaped into following storage")
            if view.reshape(-1)[0].item() != 2.5:
                raise AssertionError(f"0-d view negation wrong: {view.item()}")
        add("empty_and_scalar", True, dtypes=3, empty_shapes=list(empty_shapes), scalar_views=True)
    except Exception as exc:  # noqa: BLE001
        add("empty_and_scalar", False, f"{type(exc).__name__}: {exc}")

    # 6. storage offsets / non-16-byte-aligned offsets across dtypes
    try:
        for dtype in DTYPES:
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 16,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset:offset + 1024]
                x.copy_(_make_base(dtype, (1024,), 7400 + offset))
                orig = x.clone()
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                out = candidate(x)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_inplace_values(x, -orig, orig, _exact_tolerance())
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            orig = view.clone()
            meta_before = _meta(view)
            guards = storage_guards({"A": view})
            out = candidate(view)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, view)
            _check_meta_unchanged(view, meta_before)
            _check_inplace_values(view, -orig, orig, _exact_tolerance())
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 1024:2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            orig = view3.clone()
            meta_before = _meta(view3)
            guards = storage_guards({"A": view3})
            out = candidate(view3)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_alias(out, view3)
            _check_meta_unchanged(view3, meta_before)
            _check_inplace_values(view3, -orig, orig, _exact_tolerance())
        add("storage_offset_and_alignment", True, dtypes=3,
            offsets=list(ALIGNMENT_OFFSETS), offset_2d=True, unaligned_strided=True)
    except Exception as exc:  # noqa: BLE001
        add("storage_offset_and_alignment", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default stream is honoured
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        stream_id = int(stream.cuda_stream)
        for dtype in DTYPES:
            with torch.cuda.stream(stream):
                x = _make_base(dtype, (8, 17), 7500)
                ref_x = _make_base(dtype, (8, 17), 7500)
                orig = x.clone()
                meta_before = _meta(x)
                reference.run(ref_x)
                out = candidate(x)
                # Queued on the caller stream; sync only that stream below.
                cand_snap = x.clone()
                ref_snap = ref_x.clone()
            stream.synchronize()
            _check_alias(out, x)
            _check_meta_unchanged(x, meta_before)
            _check_inplace_values(cand_snap, ref_snap, orig, _exact_tolerance())
        add("non_default_stream", True, dtypes=3, stream_id=stream_id)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. both baselines pass the official 18 cases with the same checks
    try:
        native_rows = baseline_rows.get("native", [])
        flag_gems_rows = baseline_rows.get("flag_gems", [])
        native_passed = sum(1 for row in native_rows if row["passed"])
        flag_gems_passed = sum(1 for row in flag_gems_rows if row["passed"])
        if native_passed != len(cases) or flag_gems_passed != len(cases):
            errors = [row for row in native_rows + flag_gems_rows if not row["passed"]]
            raise AssertionError(
                f"official cases: native {native_passed}/{len(cases)}, "
                f"flag_gems {flag_gems_passed}/{len(cases)}; first error: {errors[:2]}"
            )
        add("baseline_sanity", True, native_passed=native_passed, native_total=len(cases),
            flag_gems_passed=flag_gems_passed, flag_gems_total=len(cases))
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


def bench_pool(fns, labels, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    """3-way interleaved full-call timing; odd trials run in reverse order."""
    for _ in range(warmup):
        for fn in fns:
            fn()
    torch.cuda.synchronize()
    samples = {label: [] for label in labels}
    for trial in range(trials):
        order = list(range(len(fns)))
        if trial % 2:
            order.reverse()
        for index in order:
            samples[labels[index]].append(batch_ms(fns[index], iters))
    medians = {label: statistics.median(values) for label, values in samples.items()}
    return medians, samples


def _baseline_summary(baseline, baseline_rows, cases, identity):
    native_rows = baseline_rows.get("native", [])
    flag_gems_rows = baseline_rows.get("flag_gems", [])
    native_passed = sum(1 for row in native_rows if row["passed"])
    flag_gems_passed = sum(1 for row in flag_gems_rows if row["passed"])
    return {
        **identity,
        "passed": native_passed + flag_gems_passed,
        "total": 2 * len(cases),
        "native": {
            "label": str(getattr(baseline, "NATIVE_LABEL", "native torch aten.neg_")),
            "passed": native_passed,
            "total": len(cases),
        },
        "flag_gems": {
            "label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems negative_")),
            "passed": flag_gems_passed,
            "total": len(cases),
        },
    }


def _collect_failures(official, supplementary, contract, baseline_rows):
    failures = [row for row in official + supplementary if not row["passed"]]
    failures += [row for row in contract if not row["passed"]]
    failures += [dict(row, suite="baseline_native") for row in baseline_rows.get("native", []) if not row["passed"]]
    failures += [dict(row, suite="baseline_flag_gems") for row in baseline_rows.get("flag_gems", []) if not row["passed"]]
    return failures


def _summaries(cases, official, supplementary, contract, baseline_rows, baseline):
    identity = baseline_identity(baseline)
    breakdown = {
        "official_mirror": sum(1 for row in supplementary if row.get("check") == "official_mirror"),
        "fresh_stream": sum(1 for row in supplementary if row.get("check") == "fresh_input_and_stream"),
        "additional": sum(1 for row in supplementary if row.get("check") not in ("official_mirror", "fresh_input_and_stream")),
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


def run_preflight(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(cases) + SUPPLEMENTARY + CONTRACT,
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
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "preflight.json", result)
        print("[preflight] SUMMARY status=failed candidate load failed: " + result["error"])
        return 1

    baseline_rows = {
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native", strict_signbits=False) for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems", strict_signbits=False) for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["baseline"]["passed"] = result["baseline"]["native"]["passed"] + result["baseline"]["flag_gems"]["passed"]
    result["baseline"]["total"] = 2 * len(cases)
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    result["failed_cases"] = failures
    result["status"] = "passed" if not failures else "failed"
    result["checks"] = {
        "official": {"status": "passed" if result["official"]["passed"] == len(cases) else "failed",
                     "passed": result["official"]["passed"], "total": len(cases)},
        "supplementary": {"status": "passed" if result["supplementary"]["passed"] == len(supplementary) else "failed",
                          "passed": result["supplementary"]["passed"], "total": len(supplementary)},
        "contract": {"status": "passed" if result["contract_checks"]["passed"] == len(contract) else "failed",
                     "passed": result["contract_checks"]["passed"], "total": len(contract)},
        "baseline_native": {"status": "passed" if result["baseline"]["native"]["passed"] == len(cases) else "failed",
                            "passed": result["baseline"]["native"]["passed"], "total": len(cases)},
        "baseline_flag_gems": {"status": "passed" if result["baseline"]["flag_gems"]["passed"] == len(cases) else "failed",
                               "passed": result["baseline"]["flag_gems"]["passed"], "total": len(cases)},
    }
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
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "cases": [],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
                          "fresh_stream": FRESH_STREAM, "additional": ADDITIONAL},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {**identity, "passed": 0, "total": 2 * len(cases),
                     "native": {"label": str(getattr(baseline, "NATIVE_LABEL", "native")), "passed": 0, "total": len(cases)},
                     "flag_gems": {"label": str(getattr(baseline, "FLAG_GEMS_LABEL", "flag_gems")), "passed": 0, "total": len(cases)}},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "failed_cases": [],
        **device_info(),
    }
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        write_json(Path(args.output) / "result.json", result)
        print("[evaluate] candidate load failed: " + result["error"])
        return 1

    baseline_rows = {
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native", strict_signbits=False) for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems", strict_signbits=False) for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["baseline"]["passed"] = result["baseline"]["native"]["passed"] + result["baseline"]["flag_gems"]["passed"]
    result["baseline"]["total"] = 2 * len(cases)
    result["cases"] = official
    result["supplementary_cases"] = supplementary
    result["contract_rows"] = contract
    result["failed_cases"] = failures
    if failures:
        result["error"] = "correctness or contract check failed"
        result["reason"] = "task evaluator: correctness/contract failure"
        write_json(Path(args.output) / "result.json", result)
        print(f"[evaluate] correctness failed: {json.dumps(failures)[:1500]}")
        return 1

    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
        # Reference expectation from a dedicated fresh input.
        ref_in = make_input(reference, case)
        reference.run(ref_in)
        torch.cuda.synchronize()
        control = getattr(baseline, "native_aten_run", None)
        controls = [("candidate", candidate), ("native", baseline.native_run),
                    ("flag_gems", baseline.flag_gems_run)]
        if callable(control):
            controls.append(("native_aten_control", control))
        # Validate candidate, both baselines and the native_aten control on fresh
        # inputs before timing.
        for label, fn in controls:
            try:
                probe = make_input(reference, case)
                orig = probe.clone()
                meta_before = _meta(probe)
                out = fn(probe)
                torch.cuda.synchronize()
                _check_alias(out, probe)
                _check_meta_unchanged(probe, meta_before)
                _check_inplace_values(probe, ref_in, orig, tolerance,
                                      strict_signbits=label != "flag_gems")
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                result["reason"] = "task evaluator: timed-input validation failure"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        # Independent mutable tensors: an error in one impl must never
        # contaminate the data another impl is timed on.
        cand_tensor = make_input(reference, case)
        native_tensor = make_input(reference, case)
        flag_gems_tensor = make_input(reference, case)
        native_aten_tensor = make_input(reference, case) if callable(control) else None
        numel = int(cand_tensor.numel())
        iters = timing_iters(numel)

        def cand_fn(t=cand_tensor):
            return candidate(t)

        def native_fn(t=native_tensor):
            return baseline.native_run(t)

        def flag_gems_fn(t=flag_gems_tensor):
            return baseline.flag_gems_run(t)

        pool_fns = [cand_fn, native_fn, flag_gems_fn]
        pool_labels = ["candidate", "native", "flag_gems"]
        if callable(control):
            def native_aten_fn(t=native_aten_tensor):
                return control(t)
            pool_fns.append(native_aten_fn)
            pool_labels.append("native_aten")
        medians, samples = bench_pool(pool_fns, pool_labels, iters)
        cand_ms = medians["candidate"]
        native_ms = medians["native"]
        flag_gems_ms = medians["flag_gems"]
        baseline_ms = min(native_ms, flag_gems_ms)
        ratio = baseline_ms / cand_ms if cand_ms > 0 else 0.0
        native_ratio = native_ms / cand_ms if cand_ms > 0 else 0.0
        flag_gems_ratio = flag_gems_ms / cand_ms if cand_ms > 0 else 0.0
        native_aten_ms = medians.get("native_aten")
        per_case.append({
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
            "native_speedup": round(native_ratio, 4),
            "flag_gems_ms": round(flag_gems_ms, 6),
            "flag_gems_speedup": round(flag_gems_ratio, 4),
            "baseline_source": "native" if native_ms <= flag_gems_ms else "flag_gems",
            "samples": {
                "candidate_ms": [round(v, 6) for v in samples["candidate"]],
                "native_ms": [round(v, 6) for v in samples["native"]],
                "flag_gems_ms": [round(v, 6) for v in samples["flag_gems"]],
                **({"native_aten_ms": [round(v, 6) for v in samples["native_aten"]]} if "native_aten" in samples else {}),
            },
            "_ratio": ratio,
            "_native_ratio": native_ratio,
            "_flag_gems_ratio": flag_gems_ratio,
        })
        if native_aten_ms is not None:
            per_case[-1]["native_aten_ms"] = round(native_aten_ms, 6)
            per_case[-1]["native_aten_speedup"] = round(
                native_aten_ms / cand_ms if cand_ms > 0 else 0.0, 4
            )
        print(
            f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} shape={spec.get('shape')} numel={numel} "
            f"iters={iters} native={native_ms:.4f}ms flag_gems={flag_gems_ms:.4f}ms cand={cand_ms:.4f}ms "
            f"speedup={ratio:.3f}"
            + (f" native_aten_control={native_aten_ms:.4f}ms" if native_aten_ms is not None else "")
        )

    ratios = [row.pop("_ratio") for row in per_case]
    native_ratios = [row.pop("_native_ratio") for row in per_case]
    flag_gems_ratios = [row.pop("_flag_gems_ratio") for row in per_case]
    raw_score = math.exp(sum(math.log(value) for value in ratios) / len(ratios))
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["raw_score"] = round(raw_score, 6)
    result["score"] = round(raw_score, 4)
    result["native_geo_mean"] = round(math.exp(sum(math.log(v) for v in native_ratios) / len(native_ratios)), 4)
    result["flag_gems_geo_mean"] = round(math.exp(sum(math.log(v) for v in flag_gems_ratios) / len(flag_gems_ratios)), 4)
    result["checks"] = {
        "official": {"status": "passed", "passed": result["official"]["passed"], "total": result["official"]["total"]},
        "supplementary": {"status": "passed", "passed": result["supplementary"]["passed"], "total": result["supplementary"]["total"]},
        "contract": {"status": "passed", "passed": result["contract_checks"]["passed"], "total": result["contract_checks"]["total"]},
        "baseline_native": {"status": "passed", "passed": result["baseline"]["native"]["passed"], "total": len(cases)},
        "baseline_flag_gems": {"status": "passed", "passed": result["baseline"]["flag_gems"]["passed"], "total": len(cases)},
        "task_evaluate": {"status": "passed"},
    }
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
    parser = argparse.ArgumentParser(description="negative_ trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for negative_ task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
