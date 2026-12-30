#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``fix`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Target: Hygon BW1000 DCU (gfx936), torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26045,
FlagTree Triton 3.6.0, FlagGems 5.4.0 (remote container ``kda-torchprof-bw1000``
on ssh host ``baai-bw1000``, interpreter ``/flagos/bin/python3``).

Contract (copied from the frozen delivered ``operators/fix``):
  * API: ``run(self) -> out`` is **out-of-place** truncation toward zero
    (``torch.fix``).  ``out`` is a newly allocated dense **contiguous** tensor
    with ``self.shape`` / dtype / device; ``self`` is not mutated (logical
    elements and storage gaps stay bit-identical) and ``out`` aliases neither
    ``self`` nor its storage.
  * Semantics: exact truncation toward zero for every non-NaN value:
    ``fix(+0) = +0``, ``fix(-0) = -0``, ``fix(+-inf) = +-inf``,
    ``fix(0.5) = +0.0``, ``fix(-0.5) = -0.0``, finite ``|x| >= 1`` -> integer
    part with the original sign.  NaN positions stay NaN; NaN payload/sign
    bits are NOT required to match native (the evaluator records whether they
    match).
  * Inputs: contiguous or arbitrary strided views (``base[..., 0]``, gappy
    slices, transposes, permuted tensors, storage offsets / unaligned
    offsets), empty tensors, 0-d scalars, current and non-default streams.
    Only logical elements may be read; storage gaps must stay bit-identical.
  * Correctness oracle: ``reference.py`` — the delivered oracle's
    ``gen_inputs`` (CPU seeded ``randn`` -> device/dtype -> special first 7 ->
    optional ``base[..., 0]`` strided) plus ``torch.fix(self)`` on the target.
    Official/contract calls invoke ``fn(self=...)`` / ``fn(x)``.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    a pool of two pinned full-call out-of-place implementations:
      1. native torch ``torch.fix(self)`` (ATen HIP/CUDA
         ``trunc_kernel_cuda``; the CUDA/cuDNN-class vendor counterpart on this
         backend; cuDNN 9.24/hipDNN has no fix/trunc pointwise primitive or
         PyTorch binding),
      2. installed FlagGems 5.4.0 ``flag_gems.ops.fix.fix(self)``
         (``ops/fix.py``: ``empty_like`` + ``_fix_trunc_kernel``, fp32-staged
         floor/ceil; asserts contiguous input).
    The evaluator validates the pooled baselines on every official correctness
    case (native on all 18; FlagGems on the 12 official cases it supports — its
    upstream implementation asserts contiguous input, so the 6 multi-element
    strided official cases are recorded as unsupported and documented in
    ``baseline-notes.md``; the 3 ``shape=[1]`` strided cases pass because
    PyTorch treats size-1 tensors as contiguous; all 12 timing cases are
    contiguous), then for every timing case times
    candidate, native and FlagGems interleaved (plus ``torch.ops.aten.fix`` /
    ``torch.trunc`` controls when present) with the same event protocol on
    independent mutable input tensors and uses
    ``baseline_ms = min(native_ms, flag_gems_ms)``; the score is the geometric
    mean of ``baseline_ms / candidate_ms`` over the 12 official timing cases.

The supplementary ledger mirrors the retained delivery evidence count (63 =
18 official-mirror + 18 fresh-stream + 27 additional checks).  Scores are
``dcu_fix__best_of_native_torch_flag_gems_5.4.0``-series only (Hygon BW1000
DCU, torch 2.9.0); never compare with CANN/Ascend, NVIDIA, or other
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
TOKENS = ("run", "fix")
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
EDGE_VALUES = (0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0)
# Exact in fp16/bf16/fp32: special values plus truncation boundary values.
SPECIAL_INPUTS = (
    0.0, -0.0, float("nan"), float("inf"), float("-inf"),
    1.0, -1.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.75, -0.75, -3.25, 3.25,
)
SPECIAL_EXPECTED = (
    0.0, -0.0, float("nan"), float("inf"), float("-inf"),
    1.0, -1.0, 0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.0, -0.0, -3.0, 3.0,
)
ZERO_SIGN_INDICES = (0, 1, 7, 8, 13, 14)
INF_SIGN_INDICES = (3, 4)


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
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "DTK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env[key] = os.environ.get(key)
    info = {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "compute_capability": list(torch.cuda.get_device_capability(DEVICE_INDEX)),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "cudnn": torch.backends.cudnn.version(),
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
    module = load_module("fix_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(self)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "fix")
    if operator != "fix":
        raise RuntimeError(f"reference.py OPERATOR must be 'fix', got {operator!r}")
    return module


def load_baseline():
    module = load_module("fix_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(self)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("fix_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(self)")
    return func


def baseline_identity(baseline):
    identity = {
        "kind": str(getattr(baseline, "BASELINE_KIND", "dcu_fix__best_of_native_torch_flag_gems_5.4.0")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native torch.fix + FlagGems fix full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_fix__pytorch_v1")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native torch.fix")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems fix")),
        "cudnn_unavailable": True,
    }
    control = getattr(baseline, "native_aten_run", None)
    if callable(control):
        identity["native_aten_label"] = str(
            getattr(baseline, "NATIVE_ATEN_LABEL", "control: torch.ops.aten.fix")
        )
    control2 = getattr(baseline, "native_trunc_run", None)
    if callable(control2):
        identity["native_trunc_label"] = str(
            getattr(baseline, "NATIVE_TRUNC_LABEL", "control: torch.trunc")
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
            raise AssertionError(f"call changed the {key} of an input: {before[key]} -> {after[key]}")


def _make_base(dtype, shape, seed, device=DEVICE):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)


def make_input(reference, case):
    """Build the frozen-case input exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)["self"]


def storage_guards(inputs):
    """Sentinel-fill the storage gaps of small non-contiguous views.

    Mirrors the retained delivery checker: every storage position of a
    non-contiguous view that is *not* one of its logical elements is filled with
    a sentinel (37, or True for bool) and snapshotted bitwise.  The gaps must be
    untouched after a call.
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


def _prepare_guarded(x):
    guards = storage_guards({"self": x})
    orig = _bits_of(x)
    meta_before = _meta(x)
    return guards, orig, meta_before


def _assert_input_unchanged(x, guards, orig, meta_before, label="self"):
    _gap_unchanged(guards)
    _check_meta_unchanged(x, meta_before)
    if x.numel() > 0 and not torch.equal(_bits_of(x), orig):
        raise AssertionError(f"input {label} was mutated")


def _check_output_single(out, x, ref_out=None):
    """``fix`` must return a NEW dense contiguous tensor with x's shape/dtype/device."""
    if not isinstance(out, torch.Tensor):
        raise AssertionError(f"candidate must return a single tensor, got {type(out).__name__}")
    if tuple(out.shape) != tuple(x.shape):
        raise AssertionError(f"output shape mismatch: {tuple(out.shape)} != {tuple(x.shape)}")
    if out.dtype != x.dtype or out.device != x.device:
        raise AssertionError("output dtype/device mismatch")
    if out.numel() != x.numel():
        raise AssertionError("output numel mismatch")
    if not out.is_contiguous():
        raise AssertionError(f"output must be dense contiguous, got strides {tuple(out.stride())}")
    if out.numel() > 0:
        if out.data_ptr() == x.data_ptr():
            raise AssertionError("output aliases input data_ptr")
        if out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            raise AssertionError("output shares input storage")
        if torch._C._is_alias_of(out, x):
            raise AssertionError("output aliases input")
    else:
        if out is x:
            raise AssertionError("empty output must be a new tensor, not the input object")
    if ref_out is not None:
        if tuple(out.shape) != tuple(ref_out.shape) or out.dtype != ref_out.dtype:
            raise AssertionError("output shape/dtype differ from the reference")


def _nan_bits_match(a, r):
    nan_r = torch.isnan(r).cpu()
    if not bool(nan_r.any().item()):
        return True
    return bool(torch.equal(_bits_of(a)[nan_r], _bits_of(r)[nan_r]))


def _check_values(out, ref, tolerance, label="output", strict_nonnan_bits=True):
    """Tolerance assert_close + NaN mask + exact non-NaN bit patterns.

    Truncation toward zero is exact, so every non-NaN output element (signed
    zeros and infinities included) must be bit-identical to the reference.
    NaN payload/sign bits are excluded on purpose and returned for the record.
    """
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    a = out.reshape(-1)
    r = ref.reshape(-1)
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    nan_a = torch.isnan(a)
    nan_r = torch.isnan(r)
    if not torch.equal(nan_a, nan_r):
        raise AssertionError(f"{label}: NaN mask mismatch against the reference")
    if strict_nonnan_bits:
        nonnan = (~nan_r).cpu()
        if bool(nonnan.any().item()):
            bits_a = _bits_of(a)[nonnan]
            bits_r = _bits_of(r)[nonnan]
            if not torch.equal(bits_a, bits_r):
                raise AssertionError(f"{label}: non-NaN bit patterns differ from the reference")
    return _nan_bits_match(a, r)


def _check_output(out, x, ref_out, tolerance):
    _check_output_single(out, x, ref_out)
    return _check_values(out, ref_out, tolerance)


def _is_contiguous_assert(exc):
    return isinstance(exc, AssertionError) and "contiguous" in str(exc).lower()


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _exact_tolerance():
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _tolerance_for_dtype(dtype_name):
    if dtype_name == "float32":
        return {"atol": 1e-4, "rtol": 1e-4, "equal_nan": True}
    return {"atol": 0.015, "rtol": 0.015, "equal_nan": True}


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate", allow_unsupported=False):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    try:
        ref_in = make_input(reference, case)
        cand_in = make_input(reference, case)
        guards, orig, meta_before = _prepare_guarded(cand_in)
        ref_out = reference.run(ref_in)
        torch.cuda.synchronize()
        if ref_in.numel() > 0 and (
            ref_out.data_ptr() == ref_in.data_ptr()
            or torch._C._is_alias_of(ref_out, ref_in)
        ):
            raise AssertionError("reference oracle output aliased its input")
        out = fn(cand_in)
        torch.cuda.synchronize()
        _assert_input_unchanged(cand_in, guards, orig, meta_before)
        nan_bits = _check_output(out, cand_in, ref_out, tolerance)
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["out_contiguous"] = True
        row["nan_bits_match_native"] = nan_bits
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
                    ref_in = make_input(reference, fresh)
                    cand_in = make_input(reference, fresh)
                    guards, orig, meta_before = _prepare_guarded(cand_in)
                    ref_out = reference.run(ref_in)
                    out = candidate(cand_in)
                    # Snapshots are queued on the caller stream: if the candidate
                    # launched elsewhere the ordering is not repaired by a global sync.
                    out_snap = out.clone()
                    in_snap = cand_in.clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(cand_in, meta_before)
                if cand_in.numel() > 0 and not torch.equal(_bits_of(in_snap), orig):
                    raise AssertionError("input self was mutated on the fresh stream")
                _check_output_single(out, cand_in, ref_out)
                _check_values(out_snap, ref_out, tolerance)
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
                meta_before = _meta(x)
                guards = storage_guards({"self": x})
                original_before = _bits_of(original)
                orig = _bits_of(x)
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                if not torch.equal(_bits_of(original), original_before):
                    raise AssertionError("backing storage (including gaps) was modified")
                _check_meta_unchanged(x, meta_before)
                if x.numel() > 0 and not torch.equal(_bits_of(x), orig):
                    raise AssertionError("input view self was mutated")
                nan_bits = _check_output(out, x, ref_out, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
                row["nan_bits_match_native"] = nan_bits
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
                orig = _bits_of(x)
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_meta_unchanged(x, meta_before)
                if not torch.equal(_bits_of(x), orig):
                    raise AssertionError(f"input self mutated at storage_offset {offset}")
                _check_output(out, x, ref_out, tolerance)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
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
            cpu = torch.tensor(SPECIAL_INPUTS, dtype=dtype)
            expected_cpu = torch.tensor(SPECIAL_EXPECTED, dtype=dtype)
            x = cpu.to(DEVICE)
            guards, orig, meta_before = _prepare_guarded(x)
            ref_out = reference.run(x.clone())
            torch.cuda.synchronize()
            out = candidate(x)
            torch.cuda.synchronize()
            _assert_input_unchanged(x, guards, orig, meta_before)
            _check_output_single(out, x, ref_out)
            nan_bits = _check_values(out, ref_out, _exact_tolerance())
            expected = expected_cpu.to(DEVICE)
            _check_values(out, expected, _exact_tolerance())
            a = out.reshape(-1)
            e = expected.reshape(-1)
            zero_mask = e == 0
            candidate_zero_signbits = _signbit(a[zero_mask]).tolist()
            expected_zero_signbits = _signbit(e[zero_mask]).tolist()
            if candidate_zero_signbits != expected_zero_signbits:
                raise AssertionError(
                    f"fix zero sign bits {candidate_zero_signbits} != expected {expected_zero_signbits}"
                )
            inf_mask = torch.isinf(e)
            candidate_inf_signbits = _signbit(a[inf_mask]).tolist()
            expected_inf_signbits = _signbit(e[inf_mask]).tolist()
            if candidate_inf_signbits != expected_inf_signbits:
                raise AssertionError(
                    f"fix inf sign bits {candidate_inf_signbits} != expected {expected_inf_signbits}"
                )
            if not bool(torch.isnan(a[2]).item()):
                raise AssertionError("NaN input is no longer NaN after fix")
            # Same special values through a strided view with sentinel gaps.
            base = torch.full((len(SPECIAL_INPUTS), 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(x)
            guards_v = storage_guards({"self": view})
            base_before = _bits_of(base)
            ref_v = reference.run(view.clone())
            out_v = candidate(view)
            torch.cuda.synchronize()
            _gap_unchanged(guards_v)
            if not torch.equal(_bits_of(base), base_before):
                raise AssertionError("storage gaps of the strided special-value view were modified")
            _check_output(out_v, view, ref_v, _exact_tolerance())
            _check_values(out_v, expected, _exact_tolerance())
            row.update(
                passed=True,
                target_reference="target PyTorch oracle (torch.fix)",
                candidate_zero_signbits=candidate_zero_signbits,
                expected_zero_signbits=expected_zero_signbits,
                candidate_inf_signbits=candidate_inf_signbits,
                expected_inf_signbits=expected_inf_signbits,
                nan_bits_match_native=nan_bits,
                nan_bit_exact_vs_native=nan_bits,
                nan_payload_excluded_from_contract=True,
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

    # 1. out-of-place: new dense contiguous tensor, no alias, inputs untouched
    try:
        for dtype in DTYPES:
            layouts = {
                "contiguous": _make_base(dtype, (7, 9), 7102),
                "transpose": _make_base(dtype, (6, 8), 7103).t(),
            }
            base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (6, 7), 7101)
            layouts["strided_tail"] = base[..., 0]
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7104)
            layouts["gappy_slice"] = base2[1:8:2, 2:10:2]
            for layout, x in layouts.items():
                guards, orig, meta_before = _prepare_guarded(x)
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                _assert_input_unchanged(x, guards, orig, meta_before)
                _check_output(out, x, ref_out, _exact_tolerance())
                if out is x:
                    raise AssertionError("candidate returned the input object")
        add("outplace_new_contiguous_and_input_unchanged", True, dtypes=3, layouts=4,
            note="out is a new dense contiguous tensor; no alias; input logical elements and storage gaps bit-identical")
    except Exception as exc:  # noqa: BLE001
        add("outplace_new_contiguous_and_input_unchanged", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        x = _make_base(torch.float32, (17, 33), 7200)
        guards, orig, meta_before = _prepare_guarded(x)
        expected = reference.run(x.clone())
        torch.cuda.synchronize()
        out1 = candidate(x)
        torch.cuda.synchronize()
        _check_output(out1, x, expected, _exact_tolerance())
        out2 = candidate(x)
        torch.cuda.synchronize()
        _check_output(out2, x, expected, _exact_tolerance())
        if out1.data_ptr() == out2.data_ptr():
            raise AssertionError("repeated calls unexpectedly reused the same output buffer")
        if not torch.equal(_bits_of(out1), _bits_of(expected)):
            raise AssertionError("first output was overwritten by the second call")
        _assert_input_unchanged(x, guards, orig, meta_before)
        # interleaved calls on different tensors with the same shape
        a = _make_base(torch.float32, (17, 33), 7201)
        b = _make_base(torch.float32, (17, 33), 7202)
        a0, b0 = a.clone(), b.clone()
        out_a = candidate(a)
        out_b = candidate(b)
        torch.cuda.synchronize()
        _check_output(out_a, a, reference.run(a0), _exact_tolerance())
        _check_output(out_b, b, reference.run(b0), _exact_tolerance())
        if out_a.data_ptr() == out_b.data_ptr():
            raise AssertionError("different inputs reused the same output buffer")
        if not torch.equal(_bits_of(a), _bits_of(a0)) or not torch.equal(_bits_of(b), _bits_of(b0)):
            raise AssertionError("inputs changed across interleaved calls")
        # repeated calls on a strided view must also keep gaps and return fresh outputs
        base = torch.full((8, 9, 2), 37.0, dtype=torch.float32, device=DEVICE)
        base[..., 0] = _make_base(torch.float32, (8, 9), 7203)
        view = base[..., 0]
        guards_v, orig_v, meta_v = _prepare_guarded(view)
        expected_v = reference.run(view.clone())
        ov1 = candidate(view)
        ov2 = candidate(view)
        torch.cuda.synchronize()
        _check_output(ov1, view, expected_v, _exact_tolerance())
        _check_output(ov2, view, expected_v, _exact_tolerance())
        if ov1.data_ptr() == ov2.data_ptr():
            raise AssertionError("repeated strided calls reused the same output buffer")
        _assert_input_unchanged(view, guards_v, orig_v, meta_v)
        add("repeated_calls_no_cache", True, calls_per_tensor=2, distinct_tensors=3)
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are read
    try:
        subcases = 0
        for dtype in DTYPES:
            # (a) interleaved last-dim gap: base[..., 0]
            base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (5, 7), 7300)
            view = base[..., 0]
            guards, orig, meta_before = _prepare_guarded(view)
            ref_out = reference.run(view.clone())
            torch.cuda.synchronize()
            out = candidate(view)
            torch.cuda.synchronize()
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _assert_input_unchanged(view, guards, orig, meta_before)
            _check_output(out, view, ref_out, _exact_tolerance())
            subcases += 1
            # (b) strided 1-D view: base[1::2]
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7301))
            guards1, orig1, meta1 = _prepare_guarded(view1)
            ref1 = reference.run(view1.clone())
            torch.cuda.synchronize()
            out1 = candidate(view1)
            torch.cuda.synchronize()
            if not guards1:
                raise AssertionError("expected storage guards for base[1::2]")
            _assert_input_unchanged(view1, guards1, orig1, meta1)
            _check_output(out1, view1, ref1, _exact_tolerance())
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7302)
            view2 = base2[1:8:2, 2:10:2]
            guards2, orig2, meta2 = _prepare_guarded(view2)
            ref2 = reference.run(view2.clone())
            torch.cuda.synchronize()
            out2 = candidate(view2)
            torch.cuda.synchronize()
            if not guards2:
                raise AssertionError("expected storage guards for slice2d")
            _assert_input_unchanged(view2, guards2, orig2, meta2)
            _check_output(out2, view2, ref2, _exact_tolerance())
            subcases += 1
            # (d) dense transpose: no gap, every logical element must be covered
            transposed = _make_base(dtype, (6, 8), 7303).t()
            guards_t, orig_t, meta_t = _prepare_guarded(transposed)
            ref_t = reference.run(transposed.clone())
            torch.cuda.synchronize()
            out_t = candidate(transposed)
            torch.cuda.synchronize()
            _assert_input_unchanged(transposed, guards_t, orig_t, meta_t)
            _check_output(out_t, transposed, ref_t, _exact_tolerance())
            subcases += 1
            # (e) unaligned storage_offset + stride 2
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 256:2]
            view3.copy_(_make_base(dtype, (256,), 7304))
            guards3, orig3, meta3 = _prepare_guarded(view3)
            ref3 = reference.run(view3.clone())
            torch.cuda.synchronize()
            out3 = candidate(view3)
            torch.cuda.synchronize()
            if not guards3:
                raise AssertionError("expected storage guards for offset+stride view")
            _assert_input_unchanged(view3, guards3, orig3, meta3)
            _check_output(out3, view3, ref3, _exact_tolerance())
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (+-0, +-inf, NaN, truncation boundaries, signed zero)
    try:
        nan_bits_by_dtype = {}
        for dtype in DTYPES:
            dtype_name = str(dtype).split(".")[-1]
            cpu = torch.tensor(SPECIAL_INPUTS, dtype=dtype)
            expected_cpu = torch.tensor(SPECIAL_EXPECTED, dtype=dtype)
            x = cpu.to(DEVICE)
            guards, orig, meta_before = _prepare_guarded(x)
            ref_out = reference.run(x.clone())
            torch.cuda.synchronize()
            out = candidate(x)
            torch.cuda.synchronize()
            _assert_input_unchanged(x, guards, orig, meta_before)
            _check_output_single(out, x, ref_out)
            nan_bits = _check_values(out, ref_out, _exact_tolerance())
            expected = expected_cpu.to(DEVICE)
            _check_values(out, expected, _exact_tolerance())
            a = out.reshape(-1)
            e = expected.reshape(-1)
            zero_mask = e == 0
            zero_bits = _signbit(a[zero_mask]).tolist()
            expected_zero_bits = _signbit(e[zero_mask]).tolist()
            if zero_bits != expected_zero_bits:
                raise AssertionError(f"fix zero sign bits {zero_bits} != expected {expected_zero_bits}")
            inf_mask = torch.isinf(e)
            inf_bits = _signbit(a[inf_mask]).tolist()
            expected_inf_bits = _signbit(e[inf_mask]).tolist()
            if inf_bits != expected_inf_bits:
                raise AssertionError(f"fix inf sign bits {inf_bits} != expected {expected_inf_bits}")
            if not bool(torch.isnan(a[2]).item()):
                raise AssertionError("NaN input is no longer NaN after fix")
            nan_bits_by_dtype[dtype_name] = nan_bits
            # Same special values through a strided view with sentinel gap.
            base = torch.full((len(SPECIAL_INPUTS), 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(x)
            guards_v, orig_v, meta_v = _prepare_guarded(view)
            base_before = _bits_of(base)
            ref_v = reference.run(view.clone())
            out_v = candidate(view)
            torch.cuda.synchronize()
            _assert_input_unchanged(view, guards_v, orig_v, meta_v)
            if not torch.equal(_bits_of(base), base_before):
                raise AssertionError("storage gaps of the strided special-value view were modified")
            _check_output(out_v, view, ref_v, _exact_tolerance())
            _check_values(out_v, expected, _exact_tolerance())
        add("special_values_and_signed_zero", True, dtypes=3,
            nan_bits_match_native=nan_bits_by_dtype,
            note="truncation of +-0, (+-0.5, +-0.75), +-1, +-1.5, +-2.5, +-3.25, +-inf and NaN positions; NaN payload/sign bits recorded but not required to match native")
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_signed_zero", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3), (0, 7, 9))
        for dtype in DTYPES:
            for shape in empty_shapes:
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_before = _meta(x)
                ref_out = reference.run(x.clone())
                out = candidate(x)
                torch.cuda.synchronize()
                _check_meta_unchanged(x, meta_before)
                if x.numel() != 0:
                    raise AssertionError("empty tensor changed numel")
                _check_output_single(out, x, ref_out)
                if not torch.equal(_bits_of(out), _bits_of(ref_out)):
                    raise AssertionError("empty output bits differ")
            # 0-d contiguous scalar
            scalar = _make_base(dtype, (), 7300)
            guards, orig, meta_before = _prepare_guarded(scalar)
            ref_out = reference.run(scalar.clone())
            torch.cuda.synchronize()
            out = candidate(scalar)
            torch.cuda.synchronize()
            _assert_input_unchanged(scalar, guards, orig, meta_before)
            _check_output(out, scalar, ref_out, _exact_tolerance())
            # 0-d scalar view inside a larger storage: only the selected element is read
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            base[3] = -2.5
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            view = base[3]
            meta_before = _meta(view)
            ref_out = reference.run(view.clone())
            torch.cuda.synchronize()
            out = candidate(view)
            torch.cuda.synchronize()
            _check_meta_unchanged(view, meta_before)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view read/write escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view read/write escaped into following storage")
            if view.item() != -2.5:
                raise AssertionError("0-d view input was mutated")
            _check_output(out, view, ref_out, _exact_tolerance())
            if out.item() != -2.0:
                raise AssertionError(f"fix(-2.5) on 0-d view is {out.item()}, expected -2.0")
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
                orig = _bits_of(x)
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref_out = reference.run(x.clone())
                torch.cuda.synchronize()
                out = candidate(x)
                torch.cuda.synchronize()
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_meta_unchanged(x, meta_before)
                if not torch.equal(_bits_of(x), orig):
                    raise AssertionError(f"input self mutated at storage_offset {offset}")
                _check_output(out, x, ref_out, _exact_tolerance())
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            guards, orig, meta_before = _prepare_guarded(view)
            ref_out = reference.run(view.clone())
            torch.cuda.synchronize()
            out = candidate(view)
            torch.cuda.synchronize()
            _assert_input_unchanged(view, guards, orig, meta_before)
            _check_output(out, view, ref_out, _exact_tolerance())
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 1024:2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            guards3, orig3, meta3 = _prepare_guarded(view3)
            ref_out3 = reference.run(view3.clone())
            torch.cuda.synchronize()
            out3 = candidate(view3)
            torch.cuda.synchronize()
            _assert_input_unchanged(view3, guards3, orig3, meta3)
            _check_output(out3, view3, ref_out3, _exact_tolerance())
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
                ref_in = _make_base(dtype, (8, 17), 7500)
                guards, orig, meta_before = _prepare_guarded(x)
                ref_out = reference.run(ref_in)
                out = candidate(x)
                # Queued on the caller stream; sync only that stream below.
                out_snap = out.clone()
                in_snap = x.clone()
            stream.synchronize()
            _assert_input_unchanged(x, guards, orig, meta_before)
            if not torch.equal(_bits_of(in_snap), orig):
                raise AssertionError("input self mutated on the non-default stream")
            _check_output_single(out, x, ref_out)
            _check_values(out_snap, ref_out, _exact_tolerance())
        add("non_default_stream", True, dtypes=3, stream_id=stream_id)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. pooled baselines pass the official cases (FlagGems contiguous only)
    try:
        native_rows = baseline_rows.get("native", [])
        flag_rows = baseline_rows.get("flag_gems", [])
        native_passed = sum(1 for row in native_rows if row["passed"] and not row.get("unsupported"))
        native_unsupported = sum(1 for row in native_rows if row.get("unsupported"))
        flag_supported = [row for row in flag_rows if not row.get("unsupported")]
        flag_unsupported = [row for row in flag_rows if row.get("unsupported")]
        flag_passed = sum(1 for row in flag_supported if row["passed"])
        strided_ids = {
            case.get("name") for case in cases
            if case.get("inputs", {}).get("spec", {}).get("strided")
        }
        unsupported_ids = {row.get("case_id") for row in flag_unsupported}
        if native_passed != len(cases) or native_unsupported != 0:
            errors = [row for row in native_rows if not row["passed"]]
            raise AssertionError(f"official cases: native {native_passed}/{len(cases)}; first error: {errors[:1]}")
        # FlagGems 5.4.0 asserts contiguous input.  PyTorch considers size-1
        # tensors contiguous regardless of stride, so only multi-element strided
        # official cases (numel > 1) are expected to be unsupported.
        expected_unsupported_ids = set()
        for case in cases:
            spec = case.get("inputs", {}).get("spec", {})
            numel = 1
            for dim in spec.get("shape") or []:
                numel *= int(dim)
            if spec.get("strided") and numel > 1:
                expected_unsupported_ids.add(case.get("name"))
        expected_supported_ids = {case.get("name") for case in cases} - expected_unsupported_ids
        supported_ids = {row.get("case_id") for row in flag_supported}
        if flag_passed != len(flag_supported) or supported_ids != expected_supported_ids:
            errors = [row for row in flag_supported if not row["passed"]]
            raise AssertionError(
                f"flag_gems supported {flag_passed}/{len(flag_supported)} "
                f"({len(expected_supported_ids)} expected); first error: {errors[:1]}"
            )
        if unsupported_ids != expected_unsupported_ids:
            raise AssertionError(
                f"flag_gems unsupported set {sorted(unsupported_ids)} != expected multi-element strided cases {sorted(expected_unsupported_ids)}"
            )
        add("baseline_sanity", True,
            native_passed=native_passed, native_total=len(cases),
            flag_gems_supported_passed=flag_passed, flag_gems_supported_total=len(flag_supported),
            flag_gems_unsupported_strided=len(flag_unsupported),
            note="FlagGems 5.4.0 fix asserts contiguous input; the 6 multi-element strided official cases are documented as unsupported (3 shape-[1] strided cases pass because PyTorch treats size-1 tensors as contiguous; all 12 timing cases are contiguous)")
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
    """Interleaved full-call timing; odd trials run in reverse order."""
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
            "label": str(getattr(baseline, "NATIVE_LABEL", "native torch.fix")),
            "passed": native_passed,
            "total": len(cases),
            "unsupported": native_unsupported,
        },
        "flag_gems": {
            "label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems fix")),
            "passed": flag_passed,
            "total": len(flag_supported),
            "official_total": len(cases),
            "unsupported": len(flag_unsupported),
            "unsupported_reason": (
                "FlagGems 5.4.0 fix asserts contiguous input; the 6 multi-element "
                "strided official cases are documented as unsupported (all timing cases "
                "are contiguous)"
            ),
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
            "unsupported_strided": baseline["flag_gems"]["unsupported"],
        },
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
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native") for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems",
                                 allow_unsupported=True) for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
    result["passed"] = (
        result["official"]["passed"] + result["supplementary"]["passed"] + result["contract_checks"]["passed"]
    )
    result["total"] = len(cases) + len(supplementary) + len(contract)
    result["failed_cases"] = failures
    result["status"] = "passed" if not failures else "failed"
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
        "native": [check_case(reference, case, "baseline_native", baseline.native_run, label="native") for case in cases],
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems",
                                 allow_unsupported=True) for case in cases],
    }
    official = [check_case(reference, case, "official", candidate) for case in cases]
    supplementary = run_supplementary(reference, candidate, cases, timing_cases, official)
    contract = _check_contract_rows(reference, candidate, baseline, baseline_rows, cases)
    summaries = _summaries(cases, official, supplementary, contract, baseline_rows, baseline)
    failures = _collect_failures(official, supplementary, contract, baseline_rows)
    result.update(summaries)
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

    control_specs = []
    for attr, label in (("native_aten_run", "native_aten"), ("native_trunc_run", "native_trunc")):
        fn = getattr(baseline, attr, None)
        if callable(fn):
            control_specs.append((label, label + "_control", fn))

    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
        # Reference expectation from a dedicated fresh input.
        ref_in = make_input(reference, case)
        ref_out = reference.run(ref_in)
        torch.cuda.synchronize()
        controls = [("candidate", candidate), ("native", baseline.native_run),
                    ("flag_gems", baseline.flag_gems_run)]
        controls += [(label, fn) for _ctl, label, fn in control_specs]
        # Validate candidate, both baselines and any controls on fresh inputs first.
        for label, fn in controls:
            try:
                probe = make_input(reference, case)
                guards, orig, meta_before = _prepare_guarded(probe)
                out = fn(probe)
                torch.cuda.synchronize()
                _assert_input_unchanged(probe, guards, orig, meta_before)
                _check_output(out, probe, ref_out, tolerance)
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                result["reason"] = "task evaluator: timed-input validation failure"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        # Independent mutable input tensors per implementation.
        inputs = {}
        for label, _fn in controls:
            inputs[label] = make_input(reference, case)
        numel = int(inputs["candidate"].numel())
        iters = timing_iters(numel)

        def mk(label, fn):
            def call():
                return fn(inputs[label])
            return call

        pool_fns = [
            mk("candidate", candidate),
            mk("native", baseline.native_run),
            mk("flag_gems", baseline.flag_gems_run),
        ]
        pool_labels = ["candidate", "native", "flag_gems"]
        for ctl_label, label, fn in control_specs:
            pool_fns.append(mk(label, fn))
            pool_labels.append(ctl_label)
        medians, samples = bench_pool(pool_fns, pool_labels, iters)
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
        for ctl_label, _label, _fn in control_specs:
            ms = medians.get(ctl_label)
            if ms is not None:
                row[f"{ctl_label}_ms"] = round(ms, 6)
                row[f"{ctl_label}_speedup"] = round(ms / cand_ms if cand_ms > 0 else 0.0, 4)
                row["samples"][f"{ctl_label}_ms"] = [round(v, 6) for v in samples[ctl_label]]
                row[f"_{ctl_label}_ratio"] = ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append(row)
        print(
            f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} shape={spec.get('shape')} numel={numel} "
            f"iters={iters} native={native_ms:.4f}ms flag_gems={flag_gems_ms:.4f}ms cand={cand_ms:.4f}ms "
            f"speedup={ratio:.3f}"
            + "".join(
                f" {ctl_label}={medians[ctl_label]:.4f}ms"
                for ctl_label, _label, _fn in control_specs
            )
        )

    ratios = [row.pop("_ratio") for row in per_case]
    native_ratios = [row.pop("_native_ratio") for row in per_case]
    flag_gems_ratios = [row.pop("_flag_gems_ratio") for row in per_case]
    control_ratios = {}
    for ctl_label, _label, _fn in control_specs:
        key = f"_{ctl_label}_ratio"
        control_ratios[ctl_label] = [row.pop(key) for row in per_case]
    raw_score = math.exp(sum(math.log(value) for value in ratios) / len(ratios))
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["raw_score"] = round(raw_score, 6)
    result["score"] = round(raw_score, 4)
    result["native_geo_mean"] = round(math.exp(sum(math.log(v) for v in native_ratios) / len(native_ratios)), 4)
    result["flag_gems_geo_mean"] = round(math.exp(sum(math.log(v) for v in flag_gems_ratios) / len(flag_gems_ratios)), 4)
    for ctl_label, values in control_ratios.items():
        result[f"{ctl_label}_geo_mean"] = round(
            math.exp(sum(math.log(v) for v in values) / len(values)), 4
        )
    result["min_speedup"] = round(min(ratios), 4)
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
    parser = argparse.ArgumentParser(description="fix trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("HIP/ROCm (torch.cuda) device is required for fix task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
