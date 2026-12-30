#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``nan_to_num_`` optimization task on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract (copied from the frozen delivered ``operators/nan_to_num_``):
  * API: ``run(A, nan=None, posinf=None, neginf=None) -> out`` is **in-place**:
    it replaces NaN / +inf / -inf in the logical elements of ``A`` and returns
    a tensor aliasing ``A`` (the same data pointer / mutated input; PyTorch
    returns ``A`` itself).  It must not allocate a new tensor and must not
    change shape / dtype / device / strides / storage_offset of ``A``.
  * Defaults per dtype: ``nan is None`` -> ``0.0``, ``posinf is None`` ->
    ``finfo(dtype).max``, ``neginf is None`` -> ``finfo(dtype).min``.
  * Semantics: NaN -> ``nan``; ``+inf`` -> ``posinf``; ``-inf`` -> ``neginf``;
    every other value (finite values and ``-0.0`` included) passes through
    **bit-exactly**.  An explicit ``neginf=-0.0`` keeps the negative-zero sign.
  * Non-contiguous views (``base[..., 0]``, transpose/permute, gappy slices,
    offset slices) only touch logical elements: the storage gaps between them
    are sentinel-filled and must stay bit-identical.  Empty tensors are a no-op
    that still returns ``A``; 0-d scalars are supported; any storage_offset
    (including non-16-byte-aligned offsets) is supported; the current stream
    (including a non-default caller stream) must be honoured.
  * Correctness oracle: ``reference.py`` (the delivered oracle's input
    generation + ``A.nan_to_num_(nan, posinf, neginf)`` on the target).  The
    delivered ``gen_inputs`` returns ``dict(A=..., nan=0., posinf=None,
    neginf=None)``; official/contract calls therefore invoke
    ``fn(**inputs)``.  Note that the six official ``shape == [1]`` cases have
    ``numel == 1 < 7`` so the frozen oracle skips the special-value overwrite
    and those inputs are finite randn values (the reference leaves them
    unchanged, so neither baselines nor candidate are required to mutate them);
    the twelve other official cases contain NaN/+-inf and mutation is required.
  * Official cases use the frozen per-case tolerances; candidate
    supplementary/contract checks additionally require bit-exact non-NaN output
    vs the reference and bit-exact finite/+-0 pass-through vs the original input.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    pinned full-call in-place implementations and the evaluator scores each
    timing case against the faster pool entry:
      1. ``native_tensor`` — torch 2.14.1+cu130 ``Tensor.nan_to_num_()``
         (the same entry as the delivered oracle's
         ``getattr(a, 'nan_to_num_')``; default full call comes from the
         no-argument ``A.nan_to_num_()``; ATen native CUDA kernel, the
         high-performance vendor counterpart on this backend; cuDNN has no
         ``nan_to_num_``/``nan_to_num`` API);
      2. ``native_torch`` — torch 2.14.1+cu130 ``torch.nan_to_num_(A)`` (same
         ATen CUDA kernel, Python entry variant);
      3. ``flag_gems`` — pinned FlagGems 28edd388 ``nan_to_num_`` full-call
         adapter (in-place ``pointwise_dynamic`` Triton kernel with three
         scalar parameters, ``out0=A``, self-contained transcription with the
         two minimal Triton-3.8 compatibility fixes).
    The slower OpOverload entry ``torch.ops.aten.nan_to_num_`` is timed only as
    a control (``native_aten_control``) and never enters the pool.
    The evaluator validates all pool baselines (and the control) on every
    official correctness case (official contract tolerance: ``assert_close`` +
    NaN/inf masks, alias, metadata, gap guards and in-place mutation where the
    reference changes the input), then for every timing case times candidate,
    native_tensor, native_torch, flag_gems and the control interleaved with
    the same event protocol on independent mutable tensors; per-case
    ``baseline_ms = min(native_tensor_ms, native_torch_ms, flag_gems_ms)``;
    ``score`` is the geometric mean of ``baseline_ms / candidate_ms`` over the
    12 official timing cases.

The supplementary ledger reproduces the retained delivery evidence
composition (54 = 18 official-mirror + 18 fresh-stream + 18 nan-parameter
checks).  The 18 fresh-stream rows are 9 representatives x 2 streams (3 dtypes
+ two layouts): each (dtype, contiguous/strided) uses the largest special
official case with ``numel >= 7`` (shape ``[1025]``, carrying NaN/+-inf and
storage gaps), plus the 3 large 4096x4096 timing cases; fresh seeds.
Scores are ``rtx5090_best_of_native_tensor_nan_to_num_and_flag_gems_nan_to_num_``
series only (RTX 5090, torch 2.14.1+cu130); never compare with CANN/Ascend,
Hygon DCU, or other reference_kind records.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
import math
import statistics
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
WARMUP_MS = 500
TIMING_ROUNDS = 9
TIMING_ITERS_BY_NUMEL = (
    (1024, 1000),
    (65536, 500),
    (1048576, 100),
)
TIMING_ITERS_LARGE = 30
TOKENS = ("run", "nan_to_num_", "nan_to_num")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DTYPE_NAMES = ("float16", "bfloat16", "float32")
OFFICIAL = 18
FRESH_STREAM = 18
ADDITIONAL = 18
SUPPLEMENTARY = OFFICIAL + FRESH_STREAM + ADDITIONAL  # 54 retained-equivalent items
CONTRACT = 8
ALIGNMENT_OFFSETS = (0, 1, 3, 7, 8)
# Timing call boundary.  The frozen oracle invokes
# ``fn(A=..., nan=0., posinf=None, neginf=None)``; official/supplementary/contract
# checks use that keyword boundary.  The timed loop calls candidate and all
# baselines through the same ``_timing_call(fn, tensor)`` seam so the comparison
# is uniform.  ``False`` = default-argument full call ``fn(t)`` (for the native
# baseline that is the canonical no-arg ``A.nan_to_num_()``); ``True`` = the
# explicit frozen-oracle boundary ``fn(t, 0.0, None, None)`` for every
# implementation.  Flipping this single constant switches the whole timed loop
# consistently (see baseline-notes.md, which pins ``False`` from the measured
# call-form probe evidence on this RTX 5090 stack).
TIMING_EXPLICIT_ORACLE_BOUNDARY = False
EDGE_VALUES = (0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0)
PARAMETER_SETS = (
    ("defaults", dict(nan=0.0, posinf=None, neginf=None)),
    ("finite", dict(nan=2.5, posinf=3.0, neginf=-4.0)),
    ("nonfinite", dict(nan=float("inf"), posinf=0.0, neginf=-0.0)),
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def _module_version(name):
    module = sys.modules.get(name)
    if module is None:
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001
            return None
    return getattr(module, "__version__", None)


def device_info():
    import os

    env = {}
    for key in ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        env[key] = os.environ.get(key)
    info = {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "capability": ".".join(str(v) for v in torch.cuda.get_device_capability(DEVICE_INDEX)),
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None),
        "cudnn": None,
        "triton": _module_version("triton"),
        "flag_gems": _module_version("flag_gems"),
        "visible_env": env,
    }
    try:
        import torch.backends.cudnn as cudnn

        info["cudnn"] = cudnn.version() if cudnn.is_available() else None
    except Exception:  # noqa: BLE001
        info["cudnn"] = None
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
    module = load_module("nan_to_num_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(A, nan=None, posinf=None, neginf=None)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "nan_to_num_")
    if operator != "nan_to_num_":
        raise RuntimeError(f"reference.py OPERATOR must be 'nan_to_num_', got {operator!r}")
    return module


def load_baseline():
    module = load_module("nan_to_num_baseline", HERE / "baseline.py")
    for name in ("native_tensor_run", "native_torch_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(A, nan=None, posinf=None, neginf=None)")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("baseline.py must define callable run(A, nan=None, posinf=None, neginf=None)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("nan_to_num_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(A, nan=None, posinf=None, neginf=None)")
    return func


def baseline_identity(baseline):
    identity = {
        "kind": str(
            getattr(
                baseline,
                "BASELINE_KIND",
                "rtx5090_best_of_native_tensor_nan_to_num_and_flag_gems_nan_to_num_",
            )
        ),
        "label": str(
            getattr(
                baseline,
                "BASELINE_LABEL",
                "native torch Tensor.nan_to_num_()/torch.nan_to_num_(A) + FlagGems nan_to_num_ full-call pool",
            )
        ),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "pytorch")),
        "native_tensor_label": str(getattr(baseline, "NATIVE_TENSOR_LABEL", "native Tensor.nan_to_num_()")),
        "native_torch_label": str(getattr(baseline, "NATIVE_TORCH_LABEL", "native torch.nan_to_num_(A)")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems nan_to_num_")),
        "cudnn": dict(getattr(baseline, "CUDNN_UNAVAILABLE", {})),
    }
    control = getattr(baseline, "native_aten_control", None)
    if callable(control):
        identity["native_aten_label"] = str(
            getattr(baseline, "NATIVE_ATEN_LABEL", "control: torch.ops.aten.nan_to_num_ OpOverload entry")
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


def _edge_tensor(dtype, shape):
    """Tensor of repeating special values ``[0, -0, nan, +inf, -inf, -1, 1]``."""
    numel = 1
    for size in shape:
        numel *= int(size)
    values = [EDGE_VALUES[i % len(EDGE_VALUES)] for i in range(numel)]
    return torch.tensor(values, dtype=dtype, device=DEVICE).reshape(shape)


def make_input(reference, case):
    """Build the frozen-case input tensor exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)["A"]


def make_inputs(reference, case):
    """Build the frozen-case keyword mapping exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)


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
    """``nan_to_num_`` must return a tensor aliasing the mutated input ``A``."""
    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if not (out is A or torch._C._is_alias_of(out, A)):
        raise AssertionError("nan_to_num_ must be in-place and return an alias of the input")
    if out.data_ptr() != A.data_ptr():
        raise AssertionError("returned alias does not point at the mutated input elements")
    if tuple(out.shape) != tuple(A.shape):
        raise AssertionError(f"returned alias shape mismatch: {tuple(out.shape)} != {tuple(A.shape)}")
    if out.dtype != A.dtype or out.device != A.device:
        raise AssertionError("returned alias dtype/device mismatch")


def _check_inplace_values(A, ref_values, orig, tolerance, strict=True, require_mutation=True):
    """Check the mutated input against the target reference and nan_to_num_ semantics.

    ``orig`` is the logical snapshot of the input before the call.  The frozen
    official tolerance (``assert_close``) and NaN/inf masks are always checked.
    With ``strict=True`` (all candidate checks) the evaluation additionally
    requires:

    * every non-NaN output element to be **bit-exact** against the target
      reference (so NaN/±inf replacements, including a negative zero from
      ``neginf=-0.0``, match the target exactly);
    * every originally finite element (including ``-0.0``) to pass through
      **bit-exactly**;
    * the sign bits of output zeros to match the target reference;
    * when the target reference changes the input, the candidate must also
      change the input storage (an in-place no-op is rejected).

    ``strict=False`` is used only for the baseline sanity rows, which are held
    to the frozen official contract tolerance plus NaN/inf masks, alias,
    metadata, gap guards and mutation.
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
    if strict:
        non_nan_ref = ~torch.isnan(r)
        if bool(non_nan_ref.any().item()):
            if not torch.equal(_bits_of(a[non_nan_ref]), _bits_of(r[non_nan_ref])):
                raise AssertionError("non-NaN output bits differ from the target reference")
        finite_orig = ~torch.isnan(o) & ~torch.isinf(o)
        if bool(finite_orig.any().item()):
            if not torch.equal(_bits_of(a[finite_orig]), _bits_of(o[finite_orig])):
                raise AssertionError("finite elements (including signed zeros) were not preserved bit-exactly")
        zero_ref = r == 0
        if bool(zero_ref.any().item()):
            if not torch.equal(_signbit(a[zero_ref]), _signbit(r[zero_ref])):
                raise AssertionError("signed-zero bits of output zeros differ from the target reference")
    if require_mutation:
        ref_changed = not torch.equal(_bits_of(r), _bits_of(o))
        if ref_changed and torch.equal(_bits_of(a), _bits_of(o)):
            raise AssertionError("input storage was not modified in place (no-op)")


def _tolerance_for(cases, dtype_name):
    for case in cases:
        if case.get("inputs", {}).get("spec", {}).get("dtype") == dtype_name:
            return case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _exact_tolerance():
    return {"atol": 0.0, "rtol": 0.0, "equal_nan": True}


def _timing_call(fn, tensor):
    """Uniform timing call boundary for candidate and every timed baseline.

    With ``TIMING_EXPLICIT_ORACLE_BOUNDARY = False`` this is the default full
    call ``fn(tensor)`` (native baseline: no-arg ``A.nan_to_num_()``); with
    ``True`` it is the explicit frozen-oracle call ``fn(tensor, 0.0, None, None)``.
    """
    if TIMING_EXPLICIT_ORACLE_BOUNDARY:
        return fn(tensor, 0.0, None, None)
    return fn(tensor)


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate", strict=True, require_mutation=True):
    """Run one frozen-contract case with fresh inputs for reference and impl.

    ``fn`` is called as ``fn(**inputs)`` where ``inputs`` is the delivered
    oracle's keyword mapping ``dict(A=..., nan=0., posinf=None, neginf=None)``.
    """
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    try:
        ref_inputs = reference.gen_inputs(case, DEVICE)
        cand_inputs = reference.gen_inputs(case, DEVICE)
        cand_in = cand_inputs["A"]
        orig = cand_in.clone()
        meta_before = _meta(cand_in)
        guards = storage_guards({"A": cand_in})
        ref_out = reference.run(**ref_inputs)
        torch.cuda.synchronize()
        if not (ref_out is ref_inputs["A"] or torch._C._is_alias_of(ref_out, ref_inputs["A"])):
            raise AssertionError("reference oracle did not return an alias of its input")
        out = fn(**cand_inputs)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_alias(out, cand_in)
        _check_meta_unchanged(cand_in, meta_before)
        _check_inplace_values(
            cand_in, ref_inputs["A"], orig, tolerance,
            strict=strict, require_mutation=require_mutation,
        )
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["returned_identity"] = bool(out is cand_in)
        row["reference_changed"] = bool(not torch.equal(_bits_of(ref_inputs["A"]), _bits_of(orig)))
        row["input_changed"] = bool(not torch.equal(_bits_of(cand_in), _bits_of(orig)))
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _case_numel(case):
    numel = 1
    for size in case.get("inputs", {}).get("spec", {}).get("shape", []):
        numel *= int(size)
    return numel


def _fresh_stream_representatives(cases, timing_cases):
    """Select the 9 fresh-stream representatives (delivery: 6 special + 3 large).

    For each dtype and each of strided/contiguous the *largest special official
    case with numel >= 7* is chosen (shape [1025] for the frozen contract, which
    also crosses a 1024-element block boundary and carries storage gaps in the
    strided layout), so the fresh-seeded inputs actually contain NaN/+-inf and
    exercise replacement instead of the finite shape-[1] cases whose ``special``
    overwrite is skipped by the oracle.  The three large 4096x4096 timing cases
    are added as before.  Falls back to the first case per (dtype, strided) only
    if no special case with numel >= 7 exists.
    """
    representative = {}
    fallback = {}
    for case in cases:
        spec = case.get("inputs", {}).get("spec", {})
        dtype = spec.get("dtype", "unknown")
        strided = bool(spec.get("strided"))
        key = (dtype, strided)
        fallback.setdefault(key, case)
        if spec.get("special") and _case_numel(case) >= 7:
            existing = representative.get(key)
            if existing is None or _case_numel(case) > _case_numel(existing):
                representative[key] = case
    for key, case in fallback.items():
        representative.setdefault(key, case)
    for case in reversed(timing_cases):
        spec = case.get("inputs", {}).get("spec", {})
        representative.setdefault((spec.get("dtype", "unknown"), "large"), case)
    return representative


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """Representative cases x 2 streams (current + non-default), fresh seeds.

    Mirrors the retained delivery checker's fresh-input/stream intent: 9
    representatives (3 dtypes x {contiguous, strided} special shape-[1025]
    official cases + the 3 large 4096x4096 timing cases) x 2 streams = 18 rows.
    Prevents a candidate that is correct once but caches a stale tensor/values
    or launches on the wrong stream.
    """
    streams = [torch.cuda.current_stream(), torch.cuda.Stream(device=DEVICE_INDEX)]
    representative = _fresh_stream_representatives(cases, timing_cases)
    rows = []
    for case in representative.values():
        for index, stream in enumerate(streams):
            row = {
                "case_id": f"{case.get('name')}-fresh-stream-{index}",
                "suite": "supplementary",
                "check": "fresh_input_and_stream",
                "source_case": case.get("name"),
                "stream_index": index,
                "source_numel": _case_numel(case),
                "source_special": bool(case.get("inputs", {}).get("spec", {}).get("special", False)),
            }
            try:
                fresh = copy.deepcopy(case)
                fresh["seed"] = int(fresh.get("seed", 0)) + 100003 + index
                row["fresh_seed"] = fresh["seed"]
                tolerance = fresh.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
                with torch.cuda.stream(stream):
                    ref_inputs = reference.gen_inputs(fresh, DEVICE)
                    cand_inputs = reference.gen_inputs(fresh, DEVICE)
                    cand_in = cand_inputs["A"]
                    orig = cand_in.clone()
                    meta_before = _meta(cand_in)
                    guards = storage_guards({"A": cand_in})
                    reference.run(**ref_inputs)
                    out = candidate(**cand_inputs)
                    # Snapshots are queued on the caller stream: if the candidate
                    # launched elsewhere the ordering is not repaired by a global sync.
                    cand_snap = cand_in.clone()
                    ref_snap = ref_inputs["A"].clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_alias(out, cand_in)
                _check_meta_unchanged(cand_in, meta_before)
                _check_inplace_values(cand_snap, ref_snap, orig, tolerance, strict=True, require_mutation=True)
                row["passed"] = True
                row["storage_guards"] = len(guards)
                row["reference_changed"] = bool(not torch.equal(_bits_of(ref_snap), _bits_of(orig)))
                row["input_changed"] = bool(not torch.equal(_bits_of(cand_snap), _bits_of(orig)))
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def run_nan_parameters(reference, candidate):
    """18 nan-parameter rows: 3 dtypes x 2 layouts x 3 parameter sets.

    Mirrors the retained delivery checker: the storage of each (dtype, layout)
    combination is reused across the parameter sequence so a candidate that
    caches the wrong parameters or stale pointers/values is caught.
    """
    rows = []
    for dtype in DTYPES:
        dtype_name = str(dtype).split(".")[-1]
        for strided in (False, True):
            cpu = torch.tensor(
                [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -2.0, 3.0],
                dtype=dtype,
            ).repeat(2, 1)
            if strided:
                base = torch.full((2, 7, 2), 37.0, dtype=dtype, device=DEVICE)
                tensor = base[..., 0]
            else:
                tensor = torch.empty_like(cpu, device=DEVICE)
            for name, parameters in PARAMETER_SETS:
                row = {
                    "case_id": f"nan-parameters-torch.{dtype_name}-{strided}-{name}",
                    "suite": "supplementary",
                    "check": "nan_to_num_parameters",
                    "parameter_set": name,
                    "parameter_sequence_reuses_storage": True,
                    "layout": "strided" if strided else "contiguous",
                    "dtype": dtype_name,
                }
                try:
                    tensor.copy_(cpu)
                    expected_input = tensor.clone()
                    orig = expected_input.clone()
                    meta_before = _meta(tensor)
                    guards = storage_guards({"A": tensor})
                    expected = reference.run(A=expected_input, **parameters)
                    actual = candidate(A=tensor, **parameters)
                    torch.cuda.synchronize()
                    _gap_unchanged(guards)
                    _check_alias(actual, tensor)
                    _check_meta_unchanged(tensor, meta_before)
                    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0, equal_nan=True)
                    if not torch.equal(_bits_of(actual), _bits_of(expected)):
                        raise AssertionError("output bits differ from the target reference")
                    finite_orig = ~torch.isnan(orig) & ~torch.isinf(orig)
                    if bool(finite_orig.any().item()):
                        if not torch.equal(_bits_of(actual[finite_orig]), _bits_of(orig[finite_orig])):
                            raise AssertionError("finite/zero elements were not preserved bit-exactly")
                    zero = expected == 0
                    cand_zero_sign = _signbit(actual[zero]).tolist() if bool(zero.any().item()) else []
                    ref_zero_sign = _signbit(expected[zero]).tolist() if bool(zero.any().item()) else []
                    if cand_zero_sign != ref_zero_sign:
                        raise AssertionError("output zero sign bits differ from the target reference")
                    row["passed"] = True
                    row["storage_guards"] = len(guards)
                    row["zero_signbits_match"] = True
                    row["output_zero_signbits"] = cand_zero_sign
                except Exception as exc:  # noqa: BLE001
                    row["passed"] = False
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
    return rows


def run_supplementary(reference, candidate, cases, timing_cases, official_rows):
    """Supplementary ledger of 54 = 18 official-mirror + 18 fresh-stream + 18 nan-parameter."""
    rows = []
    for row in official_rows:
        mirror = dict(row)
        mirror["suite"] = "supplementary"
        mirror["check"] = "official_mirror"
        rows.append(mirror)
    rows.extend(run_fresh_stream(reference, candidate, cases, timing_cases))
    rows.extend(run_nan_parameters(reference, candidate))
    return rows


# ----------------------------------------------------------------- contract checks
def _check_contract_rows(reference, candidate, baseline, baseline_rows, cases):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    def run_impl(x, params=None, tolerance=None, guards=True):
        """Run the candidate on ``x`` with reference + strict checks; return stats."""
        params = params or {}
        tolerance = tolerance or _exact_tolerance()
        orig = x.clone()
        meta_before = _meta(x)
        guard_list = storage_guards({"A": x}) if guards else []
        ref = x.clone()
        reference.run(ref, **params)
        out = candidate(x, **params)
        torch.cuda.synchronize()
        _gap_unchanged(guard_list)
        _check_alias(out, x)
        _check_meta_unchanged(x, meta_before)
        _check_inplace_values(x, ref, orig, tolerance, strict=True, require_mutation=True)
        return {
            "guards": len(guard_list),
            "changed": bool(not torch.equal(_bits_of(x), _bits_of(orig))),
        }

    # 1. in-place alias, metadata preservation, input mutation, gap protection
    try:
        subcases = 0
        for dtype in DTYPES:
            special = torch.tensor(EDGE_VALUES, dtype=dtype, device=DEVICE)
            layouts = {
                "contiguous": special.clone(),
                "transpose": special.unsqueeze(1).expand(7, 3).contiguous().t(),
            }
            base = torch.full((7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = special
            layouts["strided"] = base[..., 0]
            for layout, x in layouts.items():
                info = run_impl(x)
                if not info["changed"]:
                    raise AssertionError(f"input storage was not modified in place for {layout}")
                subcases += 1
        add(
            "inplace_alias_and_metadata", True, dtypes=3, layouts=3, subcases=subcases,
            note="returns an alias of A (identity accepted or equivalent alias view); metadata and gaps unchanged",
        )
    except Exception as exc:  # noqa: BLE001
        add("inplace_alias_and_metadata", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls, idempotent defaults, parameter sequence / no stale caching
    try:
        for dtype in DTYPES:
            # (a) default call twice is idempotent on an already-sanitized tensor
            x = _edge_tensor(dtype, (11, 13))
            orig = x.clone()
            ref = x.clone()
            expected = reference.run(ref)
            out1 = candidate(x)
            torch.cuda.synchronize()
            _check_alias(out1, x)
            _check_inplace_values(x, expected, orig, _exact_tolerance(), strict=True, require_mutation=True)
            first = x.clone()
            out2 = candidate(x)
            torch.cuda.synchronize()
            _check_alias(out2, x)
            if not torch.equal(_bits_of(x), _bits_of(first)):
                raise AssertionError("second default call changed the already-sanitized tensor")
            # (b) interleaved distinct tensors of the same shape
            a = _edge_tensor(dtype, (11, 13))
            a[5, 0] = -0.0
            b = _edge_tensor(dtype, (11, 13))
            a0 = a.clone()
            b0 = b.clone()
            if a.data_ptr() == b.data_ptr():
                raise AssertionError("test tensors unexpectedly share a pointer")
            ref_a = a0.clone()
            ref_b = b0.clone()
            expected_a = reference.run(ref_a)
            expected_b = reference.run(ref_b)
            out_a = candidate(a)
            out_b = candidate(b)
            torch.cuda.synchronize()
            _check_alias(out_a, a)
            _check_alias(out_b, b)
            _check_inplace_values(a, expected_a, a0, _exact_tolerance(), strict=True, require_mutation=True)
            _check_inplace_values(b, expected_b, b0, _exact_tolerance(), strict=True, require_mutation=True)
            out_a2 = candidate(a)
            torch.cuda.synchronize()
            _check_alias(out_a2, a)
            _check_inplace_values(a, expected_a, a0, _exact_tolerance(), strict=True, require_mutation=True)
            _check_inplace_values(b, expected_b, b0, _exact_tolerance(), strict=True, require_mutation=True)
            # (c) parameter sequence on the same storage (contiguous + strided)
            cpu = torch.tensor(
                [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -2.0, 3.0],
                dtype=dtype,
            ).repeat(2, 1)
            for strided in (False, True):
                if strided:
                    base = torch.full((2, 7, 2), 37.0, dtype=dtype, device=DEVICE)
                    tensor = base[..., 0]
                else:
                    tensor = torch.empty_like(cpu, device=DEVICE)
                for name, params in PARAMETER_SETS:
                    tensor.copy_(cpu)
                    info = run_impl(tensor, params=params)
                    if strided and info["guards"] < 1:
                        raise AssertionError(f"expected storage guards for strided parameter set {name}")
            # (d) repeated calls on a strided view keep gaps intact
            base = torch.full((8, 9, 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(_edge_tensor(dtype, (8, 9)))
            orig = view.clone()
            guard_list = storage_guards({"A": view})
            ref = view.clone()
            expected = reference.run(ref)
            out_v1 = candidate(view)
            out_v2 = candidate(view)
            torch.cuda.synchronize()
            _gap_unchanged(guard_list)
            _check_alias(out_v1, view)
            _check_alias(out_v2, view)
            _check_inplace_values(view, expected, orig, _exact_tolerance(), strict=True, require_mutation=True)
        add(
            "repeated_calls_and_parameter_sequence_no_cache", True, dtypes=3,
            parameter_sets=3, layouts_per_parameter_set=2, idempotent_default=True,
            interleaved_distinct_tensors=True, parameter_sequence_reuses_storage=True,
        )
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_and_parameter_sequence_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are written
    try:
        subcases = 0
        for dtype in DTYPES:
            # (a) interleaved last-dim gap: base[..., 0]
            base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(_edge_tensor(dtype, (5, 7)))
            info = run_impl(view)
            if info["guards"] < 1:
                raise AssertionError("expected storage guards for base[..., 0]")
            subcases += 1
            # (b) strided 1-D view: base[1::2]
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_edge_tensor(dtype, (128,)))
            info = run_impl(view1)
            if info["guards"] < 1:
                raise AssertionError("expected storage guards for base[1::2]")
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            view2 = base2[1:8:2, 2:10:2]
            view2.copy_(_edge_tensor(dtype, (4, 4)))
            info = run_impl(view2)
            if info["guards"] < 1:
                raise AssertionError("expected storage guards for slice2d")
            subcases += 1
            # (d) dense transpose: no gap, every logical element must be covered
            transposed = _edge_tensor(dtype, (6, 8)).t()
            run_impl(transposed)
            subcases += 1
            # (e) unaligned storage_offset + stride 2: only logical positions change
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 256:2]
            view3.copy_(_edge_tensor(dtype, (256,)))
            info = run_impl(view3)
            if info["guards"] < 1:
                raise AssertionError("expected storage guards for offset+stride view")
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values, integer boundaries and explicit parameters
    try:
        for dtype in DTYPES:
            finfo = torch.finfo(dtype)
            values = [
                0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0,
                finfo.max, finfo.min, finfo.tiny, -finfo.tiny,
                2.0, -2.0, 0.5, -0.5, 3.0, -3.0, 7.0, -7.0, 1.0e-4, -1.0e-4,
            ]
            contiguous = torch.tensor(values, dtype=dtype, device=DEVICE)
            base = torch.full((len(values), 2), 37.0, dtype=dtype, device=DEVICE)
            strided = base[..., 0]
            for pname, params in PARAMETER_SETS:
                for layout in ("contiguous", "strided"):
                    if layout == "contiguous":
                        x = contiguous.clone()
                    else:
                        strided.copy_(contiguous)
                        x = strided
                    orig = x.clone()
                    meta_before = _meta(x)
                    guard_list = storage_guards({"A": x})
                    ref = x.clone()
                    expected = reference.run(ref, **params)
                    out = candidate(x, **params)
                    torch.cuda.synchronize()
                    _gap_unchanged(guard_list)
                    _check_alias(out, x)
                    _check_meta_unchanged(x, meta_before)
                    _check_inplace_values(
                        x, expected, orig, _exact_tolerance(), strict=True, require_mutation=True,
                    )
                    xf = x.reshape(-1)
                    of = orig.reshape(-1)
                    ef = expected.reshape(-1)
                    finite = ~torch.isnan(of) & ~torch.isinf(of)
                    if bool(finite.any().item()):
                        if not torch.equal(_bits_of(xf[finite]), _bits_of(of[finite])):
                            raise AssertionError(
                                f"finite/zero elements were not preserved bit-exactly for {layout}/{pname}"
                            )
                    nan_pos = torch.isnan(of)
                    pos_pos = of == float("inf")
                    neg_pos = of == float("-inf")
                    if pname == "nonfinite":
                        if not bool(torch.isinf(xf[nan_pos]).all().item()) or not bool((xf[nan_pos] > 0).all().item()):
                            raise AssertionError("nan=inf target was not applied")
                        if not bool((xf[pos_pos] == 0).all().item()) or bool(_signbit(xf[pos_pos]).any().item()):
                            raise AssertionError("posinf=0. target was not applied with a positive zero")
                        if not bool((xf[neg_pos] == 0).all().item()) or not bool(_signbit(xf[neg_pos]).all().item()):
                            raise AssertionError("neginf=-0. target was not applied with a negative zero")
                    zero = ef == 0
                    if bool(zero.any().item()):
                        if not torch.equal(_signbit(xf[zero]), _signbit(ef[zero])):
                            raise AssertionError(
                                f"output zero sign bits differ from target reference for {layout}/{pname}"
                            )
        add(
            "special_values_and_parameters", True, dtypes=3, parameter_sets=3, layouts=2,
            values_per_dtype=21, finite_and_signed_zero_bit_exact=True,
            neginf_negative_zero_sign_preserved=True,
            note="NaN/+inf/-inf targets, integer/finfo boundaries, input +-0 pass-through and neginf=-0. sign are checked",
        )
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_parameters", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars (including 0-d views inside larger storage)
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
            # 0-d contiguous scalars: special and finite
            for value in (float("nan"), float("inf"), float("-inf"), -0.0, 2.5):
                x = torch.tensor(value, dtype=dtype, device=DEVICE)
                orig = x.clone()
                meta_before = _meta(x)
                ref = x.clone()
                expected = reference.run(ref)
                out = candidate(x)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                _check_inplace_values(x, expected, orig, _exact_tolerance(), strict=True, require_mutation=True)
            # 0-d scalar view inside a larger storage: only the selected element changes
            for value in (float("nan"), -0.0, 2.5):
                base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
                base[3] = value
                prefix_before = _bits_of(base[:3])
                suffix_before = _bits_of(base[4:])
                view = base[3]
                orig = view.clone()
                meta_before = _meta(view)
                ref = view.clone()
                expected = reference.run(ref)
                out = candidate(view)
                torch.cuda.synchronize()
                _check_alias(out, view)
                _check_meta_unchanged(view, meta_before)
                _check_inplace_values(view, expected, orig, _exact_tolerance(), strict=True, require_mutation=True)
                if not torch.equal(_bits_of(base[:3]), prefix_before):
                    raise AssertionError("0-d view write escaped into preceding storage")
                if not torch.equal(_bits_of(base[4:]), suffix_before):
                    raise AssertionError("0-d view write escaped into following storage")
        add(
            "empty_and_scalar", True, dtypes=3, empty_shapes=list(empty_shapes),
            scalar_views=True, scalar_specials=5,
        )
    except Exception as exc:  # noqa: BLE001
        add("empty_and_scalar", False, f"{type(exc).__name__}: {exc}")

    # 6. storage offsets / non-16-byte-aligned offsets across dtypes
    try:
        for dtype in DTYPES:
            for offset in ALIGNMENT_OFFSETS:
                base = torch.full((1024 + 16,), 37.0, dtype=dtype, device=DEVICE)
                x = base[offset:offset + 1024]
                x.copy_(_edge_tensor(dtype, (1024,)))
                orig = x.clone()
                meta_before = _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref = x.clone()
                expected = reference.run(ref)
                out = candidate(x)
                torch.cuda.synchronize()
                _check_alias(out, x)
                _check_meta_unchanged(x, meta_before)
                if x.storage_offset() != offset:
                    raise AssertionError("storage_offset changed")
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_inplace_values(x, expected, orig, _exact_tolerance(), strict=True, require_mutation=True)
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_edge_tensor(dtype, (6, 31)))
            info = run_impl(view)
            if info["guards"] < 1:
                raise AssertionError("expected storage guards for 2-D offset slice")
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 1024:2]
            view3.copy_(_edge_tensor(dtype, (1024,)))
            info = run_impl(view3)
            if info["guards"] < 1:
                raise AssertionError("expected storage guards for unaligned offset+stride view")
        add(
            "storage_offset_and_alignment", True, dtypes=3,
            offsets=list(ALIGNMENT_OFFSETS), offset_2d=True, unaligned_strided=True, elements=1024,
        )
    except Exception as exc:  # noqa: BLE001
        add("storage_offset_and_alignment", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default stream is honoured (defaults across dtypes + explicit parameters)
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        stream_id = int(stream.cuda_stream)
        default_id = int(torch.cuda.current_stream().cuda_stream)
        if stream_id == default_id:
            raise AssertionError("failed to create a non-default stream")
        for dtype in DTYPES:
            # defaults on a contiguous special-value tensor
            with torch.cuda.stream(stream):
                x = _edge_tensor(dtype, (8, 17))
                orig = x.clone()
                meta_before = _meta(x)
                ref = x.clone()
                reference.run(ref)
                out = candidate(x)
                # Queued on the caller stream; sync only that stream below.
                cand_snap = x.clone()
                ref_snap = ref.clone()
            stream.synchronize()
            _check_alias(out, x)
            _check_meta_unchanged(x, meta_before)
            _check_inplace_values(cand_snap, ref_snap, orig, _exact_tolerance(), strict=True, require_mutation=True)
            # finite explicit parameters on a strided view with gaps
            with torch.cuda.stream(stream):
                base = torch.full((6, 7, 2), 37.0, dtype=dtype, device=DEVICE)
                view = base[..., 0]
                view.copy_(_edge_tensor(dtype, (6, 7)))
                orig = view.clone()
                meta_before = _meta(view)
                guard_list = storage_guards({"A": view})
                ref = view.clone()
                reference.run(ref, nan=2.5, posinf=3.0, neginf=-4.0)
                out = candidate(view, nan=2.5, posinf=3.0, neginf=-4.0)
                cand_snap = view.clone()
                ref_snap = ref.clone()
            stream.synchronize()
            _gap_unchanged(guard_list)
            _check_alias(out, view)
            _check_meta_unchanged(view, meta_before)
            _check_inplace_values(cand_snap, ref_snap, orig, _exact_tolerance(), strict=True, require_mutation=True)
            # non-finite explicit parameters (nan=inf, posinf=0., neginf=-0.) on a contiguous tensor
            with torch.cuda.stream(stream):
                x2 = _edge_tensor(dtype, (64,))
                orig = x2.clone()
                meta_before = _meta(x2)
                ref = x2.clone()
                reference.run(ref, nan=float("inf"), posinf=0.0, neginf=-0.0)
                out = candidate(x2, nan=float("inf"), posinf=0.0, neginf=-0.0)
                cand_snap = x2.clone()
                ref_snap = ref.clone()
            stream.synchronize()
            _check_alias(out, x2)
            _check_meta_unchanged(x2, meta_before)
            _check_inplace_values(cand_snap, ref_snap, orig, _exact_tolerance(), strict=True, require_mutation=True)
        add(
            "non_default_stream", True, dtypes=3, stream_id=stream_id,
            explicit_params=True, strided=True,
        )
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. every pool baseline (and the control) passes the official 18 cases with
    # the official-contract checks
    try:
        passed_by_baseline = {}
        errors = []
        for name, rows in baseline_rows.items():
            passed = sum(1 for row in rows if row["passed"])
            passed_by_baseline[name] = passed
            if passed != len(cases):
                errors.extend(row for row in rows if not row["passed"])
        if errors:
            raise AssertionError(
                "official cases: "
                + ", ".join(f"{name} {passed}/{len(cases)}" for name, passed in passed_by_baseline.items())
                + f"; first error: {errors[:2]}"
            )
        pool_passed = {name: passed for name, passed in passed_by_baseline.items() if name != "native_aten_control"}
        add(
            "baseline_sanity", True,
            passed_by_baseline=pool_passed, total=len(cases),
        )
    except Exception as exc:  # noqa: BLE001
        add("baseline_sanity", False, f"{type(exc).__name__}: {exc}")

    return rows


# ----------------------------------------------------------------- timing
def timing_iters(numel):
    for limit, iters in TIMING_ITERS_BY_NUMEL:
        if numel <= limit:
            return iters
    return TIMING_ITERS_LARGE


def _batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def interleaved_timing(candidate_run, baselines, controls, reference_module, inputs, case):
    """Interleaved full-call timing in one process, stream and clock state.

    Every implementation (candidate, pool baselines, controls) gets its own
    copy of the case inputs and the same full-call timing scope.  Each is
    verified once, warmed up for the same wall time, then measured in
    ``TIMING_ROUNDS`` rounds of batched CUDA-event samples with the starting
    order rotated per round so no implementation is systematically favoured by
    order or clock drift.  Per-implementation latency is the median of the
    nine round samples.  ``baseline_ms`` is the per-case minimum over the pool
    baselines; controls never enter it.
    """
    tol = case["tolerance"]
    cand_args = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    base_args = []
    for name, label, fn in baselines:
        base_args.append(
            (
                name,
                label,
                fn,
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()},
                name != "flag_gems",
            )
        )
    control_args = []
    for name, label, fn in controls:
        control_args.append(
            (
                name,
                label,
                fn,
                {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()},
                name != "native_aten_control",
            )
        )
    # Validation before timing: candidate strict vs reference; pool baselines
    # and controls at the frozen official tolerance.
    expected_args = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    expected = reference_module.run(**expected_args)
    torch.cuda.synchronize()
    out = candidate_run(**cand_args)
    _check_alias(out, cand_args["A"])
    _check_inplace_values(
        cand_args["A"], expected, inputs["A"],
        {"atol": 0.0, "rtol": 0.0, "equal_nan": True},
        strict=True, require_mutation=False,
    )
    for name, _label, fn, args, strict in base_args + control_args:
        out = fn(**args)
        _check_alias(out, args["A"])
        _check_inplace_values(args["A"], expected, inputs["A"], tol, strict=strict, require_mutation=False)
        if strict:
            # strict=False is only for the FlagGems pool entry; native+control
            # are held to bit-exact non-NaN replacement + finite pass-through.
            pass
    torch.cuda.synchronize()

    impls = [("candidate", candidate_run, cand_args)]
    for name, _label, fn, args, _strict in base_args:
        impls.append((name, fn, args))
    for name, _label, fn, args, _strict in control_args:
        impls.append((name, fn, args))

    # Equal warmup wall time per implementation before any measurement.
    warmup_s = WARMUP_MS / 1000.0
    for _name, fn, args in impls:
        deadline = time.perf_counter() + warmup_s
        while time.perf_counter() < deadline:
            fn(**args)
    torch.cuda.synchronize()

    iters = timing_iters(inputs["A"].numel())
    stream = torch.cuda.current_stream(DEVICE_INDEX)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {name: [] for name, _fn, _args in impls}
    for round_index in range(TIMING_ROUNDS):
        shift = round_index % len(impls)
        order = impls[shift:] + impls[:shift]
        for name, fn, args in order:
            start.record(stream)
            for _ in range(iters):
                fn(**args)
            end.record(stream)
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / iters)

    trials = {name: sorted(values) for name, values in samples.items()}
    medians = {name: values[len(values) // 2] for name, values in trials.items()}
    pool_names = [entry[0] for entry in base_args]
    control_names = [entry[0] for entry in control_args]
    base_ms = {name: medians[name] for name in pool_names}
    baseline_ms = min(base_ms.values())
    baseline_name = min(base_ms, key=base_ms.get)
    control_ms = {entry[0]: medians[entry[0]] for entry in control_args}
    return dict(
        cand_ms=medians["candidate"],
        baseline_ms=baseline_ms,
        baseline_name=baseline_name,
        baseline_ms_by_name=base_ms,
        control_ms_by_name=control_ms,
        cand_trials_ms=trials["candidate"],
        baseline_trials_ms={name: trials[name] for name in pool_names},
        control_trials_ms={name: trials[name] for name in control_names},
        iters=iters,
        rounds=TIMING_ROUNDS,
        warmup_ms=WARMUP_MS,
    )


def _baseline_summary(baseline, baseline_rows, cases, identity):
    passed_by_baseline = {
        name: sum(1 for row in rows if row["passed"]) for name, rows in baseline_rows.items()
    }
    total = sum(len(rows) for rows in baseline_rows.values())
    passed = sum(passed_by_baseline.values())
    labels = {
        "native_tensor": "native_tensor",
        "native_torch": "native_torch",
        "flag_gems": "flag_gems",
        "native_aten_control": "native_aten_control",
    }
    return {
        **identity,
        "passed": passed,
        "total": total,
        "baselines": {
            name: {
                "label": str(getattr(baseline, {
                    "native_tensor": "NATIVE_TENSOR_LABEL",
                    "native_torch": "NATIVE_TORCH_LABEL",
                    "flag_gems": "FLAG_GEMS_LABEL",
                    "native_aten_control": "NATIVE_ATEN_LABEL",
                }[name], name)),
                "passed": passed_by_baseline.get(name, 0),
                "total": len(cases),
            }
            for name in passed_by_baseline
        },
        "passed_by_baseline": passed_by_baseline,
        "cudnn": dict(getattr(baseline, "CUDNN_UNAVAILABLE", {})),
    }


def _collect_failures(official, supplementary, contract, baseline_rows):
    failures = [row for row in official + supplementary if not row["passed"]]
    failures += [row for row in contract if not row["passed"]]
    for name, rows in baseline_rows.items():
        failures += [dict(row, suite=f"baseline_{name}") for row in rows if not row["passed"]]
    return failures


def _summaries(cases, official, supplementary, contract, baseline_rows, baseline):
    identity = baseline_identity(baseline)
    breakdown = {
        "official_mirror": sum(1 for row in supplementary if row.get("check") == "official_mirror"),
        "fresh_stream": sum(1 for row in supplementary if row.get("check") == "fresh_input_and_stream"),
        "nan_parameters": sum(1 for row in supplementary if row.get("check") == "nan_to_num_parameters"),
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


def _baseline_defs(baseline):
    """Pool baselines (validated on official cases) and controls."""
    pool = (
        ("native_tensor", "NATIVE_TENSOR_LABEL", getattr(baseline, "native_tensor_run", None)),
        ("native_torch", "NATIVE_TORCH_LABEL", getattr(baseline, "native_torch_run", None)),
        ("flag_gems", "FLAG_GEMS_LABEL", getattr(baseline, "flag_gems_run", None)),
    )
    for name, _attr, fn in pool:
        if not callable(fn):
            raise RuntimeError(f"baseline.py must define callable {name} entry")
    controls = (
        ("native_aten_control", "NATIVE_ATEN_LABEL", getattr(baseline, "native_aten_control", None)),
    )
    controls = tuple(entry for entry in controls if callable(entry[2]))
    return (
        tuple((name, str(getattr(baseline, attr, name)), fn) for name, attr, fn in pool),
        controls,
    )


def _baseline_rows(reference, baseline, cases):
    baselines, controls = _baseline_defs(baseline)
    rows = {}
    for name, _label, fn in baselines:
        strict = name != "flag_gems"
        rows[name] = [
            check_case(reference, case, f"baseline_{name}", fn, label=name, strict=strict, require_mutation=True)
            for case in cases
        ]
    for name, _label, fn in controls:
        rows[name] = [
            check_case(reference, case, f"baseline_{name}", fn, label=name, strict=True, require_mutation=True)
            for case in cases
        ]
    return rows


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
        "reference_kind": identity["oracle_kind"],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {
            "passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
            "fresh_stream": FRESH_STREAM, "nan_parameters": ADDITIONAL, "additional": ADDITIONAL,
        },
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {
            **identity, "passed": 0, "total": 0,
        },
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

    baseline_rows = _baseline_rows(reference, baseline, cases)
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
    result["checks"] = {
        "official": {"status": "passed" if result["official"]["passed"] == len(cases) else "failed",
                     "passed": result["official"]["passed"], "total": len(cases)},
        "supplementary": {"status": "passed" if result["supplementary"]["passed"] == len(supplementary) else "failed",
                          "passed": result["supplementary"]["passed"], "total": len(supplementary)},
        "contract": {"status": "passed" if result["contract_checks"]["passed"] == len(contract) else "failed",
                     "passed": result["contract_checks"]["passed"], "total": len(contract)},
        **{
            f"baseline_{name}": {
                "status": "passed" if passed == len(cases) else "failed",
                "passed": passed, "total": len(cases),
            }
            for name, passed in result["baseline"]["passed_by_baseline"].items()
        },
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


def _fail_evaluate(output, result, message, reason):
    result["status"] = "failed"
    result["full_passed"] = False
    result["error"] = message
    result["reason"] = reason
    write_json(Path(output) / "result.json", result)
    print("[evaluate] " + message)


def run_evaluate(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    identity = baseline_identity(baseline)
    baselines, controls = _baseline_defs(baseline)
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "cases": [],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {
            "passed": 0, "total": SUPPLEMENTARY, "official_mirror": len(cases),
            "fresh_stream": FRESH_STREAM, "nan_parameters": ADDITIONAL, "additional": ADDITIONAL,
        },
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {
            **identity, "passed": 0, "total": 0,
        },
        "timed_cases": 0,
        "timing": [],
        "timing_boundary": "explicit_oracle" if TIMING_EXPLICIT_ORACLE_BOUNDARY else "defaults",
        "reference_kind": identity["oracle_kind"],
        "source_sha256": sha256_file(source_path),
        "failed_cases": [],
        **device_info(),
    }
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["failed_cases"] = [{"case_id": None, "suite": "load", "error": result["error"]}]
        _fail_evaluate(args.output, result, result["error"], "task evaluator: candidate load failure")
        return 1

    baseline_rows = _baseline_rows(reference, baseline, cases)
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
        result["checks"] = {
            "official": {
                "status": "passed" if result["official"]["passed"] == len(cases) else "failed",
                "passed": result["official"]["passed"], "total": len(cases),
            },
            "supplementary": {
                "status": "passed" if result["supplementary"]["passed"] == len(supplementary) else "failed",
                "passed": result["supplementary"]["passed"], "total": len(supplementary),
            },
            "contract": {
                "status": "passed" if result["contract_checks"]["passed"] == len(contract) else "failed",
                "passed": result["contract_checks"]["passed"], "total": len(contract),
            },
            **{
                f"baseline_{name}": {
                    "status": "passed" if passed == len(cases) else "failed",
                    "passed": passed, "total": len(cases),
                }
                for name, passed in result["baseline"]["passed_by_baseline"].items()
            },
            "task_evaluate": {"status": "failed"},
        }
        _fail_evaluate(
            args.output, result,
            f"correctness or contract check failed: {json.dumps(failures)[:1200]}",
            "task evaluator: correctness/contract failure",
        )
        return 1

    per_case = []
    try:
        for case in timing_cases:
            spec = case["inputs"]["spec"]
            tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
            # Reference expectation from a dedicated fresh input.
            ref_inputs = reference.gen_inputs(case, DEVICE)
            reference.run(**ref_inputs)
            torch.cuda.synchronize()
            timing_inputs = reference.gen_inputs(case, DEVICE)
            numel = int(timing_inputs["A"].numel())
            tolerance_exact = {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
            # Validate candidate, every pool baseline and the control on fresh
            # inputs before timing.  Timing inputs contain no NaN/inf, so the
            # reference output equals the input and mutation is NOT required
            # here.  Candidate is strict; pool baselines/control at the frozen
            # official tolerance (FlagGems pool entry included).
            probe_specs = [("candidate", candidate, True)]
            probe_specs += [(name, fn, name != "flag_gems") for name, _label, fn in baselines]
            probe_specs += [(name, fn, name != "native_aten_control") for name, _label, fn in controls]
            for label, fn, strict in probe_specs:
                try:
                    probe_inputs = reference.gen_inputs(case, DEVICE)
                    probe = probe_inputs["A"]
                    orig = probe.clone()
                    meta_before = _meta(probe)
                    out = fn(**probe_inputs)
                    torch.cuda.synchronize()
                    _check_alias(out, probe)
                    _check_meta_unchanged(probe, meta_before)
                    _check_inplace_values(
                        probe, ref_inputs["A"], orig,
                        tolerance_exact if strict else tolerance,
                        strict=strict, require_mutation=False,
                    )
                except Exception as exc:  # noqa: BLE001
                    message = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                    _fail_evaluate(
                        args.output, result, message,
                        "task evaluator: timed-input validation failure",
                    )
                    return 1
            timing = interleaved_timing(
                candidate, baselines, controls, reference, timing_inputs, case
            )
            cand_ms = timing["cand_ms"]
            baseline_ms = timing["baseline_ms"]
            ratio = baseline_ms / cand_ms if cand_ms > 0 else 0.0
            base_ms = timing["baseline_ms_by_name"]
            row = {
                "name": case.get("name"),
                "dtype": spec.get("dtype"),
                "shape": spec.get("shape"),
                "numel": numel,
                "iters": timing["iters"],
                "rounds": timing["rounds"],
                "warmup_ms": timing["warmup_ms"],
                "tolerance": tolerance,
                "baseline_ms": round(baseline_ms, 6),
                "candidate_ms": round(cand_ms, 6),
                "speedup": round(ratio, 4),
                "baseline_source": timing["baseline_name"],
                "pool_ms": {name: round(value, 6) for name, value in base_ms.items()},
                "pool_speedup": {
                    name: round((value / cand_ms if cand_ms > 0 else 0.0), 4)
                    for name, value in base_ms.items()
                },
                "control_ms": {name: round(value, 6) for name, value in timing["control_ms_by_name"].items()},
                "control_speedup": {
                    name: round((value / cand_ms if cand_ms > 0 else 0.0), 4)
                    for name, value in timing["control_ms_by_name"].items()
                },
                "samples": {
                    "candidate_ms": [round(v, 6) for v in timing["cand_trials_ms"]],
                    **{
                        f"{name}_ms": [round(v, 6) for v in values]
                        for name, values in timing["baseline_trials_ms"].items()
                    },
                    **{
                        f"{name}_ms": [round(v, 6) for v in values]
                        for name, values in timing["control_trials_ms"].items()
                    },
                },
                "_ratio": ratio,
            }
            for name, value in base_ms.items():
                row[f"_{name}_ratio"] = value / cand_ms if cand_ms > 0 else 0.0
            per_case.append(row)
            print(
                f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} shape={spec.get('shape')} numel={numel} "
                f"iters={timing['iters']} "
                + " ".join(f"{name}={value*1000:.2f}us" for name, value in base_ms.items())
                + f" cand={cand_ms*1000:.2f}us baseline={baseline_ms*1000:.2f}us({timing['baseline_name']}) "
                f"speedup={ratio:.3f}"
            )
    except Exception as exc:  # noqa: BLE001
        message = f"timing loop failed: {type(exc).__name__}: {exc}"
        result["timing"] = []
        result["timed_cases"] = 0
        _fail_evaluate(args.output, result, message, "task evaluator: timing failure")
        return 1

    ratios = [row.pop("_ratio") for row in per_case]
    pool_ratios = {name: [] for name, _label, _fn in baselines}
    for row in per_case:
        for name in pool_ratios:
            pool_ratios[name].append(row.pop(f"_{name}_ratio"))
    if not ratios or any(not math.isfinite(value) or value <= 0 for value in ratios):
        message = f"non-finite or zero per-case speedup ratios: {ratios}"
        result["timing"] = per_case
        _fail_evaluate(args.output, result, message, "task evaluator: invalid timing ratios")
        return 1
    raw_score = math.exp(sum(math.log(value) for value in ratios) / len(ratios))
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["raw_score"] = round(raw_score, 6)
    result["score"] = round(raw_score, 4)
    result["min_speedup"] = round(min(ratios), 6)
    result["max_speedup"] = round(max(ratios), 6)
    result["pool_geo_mean"] = {
        name: round(math.exp(sum(math.log(v) for v in values) / len(values)), 4)
        for name, values in pool_ratios.items()
    }
    result["checks"] = {
        "official": {"status": "passed", "passed": result["official"]["passed"], "total": result["official"]["total"]},
        "supplementary": {"status": "passed", "passed": result["supplementary"]["passed"], "total": result["supplementary"]["total"]},
        "contract": {"status": "passed", "passed": result["contract_checks"]["passed"], "total": result["contract_checks"]["total"]},
        **{
            f"baseline_{name}": {
                "status": "passed" if passed == len(cases) else "failed",
                "passed": passed, "total": len(cases),
            }
            for name, passed in result["baseline"]["passed_by_baseline"].items()
        },
        "task_evaluate": {"status": "passed"},
    }
    result["status"] = "passed"
    result["full_passed"] = True
    write_json(Path(args.output) / "result.json", result)
    print(
        f"[evaluate] SUMMARY status=passed score={result['score']} raw_score={result['raw_score']} "
        f"min_speedup={result['min_speedup']} timed_cases={result['timed_cases']}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description="nan_to_num_ trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for nan_to_num_ task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
