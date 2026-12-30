#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``hardshrink_backward`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract (copied from the frozen delivered ``operators/hardshrink_backward``):
  * API: ``run(grad_out, self_t, lambd=0.5) -> out`` is **out-of-place**: it
    returns a newly allocated dense contiguous tensor with ``grad_out.shape``
    and dtype; neither input is mutated and the output aliases neither input.
  * Semantics: ``out = grad_out`` where ``|self_t| > lambd`` (strict; equality
    is zero) and ``0.0`` where ``|self_t| <= lambd``; NaN / +inf / -inf in
    ``self_t`` pass the gradient through unchanged.  Non-NaN elements must be
    bit-exact versus the reference on every candidate check.
  * Inputs: ``grad_out`` and ``self_t`` may have independent layouts
    (contiguous, ``base[..., 0]`` strided, transpose, offset slices, ...);
    the output is always dense contiguous.  Empty tensors return an empty
    tensor of the same shape/device/dtype; 0-d scalars are supported; any
    storage_offset (including non-16-byte-aligned offsets) is supported; the
    current stream (including a non-default caller stream) must be honoured.
  * Correctness oracle: ``reference.py`` (the delivered oracle's input
    generation + ``torch.ops.aten.hardshrink_backward`` on the target).  The
    delivered ``gen_inputs`` returns ``dict(grad_out=..., self_t=..., lambd=0.5)``;
    official/contract calls invoke ``fn(**inputs)``.  Note that the six official
    ``shape == [1]`` cases have ``numel == 1 < 7`` so the frozen oracle skips the
    special-value overwrite; the other 12 official cases contain
    ``[0., -0., nan, inf, -inf, -1., 1.]`` in their first 7 logical elements of
    ``self_t``.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    two pinned full-call implementations:
      1. native torch ``torch.ops.aten.hardshrink_backward`` (the same entry as
         the delivered oracle; ATen native CUDA/HIP out-of-place elementwise
         kernel, the high-performance vendor counterpart on this backend; cuDNN
         has no hardshrink_backward API), and
      2. pinned FlagGems ``hardshrink_backward`` (FlagGems master
         ``28edd388`` ``ops/hardshrink_backward.py``, ordinary Triton metacall,
         fp32-staged masked kernel; the container's FlagGems 5.4.0 does not
         ship this operator).
    The evaluator validates both baselines on every official correctness case
    (official contract tolerance level, alias/mutation and out-of-place
    checks), then for every timing case times candidate, native and FlagGems
    interleaved (plus a native_aten grad_input control) with the same event
    protocol on independent mutable input tensors and uses
    ``baseline_ms = min(native_ms, flag_gems_ms)``; the score is the geometric
    mean of ``baseline_ms / candidate_ms`` over the 12 official timing cases.

The supplementary ledger mirrors the retained delivery evidence count (54 =
18 official-mirror + 18 fresh-stream + 18 lambd-parameter rows); the contract
rows cover 8 independent checks (alias/out-of-place, repeated calls/no cache,
strided gap protection, special values, empty/scalar, storage offsets,
non-default stream, baseline sanity).  Scores are
``dcu_hardshrink_backward__best_of_native_torch_flag_gems_5.4.0``-series only
(Hygon BW1000 DCU, torch 2.9.0); never compare with CANN/Ascend, NVIDIA, or
other reference_kind records.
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
TOKENS = ("run", "hardshrink_backward")
DTYPES = (torch.float16, torch.bfloat16, torch.float32)
DTYPE_NAMES = ("float16", "bfloat16", "float32")
OFFICIAL = 18
FRESH_STREAM = 18
LAMBD_PARAMS = 18
SUPPLEMENTARY = OFFICIAL + FRESH_STREAM + LAMBD_PARAMS  # 54 retained-equivalent items
CONTRACT = 8
ALIGNMENT_OFFSETS = (0, 1, 3, 7, 8)
LAMBDA_SETS = (
    ("defaults", 0.5),
    ("lambd_0", 0.0),
    ("lambd_1", 1.0),
)
EDGE_VALUES = (0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0)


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
    module = load_module("hsb_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(grad_out, self_t, lambd=0.5)")
    if not callable(getattr(module, "gen_inputs", None)):
        raise RuntimeError("reference.py must define callable gen_inputs(ctx, device)")
    operator = getattr(module, "OPERATOR", "hardshrink_backward")
    if operator != "hardshrink_backward":
        raise RuntimeError(f"reference.py OPERATOR must be 'hardshrink_backward', got {operator!r}")
    return module


def load_baseline():
    module = load_module("hsb_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(grad_out, self_t, lambd=0.5)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("hsb_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(grad_out, self_t, lambd=0.5)")
    return func


def baseline_identity(baseline):
    identity = {
        "kind": str(getattr(baseline, "BASELINE_KIND", "dcu_hardshrink_backward__best_of_native_torch_flag_gems_5.4.0")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native torch + FlagGems hardshrink_backward full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_hardshrink_backward__pytorch_v1")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native torch aten.hardshrink_backward")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems hardshrink_backward")),
    }
    control = getattr(baseline, "native_aten_run", None)
    if callable(control):
        identity["native_aten_label"] = str(
            getattr(baseline, "NATIVE_ATEN_LABEL", "control: torch.ops.aten.hardshrink_backward.grad_input")
        )
    return identity


def _int_lane(dtype):
    size = torch.empty(0, dtype=dtype).element_size()
    return {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]


def _bits_of(t):
    """CPU integer-lane bit pattern of ``t``'s logical elements (bitwise compare)."""
    t = t.detach()
    lane = _int_lane(t.dtype)
    return t.contiguous().cpu().reshape(-1).view(lane).clone()


def _signbit(t):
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
    """Build the frozen-case inputs exactly like the delivered oracle."""
    return reference.gen_inputs(case, DEVICE)


def storage_guards(inputs):
    """Sentinel-fill the storage gaps of small non-contiguous views.

    Mirrors the retained delivery checker: every storage position of a
    non-contiguous view that is *not* one of its logical elements is filled with
    a sentinel (37) and snapshotted bitwise.  The gaps must be untouched after
    a call.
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
        storage[gap] = 37
        guards.append((name, storage, gap, _bits_of(storage[gap])))
    return guards


def _gap_unchanged(guards):
    for name, storage, gap, before in guards:
        if not torch.equal(_bits_of(storage[gap]), before):
            raise AssertionError(f"storage gap outside the logical elements was modified ({name})")


def _check_out_tensor(out, grad_out, self_t):
    """``hardshrink_backward`` returns a NEW dense contiguous tensor."""
    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if tuple(out.shape) != tuple(grad_out.shape):
        raise AssertionError(f"output shape mismatch: {tuple(out.shape)} != {tuple(grad_out.shape)}")
    if out.dtype != grad_out.dtype or out.device != grad_out.device:
        raise AssertionError("output dtype/device mismatch")
    if grad_out.numel() > 0:
        g_ptr = grad_out.data_ptr()
        x_ptr = self_t.data_ptr()
        o_ptr = out.data_ptr()
        if o_ptr == g_ptr or o_ptr == x_ptr:
            raise AssertionError("output must be a new tensor, not an alias of an input")
        if torch._C._is_alias_of(out, grad_out) or torch._C._is_alias_of(out, self_t):
            raise AssertionError("output aliases an input")
        if out.untyped_storage().data_ptr() in (
            grad_out.untyped_storage().data_ptr(),
            self_t.untyped_storage().data_ptr(),
        ):
            raise AssertionError("output shares an input's storage")
    if not out.is_contiguous():
        raise AssertionError("output must be dense contiguous")


def _check_outplace_values(grad_out, self_t, out, ref_out, tolerance):
    """Bit-exact non-NaN match against the reference, plus contract semantics.

    NaN *positions*: where the reference is non-NaN the candidate must be
    non-NaN; NaN payload/sign of the ATen kernel is unspecified and a NaN
    candidate element is only required to be NaN at a NaN reference position
    (``assert_close(equal_nan=True)`` enforces NaN == NaN there).  All
    non-NaN elements must match bit-exactly.
    """
    a = out.reshape(-1)
    r = ref_out.reshape(-1)
    atol = float(tolerance.get("atol", 0.0))
    rtol = float(tolerance.get("rtol", 0.0))
    # ``assert_close(equal_nan=True)`` enforces: NaN masks are equal, every
    # non-NaN element is within atol/rtol, and infinities match by position and
    # sign (it never treats NaN as equal to a non-NaN value).  The candidate
    # then has to agree bit-exactly on every non-NaN element; NaN payload/sign
    # of the ATen kernel is unspecified and is not compared.
    torch.testing.assert_close(a, r, atol=atol, rtol=rtol, equal_nan=True)
    nonnan = ~torch.isnan(r)
    if bool(nonnan.any().item()):
        if not torch.equal(_bits_of(a[nonnan]), _bits_of(r[nonnan])):
            raise AssertionError("non-NaN output bits differ from the reference")
        if not torch.equal(a[nonnan], r[nonnan]):
            raise AssertionError("non-NaN output values differ from the reference")


def _check_inputs_untouched(grad_out, self_t, orig_g, orig_x):
    if grad_out.numel() > 0 and not torch.equal(_bits_of(grad_out), orig_g):
        raise AssertionError("grad_out was mutated")
    if self_t.numel() > 0 and not torch.equal(_bits_of(self_t), orig_x):
        raise AssertionError("self_t was mutated")


# ----------------------------------------------------------------- correctness
def check_case(reference, case, suite, fn, label="candidate"):
    """Run one frozen-contract case with fresh inputs for reference and impl."""
    tolerance = case.get("tolerance") or {"atol": 0.0, "rtol": 0.0, "equal_nan": True}
    row = {"case_id": case.get("name"), "suite": suite, "label": label, "tolerance": tolerance}
    try:
        ref_in = make_input(reference, case)
        cand_in = make_input(reference, case)
        orig_g = _bits_of(cand_in["grad_out"])
        orig_x = _bits_of(cand_in["self_t"])
        meta_g = _meta(cand_in["grad_out"])
        meta_x = _meta(cand_in["self_t"])
        guards = storage_guards({"grad_out": cand_in["grad_out"], "self_t": cand_in["self_t"]})
        ref_out = reference.run(**ref_in)
        torch.cuda.synchronize()
        if ref_out.data_ptr() in (ref_in["grad_out"].data_ptr(), ref_in["self_t"].data_ptr()):
            raise AssertionError("reference oracle aliased an input")
        out = fn(**cand_in)
        torch.cuda.synchronize()
        _gap_unchanged(guards)
        _check_meta_unchanged(cand_in["grad_out"], meta_g)
        _check_meta_unchanged(cand_in["self_t"], meta_x)
        _check_inputs_untouched(cand_in["grad_out"], cand_in["self_t"], orig_g, orig_x)
        _check_out_tensor(out, cand_in["grad_out"], cand_in["self_t"])
        _check_outplace_values(cand_in["grad_out"], cand_in["self_t"], out, ref_out, tolerance)
        row["passed"] = True
        row["storage_guards"] = len(guards)
        row["out_contiguous"] = True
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


def _invoke(fn, grad_out, self_t, lambd):
    """Call an implementation through the frozen keyword boundary."""
    return fn(grad_out=grad_out, self_t=self_t, lambd=lambd)


def run_fresh_stream(reference, candidate, cases, timing_cases):
    """Representative cases x 2 streams (current + non-default), fresh seeds."""
    streams = [torch.cuda.current_stream(), torch.cuda.Stream(device=DEVICE_INDEX)]
    representative = {}
    for case in cases:
        spec = case.get("inputs", {}).get("spec", {})
        key = (spec.get("dtype", "unknown"), bool(spec.get("strided")), spec.get("special", False))
        representative.setdefault(key, case)
    for case in reversed(timing_cases):
        spec = case.get("inputs", {}).get("spec", {})
        representative.setdefault((spec.get("dtype", "unknown"), "large"), case)
    rows = []
    for case in list(representative.values())[:9]:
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
                    orig_g = _bits_of(cand_in["grad_out"])
                    orig_x = _bits_of(cand_in["self_t"])
                    meta_g = _meta(cand_in["grad_out"])
                    meta_x = _meta(cand_in["self_t"])
                    guards = storage_guards({"grad_out": cand_in["grad_out"], "self_t": cand_in["self_t"]})
                    ref_out = reference.run(**ref_in)
                    out = _invoke(candidate, cand_in["grad_out"], cand_in["self_t"], cand_in["lambd"])
                    # Snapshots queued on the caller stream: if the candidate
                    # launched elsewhere the ordering is not repaired by a global sync.
                    cand_snap = out.clone()
                stream.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(cand_in["grad_out"], meta_g)
                _check_meta_unchanged(cand_in["self_t"], meta_x)
                _check_inputs_untouched(cand_in["grad_out"], cand_in["self_t"], orig_g, orig_x)
                _check_out_tensor(out, cand_in["grad_out"], cand_in["self_t"])
                _check_outplace_values(cand_in["grad_out"], cand_in["self_t"], cand_snap, ref_out, tolerance)
                row["passed"] = True
                row["storage_guards"] = len(guards)
            except Exception as exc:  # noqa: BLE001
                row["passed"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def run_lambd_params(reference, candidate, cases):
    """18 lambda-parameter rows: 3 dtypes x 2 layouts x 3 lambd values."""
    rows = []
    for dtype_name in DTYPE_NAMES:
        dtype = getattr(torch, dtype_name)
        # pick the biggest official non-special shape for this dtype
        base = _make_base(dtype, (33, 17), 88001)
        for layout in ("contiguous", "strided"):
            if layout == "contiguous":
                g = _make_base(dtype, (33, 17), 88002)
                x = base.clone()
            else:
                gb = torch.empty((33, 17, 2), dtype=dtype, device=DEVICE)
                gb[..., 0] = _make_base(dtype, (33, 17), 88003)
                g = gb[..., 0]
                xb = torch.empty((33, 17, 2), dtype=dtype, device=DEVICE)
                xb[..., 0] = base.clone()
                x = xb[..., 0]
            # make boundary values sit exactly on +-lambd and around it
            w = x.view(-1)
            w[0] = 0.5
            w[1] = -0.5
            w[2] = 0.0
            w[3] = 1.0
            w[4] = -1.0
            w[5] = float("nan")
            w[6] = float("inf")
            w[7] = float("-inf")
            for name, lambd in LAMBDA_SETS:
                row = {
                    "case_id": f"lambd-{dtype_name}-{layout}-{name}",
                    "suite": "supplementary",
                    "check": "lambd_parameter",
                    "lambd": lambd,
                }
                try:
                    g0 = g.clone()
                    x0 = x.clone()
                    orig_g = _bits_of(g)
                    orig_x = _bits_of(x)
                    meta_g = _meta(g)
                    meta_x = _meta(x)
                    guards = storage_guards({"grad_out": g, "self_t": x})
                    ref_out = reference.run(g0, x0, lambd)
                    torch.cuda.synchronize()
                    out = _invoke(candidate, g, x, lambd)
                    torch.cuda.synchronize()
                    _gap_unchanged(guards)
                    _check_meta_unchanged(g, meta_g)
                    _check_meta_unchanged(x, meta_x)
                    _check_inputs_untouched(g, x, orig_g, orig_x)
                    _check_out_tensor(out, g, x)
                    _check_outplace_values(g, x, out, ref_out, _exact_tolerance())
                    row["passed"] = True
                except Exception as exc:  # noqa: BLE001
                    row["passed"] = False
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
    return rows


def run_supplementary(reference, candidate, cases, timing_cases, official_rows):
    """Supplementary ledger of 54 = 18 official-mirror + 18 fresh-stream + 18 lambd."""
    rows = []
    for row in official_rows:
        mirror = dict(row)
        mirror["suite"] = "supplementary"
        mirror["check"] = "official_mirror"
        rows.append(mirror)
    rows.extend(run_fresh_stream(reference, candidate, cases, timing_cases))
    rows.extend(run_lambd_params(reference, candidate, cases))
    return rows


# ----------------------------------------------------------------- contract checks
def _check_contract_rows(reference, candidate, baseline, baseline_rows, cases):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. out-of-place alias, metadata preservation, inputs untouched
    try:
        for dtype in DTYPES:
            layouts = {
                "contiguous": (
                    _make_base(dtype, (7, 9), 7101),
                    _make_base(dtype, (7, 9), 7102),
                ),
                "transpose_grad": (
                    _make_base(dtype, (9, 7), 7103).t(),
                    _make_base(dtype, (7, 9), 7104),
                ),
                "strided_self": (
                    _make_base(dtype, (6, 7), 7105),
                    torch.empty((6, 7, 2), dtype=dtype, device=DEVICE)[..., 0],
                ),
            }
            layouts["strided_self"][1].copy_(_make_base(dtype, (6, 7), 7106))
            for layout, (g, x) in layouts.items():
                orig_g = _bits_of(g)
                orig_x = _bits_of(x)
                meta_g = _meta(g)
                meta_x = _meta(x)
                guards = storage_guards({"grad_out": g, "self_t": x})
                g0 = g.clone()
                x0 = x.clone()
                ref_out = reference.run(g0, x0, 0.5)
                torch.cuda.synchronize()
                out = _invoke(candidate, g, x, 0.5)
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(g, meta_g)
                _check_meta_unchanged(x, meta_x)
                _check_inputs_untouched(g, x, orig_g, orig_x)
                _check_out_tensor(out, g, x)
                _check_outplace_values(g, x, out, ref_out, _exact_tolerance())
        add("outplace_alias_and_inputs_untouched", True, dtypes=3, layouts=3,
            note="output is a new dense contiguous tensor; inputs are not mutated; metadata/gaps unchanged")
    except Exception as exc:  # noqa: BLE001
        add("outplace_alias_and_inputs_untouched", False, f"{type(exc).__name__}: {exc}")

    # 2. repeated calls / no stale caching
    try:
        g = _make_base(torch.float32, (17, 33), 7200)
        x = _make_base(torch.float32, (17, 33), 7201)
        g0, x0 = g.clone(), x.clone()
        out1 = _invoke(candidate, g, x, 0.5)
        torch.cuda.synchronize()
        _check_out_tensor(out1, g, x)
        ref = reference.run(g0, x0, 0.5)
        torch.cuda.synchronize()
        _check_outplace_values(g, x, out1, ref, _exact_tolerance())
        if not torch.equal(_bits_of(g), _bits_of(g0)) or not torch.equal(_bits_of(x), _bits_of(x0)):
            raise AssertionError("inputs changed across repeated calls")
        out2 = _invoke(candidate, g, x, 0.5)
        torch.cuda.synchronize()
        _check_out_tensor(out2, g, x)
        _check_outplace_values(g, x, out2, ref, _exact_tolerance())
        # interleaved calls on different tensors with same shape
        ga = _make_base(torch.float32, (17, 33), 7202)
        xa = _make_base(torch.float32, (17, 33), 7203)
        gb = _make_base(torch.float32, (17, 33), 7204)
        xb = _make_base(torch.float32, (17, 33), 7205)
        ra = reference.run(ga.clone(), xa.clone(), 0.5)
        rb = reference.run(gb.clone(), xb.clone(), 0.5)
        torch.cuda.synchronize()
        oa = _invoke(candidate, ga, xa, 0.5)
        ob = _invoke(candidate, gb, xb, 0.5)
        torch.cuda.synchronize()
        _check_outplace_values(ga, xa, oa, ra, _exact_tolerance())
        _check_outplace_values(gb, xb, ob, rb, _exact_tolerance())
        if oa.data_ptr() == ob.data_ptr():
            raise AssertionError("distinct calls unexpectedly reused the same output buffer")
        add("repeated_calls_no_cache", True, calls_per_tensor=2, distinct_tensors=2)
    except Exception as exc:  # noqa: BLE001
        add("repeated_calls_no_cache", False, f"{type(exc).__name__}: {exc}")

    # 3. strided views: gaps stay bit-identical, only logical elements are read
    try:
        subcases = 0
        for dtype in DTYPES:
            # (a) interleaved last-dim gap on self_t: base[..., 0]
            base = torch.full((5, 7, 2), 37.0, dtype=dtype, device=DEVICE)
            base[..., 0] = _make_base(dtype, (5, 7), 7300)
            view = base[..., 0]
            g = _make_base(dtype, (5, 7), 7301)
            guards = storage_guards({"grad_out": g, "self_t": view})
            orig_g, orig_x = _bits_of(g), _bits_of(view)
            meta_g, meta_x = _meta(g), _meta(view)
            ref_out = reference.run(g.clone(), view.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g, view, 0.5)
            torch.cuda.synchronize()
            if not guards:
                raise AssertionError("expected storage guards for base[..., 0]")
            _gap_unchanged(guards)
            _check_meta_unchanged(view, meta_x)
            _check_inputs_untouched(g, view, orig_g, orig_x)
            _check_out_tensor(out, g, view)
            _check_outplace_values(g, view, out, ref_out, _exact_tolerance())
            subcases += 1
            # (b) strided 1-D view: base[1::2]
            base1 = torch.full((257,), 37.0, dtype=dtype, device=DEVICE)
            view1 = base1[1::2]
            view1.copy_(_make_base(dtype, (128,), 7302))
            g1 = _make_base(dtype, (128,), 7303)
            guards1 = storage_guards({"grad_out": g1, "self_t": view1})
            orig_g1, orig_x1 = _bits_of(g1), _bits_of(view1)
            ref_out = reference.run(g1.clone(), view1.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g1, view1, 0.5)
            torch.cuda.synchronize()
            if not guards1:
                raise AssertionError("expected storage guards for base[1::2]")
            _gap_unchanged(guards1)
            _check_inputs_untouched(g1, view1, orig_g1, orig_x1)
            _check_out_tensor(out, g1, view1)
            _check_outplace_values(g1, view1, out, ref_out, _exact_tolerance())
            subcases += 1
            # (c) 2-D gappy slice with storage_offset
            base2 = torch.full((10, 11), 37.0, dtype=dtype, device=DEVICE)
            base2[1:8:2, 2:10:2] = _make_base(dtype, (4, 4), 7304)
            view2 = base2[1:8:2, 2:10:2]
            g2 = _make_base(dtype, (4, 4), 7305)
            guards2 = storage_guards({"grad_out": g2, "self_t": view2})
            orig_g2, orig_x2 = _bits_of(g2), _bits_of(view2)
            ref_out = reference.run(g2.clone(), view2.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g2, view2, 0.5)
            torch.cuda.synchronize()
            if not guards2:
                raise AssertionError("expected storage guards for slice2d")
            _gap_unchanged(guards2)
            _check_inputs_untouched(g2, view2, orig_g2, orig_x2)
            _check_out_tensor(out, g2, view2)
            _check_outplace_values(g2, view2, out, ref_out, _exact_tolerance())
            subcases += 1
            # (d) dense transpose on both inputs
            g_t = _make_base(dtype, (6, 8), 7306).t()
            x_t = _make_base(dtype, (6, 8), 7307).t()
            orig_gt, orig_xt = _bits_of(g_t), _bits_of(x_t)
            ref_out = reference.run(g_t.clone(), x_t.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g_t, x_t, 0.5)
            torch.cuda.synchronize()
            _check_inputs_untouched(g_t, x_t, orig_gt, orig_xt)
            _check_out_tensor(out, g_t, x_t)
            _check_outplace_values(g_t, x_t, out, ref_out, _exact_tolerance())
            subcases += 1
            # (e) unaligned storage_offset + stride 2
            base3 = torch.full((600,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 256:2]
            view3.copy_(_make_base(dtype, (256,), 7308))
            g3 = _make_base(dtype, (256,), 7309)
            guards3 = storage_guards({"grad_out": g3, "self_t": view3})
            orig_g3, orig_x3 = _bits_of(g3), _bits_of(view3)
            ref_out = reference.run(g3.clone(), view3.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g3, view3, 0.5)
            torch.cuda.synchronize()
            if not guards3:
                raise AssertionError("expected storage guards for offset+stride view")
            _gap_unchanged(guards3)
            _check_inputs_untouched(g3, view3, orig_g3, orig_x3)
            _check_out_tensor(out, g3, view3)
            _check_outplace_values(g3, view3, out, ref_out, _exact_tolerance())
            subcases += 1
        add("strided_gap_protection", True, dtypes=3, layouts=5, subcases=subcases)
    except Exception as exc:  # noqa: BLE001
        add("strided_gap_protection", False, f"{type(exc).__name__}: {exc}")

    # 4. special values (+-0, +-inf, NaN, +-1, boundary +-lambd) and exact bits
    try:
        values = [0.0, -0.0, float("nan"), float("inf"), float("-inf"), -1.0, 1.0,
                  0.5, -0.5, 0.4999999, -0.5000001]
        for dtype in DTYPES:
            cpu = torch.tensor(values, dtype=dtype)
            x = cpu.to(DEVICE)
            g = torch.arange(1, len(values) + 1, dtype=dtype, device=DEVICE)
            ref_out = reference.run(g.clone(), x.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g, x, 0.5)
            torch.cuda.synchronize()
            _check_out_tensor(out, g, x)
            _check_outplace_values(g, x, out, ref_out, _exact_tolerance())
            # same special values through a strided view with sentinel gap
            base = torch.full((len(values), 2), 37.0, dtype=dtype, device=DEVICE)
            view = base[..., 0]
            view.copy_(cpu.to(DEVICE))
            guards = storage_guards({"grad_out": g, "self_t": view})
            orig_g, orig_x = _bits_of(g), _bits_of(view)
            ref_out = reference.run(g.clone(), view.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g, view, 0.5)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_inputs_untouched(g, view, orig_g, orig_x)
            _check_out_tensor(out, g, view)
            _check_outplace_values(g, view, out, ref_out, _exact_tolerance())
        add("special_values_and_boundaries", True, dtypes=3,
            note="incl. |self| == lambd, +/-inf self, NaN self, signed zeros")
    except Exception as exc:  # noqa: BLE001
        add("special_values_and_boundaries", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars
    try:
        empty_shapes = ((0,), (0, 5), (2, 0, 3))
        for dtype in DTYPES:
            for shape in empty_shapes:
                g = torch.empty(shape, dtype=dtype, device=DEVICE)
                x = torch.empty(shape, dtype=dtype, device=DEVICE)
                meta_g, meta_x = _meta(g), _meta(x)
                out = _invoke(candidate, g, x, 0.5)
                torch.cuda.synchronize()
                _check_out_tensor(out, g, x)
                _check_meta_unchanged(g, meta_g)
                _check_meta_unchanged(x, meta_x)
                if out.numel() != 0:
                    raise AssertionError("empty input produced non-empty output")
            scalar_g = _make_base(dtype, (), 7300)
            scalar_x = _make_base(dtype, (), 7301)
            orig_g, orig_x = _bits_of(scalar_g), _bits_of(scalar_x)
            meta_g, meta_x = _meta(scalar_g), _meta(scalar_x)
            ref_out = reference.run(scalar_g.clone(), scalar_x.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, scalar_g, scalar_x, 0.5)
            torch.cuda.synchronize()
            _check_out_tensor(out, scalar_g, scalar_x)
            _check_meta_unchanged(scalar_g, meta_g)
            _check_meta_unchanged(scalar_x, meta_x)
            _check_inputs_untouched(scalar_g, scalar_x, orig_g, orig_x)
            _check_outplace_values(scalar_g, scalar_x, out, ref_out, _exact_tolerance())
            # 0-d scalar view inside larger storage
            base = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)
            view = base[3]
            view.fill_(0.25)
            g_view = torch.full((8,), 37.0, dtype=dtype, device=DEVICE)[3]
            g_view.fill_(2.5)
            prefix_before = _bits_of(base[:3])
            suffix_before = _bits_of(base[4:])
            ref_out = reference.run(g_view.clone(), view.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g_view, view, 0.5)
            torch.cuda.synchronize()
            _check_out_tensor(out, g_view, view)
            if not torch.equal(_bits_of(base[:3]), prefix_before):
                raise AssertionError("0-d view read escaped into preceding storage")
            if not torch.equal(_bits_of(base[4:]), suffix_before):
                raise AssertionError("0-d view read escaped into following storage")
            _check_outplace_values(g_view, view, out, ref_out, _exact_tolerance())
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
                g = _make_base(dtype, (1024,), 7450 + offset)
                orig_g, orig_x = _bits_of(g), _bits_of(x)
                meta_g, meta_x = _meta(g), _meta(x)
                prefix_before = _bits_of(base[:offset]) if offset else None
                suffix_before = _bits_of(base[offset + 1024:])
                ref_out = reference.run(g.clone(), x.clone(), 0.5)
                torch.cuda.synchronize()
                out = _invoke(candidate, g, x, 0.5)
                torch.cuda.synchronize()
                _check_out_tensor(out, g, x)
                _check_meta_unchanged(g, meta_g)
                _check_meta_unchanged(x, meta_x)
                if offset and not torch.equal(_bits_of(base[:offset]), prefix_before):
                    raise AssertionError(f"prefix gap modified at storage_offset {offset}")
                if not torch.equal(_bits_of(base[offset + 1024:]), suffix_before):
                    raise AssertionError(f"suffix gap modified at storage_offset {offset}")
                _check_inputs_untouched(g, x, orig_g, orig_x)
                _check_outplace_values(g, x, out, ref_out, _exact_tolerance())
            # 2-D storage_offset + non-contiguous slice with gaps
            base2 = torch.full((8, 33), 37.0, dtype=dtype, device=DEVICE)
            view = base2[1:7, 0:31]
            view.copy_(_make_base(dtype, (6, 31), 7410))
            g = _make_base(dtype, (6, 31), 7411)
            guards = storage_guards({"grad_out": g, "self_t": view})
            orig_g, orig_x = _bits_of(g), _bits_of(view)
            ref_out = reference.run(g.clone(), view.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g, view, 0.5)
            torch.cuda.synchronize()
            _gap_unchanged(guards)
            _check_inputs_untouched(g, view, orig_g, orig_x)
            _check_out_tensor(out, g, view)
            _check_outplace_values(g, view, out, ref_out, _exact_tolerance())
            # unaligned storage_offset + stride 2
            base3 = torch.full((2112,), 37.0, dtype=dtype, device=DEVICE)
            view3 = base3[3:3 + 2 * 1024:2]
            view3.copy_(_make_base(dtype, (1024,), 7420))
            g3 = _make_base(dtype, (1024,), 7421)
            guards3 = storage_guards({"grad_out": g3, "self_t": view3})
            orig_g3, orig_x3 = _bits_of(g3), _bits_of(view3)
            ref_out = reference.run(g3.clone(), view3.clone(), 0.5)
            torch.cuda.synchronize()
            out = _invoke(candidate, g3, view3, 0.5)
            torch.cuda.synchronize()
            _gap_unchanged(guards3)
            _check_inputs_untouched(g3, view3, orig_g3, orig_x3)
            _check_out_tensor(out, g3, view3)
            _check_outplace_values(g3, view3, out, ref_out, _exact_tolerance())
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
                g = _make_base(dtype, (8, 17), 7500)
                x = _make_base(dtype, (8, 17), 7501)
                orig_g, orig_x = _bits_of(g), _bits_of(x)
                ref_out = reference.run(g.clone(), x.clone(), 0.5)
                out = _invoke(candidate, g, x, 0.5)
                # snapshots queued on the caller stream; sync only that stream below
                cand_snap = out.clone()
            stream.synchronize()
            _check_out_tensor(out, g, x)
            _check_inputs_untouched(g, x, orig_g, orig_x)
            _check_outplace_values(g, x, cand_snap, ref_out, _exact_tolerance())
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
    flag_gems_rows = baseline_rows.get("flag_gems", [])
    native_passed = sum(1 for row in native_rows if row["passed"])
    flag_gems_passed = sum(1 for row in flag_gems_rows if row["passed"])
    return {
        **identity,
        "passed": native_passed + flag_gems_passed,
        "total": 2 * len(cases),
        "native": {
            "label": str(getattr(baseline, "NATIVE_LABEL", "native torch aten.hardshrink_backward")),
            "passed": native_passed,
            "total": len(cases),
        },
        "flag_gems": {
            "label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems hardshrink_backward")),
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
        "lambd_params": sum(1 for row in supplementary if row.get("check") == "lambd_parameter"),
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
                          "fresh_stream": FRESH_STREAM, "lambd_params": LAMBD_PARAMS},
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
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems") for case in cases],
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
                          "fresh_stream": FRESH_STREAM, "lambd_params": LAMBD_PARAMS},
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
        "flag_gems": [check_case(reference, case, "baseline_flag_gems", baseline.flag_gems_run, label="flag_gems") for case in cases],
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
        ref_out = reference.run(**ref_in)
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
                cand_in = make_input(reference, case)
                orig_g = _bits_of(cand_in["grad_out"])
                orig_x = _bits_of(cand_in["self_t"])
                meta_g = _meta(cand_in["grad_out"])
                meta_x = _meta(cand_in["self_t"])
                guards = storage_guards({"grad_out": cand_in["grad_out"], "self_t": cand_in["self_t"]})
                out = _invoke(fn, cand_in["grad_out"], cand_in["self_t"], cand_in["lambd"])
                torch.cuda.synchronize()
                _gap_unchanged(guards)
                _check_meta_unchanged(cand_in["grad_out"], meta_g)
                _check_meta_unchanged(cand_in["self_t"], meta_x)
                _check_inputs_untouched(cand_in["grad_out"], cand_in["self_t"], orig_g, orig_x)
                _check_out_tensor(out, cand_in["grad_out"], cand_in["self_t"])
                _check_outplace_values(cand_in["grad_out"], cand_in["self_t"], out, ref_out, tolerance)
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                result["reason"] = "task evaluator: timed-input validation failure"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        # Independent mutable input tensors: an error in one impl must never
        # contaminate the data another impl is timed on.
        cand_in = make_input(reference, case)
        native_in = make_input(reference, case)
        flag_gems_in = make_input(reference, case)
        native_aten_in = make_input(reference, case) if callable(control) else None
        numel = int(cand_in["grad_out"].numel())
        iters = timing_iters(numel)

        def cand_fn(t=cand_in):
            return candidate(t["grad_out"], t["self_t"], t["lambd"])

        def native_fn(t=native_in):
            return baseline.native_run(t["grad_out"], t["self_t"], t["lambd"])

        def flag_gems_fn(t=flag_gems_in):
            return baseline.flag_gems_run(t["grad_out"], t["self_t"], t["lambd"])

        pool_fns = [cand_fn, native_fn, flag_gems_fn]
        pool_labels = ["candidate", "native", "flag_gems"]
        if callable(control):
            def native_aten_fn(t=native_aten_in):
                return control(t["grad_out"], t["self_t"], t["lambd"])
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
    parser = argparse.ArgumentParser(description="hardshrink_backward trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for hardshrink_backward task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
