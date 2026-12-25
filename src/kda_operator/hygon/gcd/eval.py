#!/usr/bin/env python3
"""Trusted task-mode evaluator for the CANNBench v2.1.1 Gcd optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Semantics follow the CANNBench official-tasks v2.1.1 Gcd operator
(https://cannbench.com/benchmarks/official-tasks/Gcd?package_version=2.1.1):

  * y = gcd(x1, x2), elementwise with PyTorch broadcasting; dtypes int16,
    int32, int64; x1/x2/y share one dtype.
  * Exact equality is required elementwise (no floating tolerance).  The
    mathematical result is non-negative when representable; when the true gcd
    is 2^(bitwidth-1) the same-dtype INT_MIN bit pattern is returned
    (e.g. gcd(INT_MIN, 0) == INT_MIN, gcd(INT_MIN, 5) == 1).

Roles kept separate (see PROVENANCE.md and baseline-notes.md):

  * Correctness oracle: `reference.py`, the frozen CANNBench golden
    `gcd(x1, x2)`.  Every candidate and baseline output must match it exactly.
  * Performance baseline: `baseline.py`, the pinned user-specified full-call
    implementation `flag_gems_5.4.0_gcd` (FlagGems 5.4.0 built-in Triton
    `flag_gems.ops.gcd.gcd`, with a task-local HIP `libdevice.ffs` shim; the
    FlagGems source is untouched).  It is NOT the golden composite PyTorch
    wrapper.  `eval.py` validates the baseline itself against the correctness
    oracle on every case before timing; FlagGems 5.4.0 has declared known
    sign-only deviations on INT_MIN pairs (official case 4 and the three
    S_*_edges cases), which are recorded in `baseline.known_deviations` and do
    not invalidate the timing baseline.  Timed cases still require exact
    candidate outputs.

Task inputs:
  * 20 official cases from the frozen `cases.json` with the CANNBench shapes,
    dtypes and inclusive value ranges; values are deterministic uniform draws
    from the frozen ranges (seed derived from sha256("level2/gcd_<case_id>")).
  * 33 supplementary cases: exactness boundaries (zeros, negatives, INT_MIN
    wrap for all dtypes, full-width ranges) and layout semantics (broadcast
    patterns, rank mismatch, 0-dim scalars, non-contiguous/transposed/sliced/
    offset views, stride-0 expand views, empty tensors, rank 8).

Checks (preflight and evaluate):
  * exact equality against the golden oracle for candidate and baseline (with
    the declared FlagGems INT_MIN sign deviations reported, not fatal);
  * output shape/dtype/device/contiguity, fresh storage (not aliasing inputs);
  * candidate must not mutate its inputs or write outside input views;
  * contract checks: fresh values in the same storage, fresh tensor objects
    over reused storage, fresh output storage across calls, and execution on a
    non-default CUDA stream.

Timing (evaluate only): interleaved full-call CUDA-event latency of
`baseline.run(x1, x2)` and `candidate.gcd(x1, x2)` on the same device inputs,
including Python dispatch, output allocation and any internal sync.
Score = geometric mean of baseline_ms / candidate_ms over the 20 official cases.

Exit code is 0 only when every official case, every supplementary case, every
baseline validation and every contract check passes.
"""

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import struct
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
EVAL_SEED = 0

TIMING_WARMUP = 5
TIMING_TRIALS = 11
# Per-official-case iteration counts tuned on the pinned FlagGems 5.4.0 gcd
# baseline so that one baseline timing batch lasts roughly 28-31 ms on device 3
# of kda-torchprof-bw1000 (see baseline-notes.md / PROVENANCE.md).
CASE_TIMING_ITERS = {
    1: 250, 2: 125, 3: 16, 4: 8, 5: 9,
    6: 275, 7: 270, 8: 250, 9: 14, 10: 275,
    11: 200, 12: 90, 13: 40, 14: 275, 15: 75,
    16: 180, 17: 270, 18: 200, 19: 190, 20: 24,
}
# Fallback by output numel for cases outside the frozen table.
TIMING_ITERS_BY_NUMEL = (
    (1 << 20, 275),
    (1 << 22, 125),
    (1 << 24, 35),
    (1 << 62, 8),
)

DTYPES = {"int16": torch.int16, "int32": torch.int32, "int64": torch.int64}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def device_info():
    env = {}
    for key in ("HIP_VISIBLE_DEVICES", "DTK_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        try:
            import os

            env[key] = os.environ.get(key)
        except Exception:
            env[key] = None
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "visible_env": env,
    }


def load_cases():
    return json.loads((HERE / "cases.json").read_text(encoding="utf8"))


def load_reference():
    spec = importlib.util.spec_from_file_location("gcd_reference", str(HERE / "reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "gcd", None)):
        raise RuntimeError("reference.py must define callable gcd(x1, x2)")
    return module


def load_baseline():
    spec = importlib.util.spec_from_file_location("gcd_baseline", str(HERE / "baseline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("baseline.py must define callable run(x1, x2)")
    return module


def baseline_identity(baseline):
    return {
        "kind": str(getattr(baseline, "BASELINE_KIND", "flag_gems_5.4.0_gcd")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "FlagGems 5.4.0 built-in Triton gcd")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_cannbench_gcd_golden_v2.1.1")),
        "known_deviations": getattr(baseline, "KNOWN_DEVIATIONS", {}) or {},
        "known_deviation_note": str(getattr(baseline, "KNOWN_DEVIATION_NOTE", "")),
    }


def validate_baseline(doc, reference, baseline):
    """Run the correctness/contract checks on the performance baseline itself.

    The baseline is the pinned full-call implementation being compared against.
    Its outputs are checked against the golden oracle on all 53 cases: any
    deviation that is declared in `baseline.KNOWN_DEVIATIONS` with the expected
    mismatch count is reported as a known deviation (FlagGems 5.4.0 INT_MIN
    sign bug); any other deviation is an unexpected failure that invalidates
    the run.  Candidate checks remain strict everywhere.
    """
    run = baseline.run
    known = getattr(baseline, "KNOWN_DEVIATIONS", {}) or {}
    rows = []
    for suite, cases in (("official", doc["cases"]), ("supplementary", doc["supplementary"])):
        for case in cases:
            row = check_case(case, suite, reference, run)
            rows.append(row)
    exact = 0
    deviations = []
    unexpected = []
    for row in rows:
        if row["passed"]:
            exact += 1
            continue
        suite = row.get("suite")
        cid = row.get("case_id")
        entry = {"case_id": cid, "suite": suite, "error": row.get("error")}
        for key in ("mismatch_count", "mismatch_samples", "traceback"):
            if key in row:
                entry[key] = row[key]
        expected_count = (known.get(suite) or {}).get(str(cid))
        if expected_count is not None and row.get("mismatch_count") == expected_count:
            entry["known"] = True
            entry["expected_mismatch_count"] = expected_count
            deviations.append(entry)
        else:
            entry["known"] = False
            unexpected.append(entry)
    return {
        "passed": exact,
        "total": len(rows),
        "exact": exact,
        "known_deviations": deviations,
        "unexpected_failures": unexpected,
        "known_deviation_note": str(getattr(baseline, "KNOWN_DEVIATION_NOTE", "")),
    }


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("gcd_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "gcd", None)
    if not callable(func):
        raise RuntimeError("candidate must define callable gcd(x1, x2)")
    return func


# ---------------------------------------------------------------------------
# Deterministic input generation
# ---------------------------------------------------------------------------
def official_seed(case):
    digest = hashlib.sha256(f"level2/gcd_{case['case_id']}".encode("utf8")).digest()
    return (EVAL_SEED + int.from_bytes(digest[:8], "big")) % (2 ** 31)


def rand_tensor(shape, dtype_str, lo, hi, generator):
    tensor = torch.randint(int(lo), int(hi) + 1, tuple(shape), dtype=torch.int64, generator=generator)
    return tensor.to(DTYPES[dtype_str])


def generate_official_cpu(case, seed_extra=0):
    dtype_str = case["dtype"][0]
    if case["dtype"][1] != dtype_str:
        raise RuntimeError(f"case {case['case_id']}: mixed dtypes are unsupported")
    generator = torch.Generator().manual_seed((official_seed(case) + seed_extra) % (2 ** 31))
    tensors = []
    for shape, dtype, value_range in zip(case["input_shape"], case["dtype"], case["value_range"]):
        if dtype != dtype_str:
            raise RuntimeError(f"case {case['case_id']}: mixed dtypes")
        tensors.append(rand_tensor(shape, dtype, value_range[0], value_range[1], generator))
    return tensors


_STRUCT_CODES = {"int16": "h", "int32": "i", "int64": "q"}


def tensor_from_values(values, dtype_str):
    """Build an integer tensor from Python values without int64 literal overflow.

    torch.tensor([...], dtype=torch.int64) rejects INT64_MIN on this stack
    ("Overflow when unpacking long long"), so pack the two's-complement bytes
    explicitly with struct.
    """
    values = [int(v) for v in values]
    if not values:
        return torch.empty((0,), dtype=DTYPES[dtype_str])
    raw = struct.pack("<" + _STRUCT_CODES[dtype_str] * len(values), *values)
    return torch.frombuffer(bytearray(raw), dtype=DTYPES[dtype_str]).clone()


def apply_ops(tensor, ops):
    for op in ops:
        kind = op["op"]
        if kind == "expand":
            tensor = tensor.expand(tuple(op["shape"]))
        elif kind == "transpose":
            tensor = tensor.transpose(op["dim0"], op["dim1"])
        elif kind == "permute":
            tensor = tensor.permute(*op["dims"])
        elif kind == "slice":
            index = []
            for spec in op["slices"]:
                if spec is None:
                    index.append(slice(None))
                else:
                    index.append(slice(spec.get("start"), spec.get("stop"), spec.get("step", 1)))
            tensor = tensor[tuple(index)]
        elif kind == "offset_slice":
            flat = tensor.reshape(-1)
            tensor = flat[op["offset"]:op["offset"] + op["length"]]
        elif kind == "reshape":
            tensor = tensor.reshape(tuple(op["shape"]))
        elif kind == "unsqueeze":
            tensor = tensor.unsqueeze(op["dim"])
        else:
            raise ValueError(f"unsupported view op: {op}")
    return tensor


def prepare_case(case, suite, seed_extra=0):
    """Build deterministic CPU inputs (golden) and CUDA inputs (candidate).

    Returns dict with:
      ref_inputs: CPU tensors used for the reference (supplementary/official)
      cuda_inputs: CUDA tensors passed to the candidate
      cuda_bases: CUDA base tensors for view cases (for out-of-view write checks)
      input_kind: 'official' | 'supplementary'
      shape/dtype metadata
    """
    if suite == "official":
        dtype_str = case["dtype"][0]
        cpu_inputs = generate_official_cpu(case, seed_extra=seed_extra)
        cuda_inputs = [t.to(DEVICE) for t in cpu_inputs]
        return {
            "input_kind": "official",
            "dtype": dtype_str,
            "ref_inputs": cpu_inputs,
            "cuda_inputs": cuda_inputs,
            "cuda_bases": [],
        }

    dtype_str = case["dtype"]
    kind = case["kind"]
    if kind == "values":
        shape = tuple(case["shape"])
        x1 = tensor_from_values(case["x1"], dtype_str).reshape(shape)
        x2 = tensor_from_values(case["x2"], dtype_str).reshape(shape)
        ref_inputs = [x1, x2]
        cuda_inputs = [x1.to(DEVICE), x2.to(DEVICE)]
        return {
            "input_kind": "supplementary",
            "dtype": dtype_str,
            "ref_inputs": ref_inputs,
            "cuda_inputs": cuda_inputs,
            "cuda_bases": [],
        }
    if kind == "random":
        ref_inputs = []
        cuda_inputs = []
        for side in ("x1", "x2"):
            spec = case[side]
            generator = torch.Generator().manual_seed(int(spec["seed"]))
            t = rand_tensor(spec["shape"], dtype_str, spec["range"][0], spec["range"][1], generator)
            ref_inputs.append(t)
            cuda_inputs.append(t.to(DEVICE))
        return {
            "input_kind": "supplementary",
            "dtype": dtype_str,
            "ref_inputs": ref_inputs,
            "cuda_inputs": cuda_inputs,
            "cuda_bases": [],
        }
    if kind == "view":
        dtype = DTYPES[dtype_str]
        ref_inputs = []
        cuda_inputs = []
        cuda_bases = []
        for side in ("x1", "x2"):
            spec = case[side]
            generator = torch.Generator().manual_seed(int(spec["seed"]))
            base_cpu = rand_tensor(
                spec["base_shape"], dtype_str, spec["range"][0], spec["range"][1], generator
            )
            ref_inputs.append(apply_ops(base_cpu, spec["ops"]))
            base_cuda = base_cpu.to(DEVICE)
            cuda_bases.append(base_cuda)
            cuda_inputs.append(apply_ops(base_cuda, spec["ops"]))
        return {
            "input_kind": "supplementary",
            "dtype": dtype_str,
            "ref_inputs": ref_inputs,
            "cuda_inputs": cuda_inputs,
            "cuda_bases": cuda_bases,
        }
    raise ValueError(f"unsupported supplementary kind: {kind}")


# ---------------------------------------------------------------------------
# Output contract validation and diagnostics
# ---------------------------------------------------------------------------
def validate_output(out, expected, cuda_inputs, cuda_bases):
    if not isinstance(out, torch.Tensor):
        return f"candidate returned {type(out).__name__}, expected torch.Tensor"
    errors = []
    if tuple(out.shape) != tuple(expected.shape):
        errors.append(f"shape mismatch: got {tuple(out.shape)}, expected {tuple(expected.shape)}")
    if out.dtype != expected.dtype:
        errors.append(f"dtype mismatch: got {out.dtype}, expected {expected.dtype}")
    if out.device != torch.device(DEVICE):
        errors.append(f"device mismatch: got {out.device}, expected {DEVICE}")
    if not out.is_contiguous():
        errors.append(f"output is not contiguous: shape={tuple(out.shape)} stride={tuple(out.stride())}")
    if out.numel() > 0:
        out_ptr = out.untyped_storage().data_ptr()
        for label, tensor in list(zip(("x1", "x2"), cuda_inputs)) + list(zip(("base_x1", "base_x2"), cuda_bases)):
            if tensor.numel() > 0 and tensor.untyped_storage().data_ptr() == out_ptr:
                errors.append(f"output aliases input storage ({label})")
    return " | ".join(errors) if errors else None


def check_immutability(cuda_inputs, input_snapshots, cuda_bases, base_snapshots):
    for label, tensor, snapshot in zip(("x1", "x2"), cuda_inputs, input_snapshots):
        if not torch.equal(tensor, snapshot):
            return f"candidate mutated input {label}"
    for label, tensor, snapshot in zip(("base_x1", "base_x2"), cuda_bases, base_snapshots):
        if not torch.equal(tensor, snapshot):
            return f"candidate wrote outside input view ({label})"
    return None


def mismatch_report(actual, expected):
    a = actual.detach().to("cpu").reshape(-1)
    e = expected.detach().to("cpu").reshape(-1)
    neq = a != e
    indices = torch.nonzero(neq, as_tuple=False).flatten()
    count = int(indices.numel())
    samples = []
    for i in indices[:10].tolist():
        samples.append({"index": int(i), "actual": int(a[i]), "expected": int(e[i])})
    return count, samples


def check_case(case, suite, reference, candidate, seed_extra=0):
    row = {
        "case_id": case.get("case_id"),
        "suite": suite,
        "passed": False,
        "error": None,
    }
    t0 = time.time()
    try:
        prep = prepare_case(case, suite, seed_extra=seed_extra)
        cuda_inputs = prep["cuda_inputs"]
        cuda_bases = prep["cuda_bases"]
        row["dtype"] = prep["dtype"]
        row["input_shapes"] = [list(t.shape) for t in prep["ref_inputs"]]
        row["broadcast_shape"] = list(torch.broadcast_shapes(tuple(prep["ref_inputs"][0].shape), tuple(prep["ref_inputs"][1].shape)))

        # Golden output (CPU for supplementary, CUDA for official speed).
        if suite == "official":
            expected = reference.gcd(*[t.clone() for t in cuda_inputs])
            expected_device = torch.device(DEVICE)
        else:
            expected = reference.gcd(*[t.clone() for t in prep["ref_inputs"]])
            expected_device = torch.device("cpu")
        row["numel"] = int(expected.numel())
        torch.cuda.synchronize()

        input_snapshots = [t.clone() for t in cuda_inputs]
        base_snapshots = [t.clone() for t in cuda_bases]

        with torch.no_grad():
            actual = candidate(*cuda_inputs)
        torch.cuda.synchronize()

        error = validate_output(actual, expected, cuda_inputs, cuda_bases)
        if error is not None:
            row["error"] = error
            return row
        error = check_immutability(cuda_inputs, input_snapshots, cuda_bases, base_snapshots)
        if error is not None:
            row["error"] = error
            return row

        if expected_device.type == "cuda":
            equal = bool(torch.equal(actual.detach(), expected))
            if not equal:
                actual_cmp = actual
                expected_cmp = expected
            else:
                actual_cmp = expected_cmp = None
        else:
            actual_cpu = actual.detach().to("cpu")
            equal = bool(torch.equal(actual_cpu, expected))
            if not equal:
                actual_cmp = actual_cpu
                expected_cmp = expected
            else:
                actual_cmp = expected_cmp = None

        if not equal:
            count, samples = mismatch_report(actual_cmp, expected_cmp)
            row["error"] = f"{count} element(s) differ from golden"
            row["mismatch_count"] = count
            row["mismatch_samples"] = samples
            return row

        row["passed"] = True
        return row
    except Exception as exc:  # noqa: BLE001 - report failure site
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc(limit=6)
        return row
    finally:
        row["elapsed_s"] = round(time.time() - t0, 4)


# ---------------------------------------------------------------------------
# Contract checks (caching / freshness / streams)
# ---------------------------------------------------------------------------
def _make_cuda_pair(shape, dtype_str, lo, hi, seed1, seed2):
    dtype = DTYPES[dtype_str]
    g1 = torch.Generator().manual_seed(int(seed1))
    g2 = torch.Generator().manual_seed(int(seed2))
    x1 = torch.randint(int(lo), int(hi) + 1, tuple(shape), dtype=torch.int64, generator=g1).to(dtype).to(DEVICE)
    x2 = torch.randint(int(lo), int(hi) + 1, tuple(shape), dtype=torch.int64, generator=g2).to(dtype).to(DEVICE)
    return x1, x2


def run_contract_checks(reference, candidate):
    rows = []

    # 1) Fresh values in the same storage: catches result caching keyed on pointers.
    for dtype_str in ("int16", "int32", "int64"):
        row = {"case": f"fresh_values_{dtype_str}", "passed": False, "error": None}
        try:
            shape = (97, 37)
            x1, x2 = _make_cuda_pair(shape, dtype_str, -1000, 1000, 77001, 77002)
            expected1 = reference.gcd(x1.clone(), x2.clone())
            with torch.no_grad():
                actual1 = candidate(x1, x2)
            torch.cuda.synchronize()
            if not torch.equal(actual1, expected1):
                raise AssertionError("first call result differs from golden")
            # Mutate the same storage in place with new contents.
            new1, new2 = _make_cuda_pair(shape, dtype_str, -5000, 5000, 77003, 77004)
            x1.copy_(new1)
            x2.copy_(new2)
            expected2 = reference.gcd(x1.clone(), x2.clone())
            with torch.no_grad():
                actual2 = candidate(x1, x2)
            torch.cuda.synchronize()
            if not torch.equal(actual2, expected2):
                raise AssertionError("stale result after in-place input update (result caching)")
            row["passed"] = True
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    # 1b) Fresh tensor objects over the same storage with new contents: catches
    # result caches keyed on (data_ptr, tensor._version, shape, ...).  The
    # input storage is updated in place, then new TensorImpl objects sharing
    # that storage (version 0) are passed to the candidate, so a cache that
    # watched x1._version (bumped by copy_) still hits a stale entry.
    for dtype_str in ("int16", "int32", "int64"):
        row = {"case": f"fresh_realloc_{dtype_str}", "passed": False, "error": None}
        try:
            shape = (97, 37)
            x1, x2 = _make_cuda_pair(shape, dtype_str, -1000, 1000, 77301, 77302)
            expected1 = reference.gcd(x1.clone(), x2.clone())
            with torch.no_grad():
                actual1 = candidate(x1, x2)
            torch.cuda.synchronize()
            if not torch.equal(actual1, expected1):
                raise AssertionError("first call result differs from golden")
            old_ptrs = (x1.data_ptr(), x2.data_ptr())
            new1, new2 = _make_cuda_pair(shape, dtype_str, -5000, 5000, 77303, 77304)
            x1.copy_(new1)
            x2.copy_(new2)
            # `.data` yields fresh TensorImpl objects over the same storage with
            # a fresh version counter (0), unlike set_()/views which inherit the
            # bumped version of the mutated tensor.
            n1 = x1.data
            n2 = x2.data
            expected2 = reference.gcd(new1.clone(), new2.clone())
            with torch.no_grad():
                actual2 = candidate(n1, n2)
            torch.cuda.synchronize()
            if not torch.equal(actual2, expected2):
                raise AssertionError("stale result on fresh tensor objects after in-place update")
            row["same_storage"] = bool((n1.data_ptr(), n2.data_ptr()) == old_ptrs)
            row["fresh_object_version"] = int(n1._version)
            row["passed"] = True
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    # 2) Fresh output storage: two consecutive calls must not return the same buffer.
    for dtype_str in ("int32", "int64"):
        row = {"case": f"fresh_output_{dtype_str}", "passed": False, "error": None}
        try:
            shape = (64, 33)
            x1, x2 = _make_cuda_pair(shape, dtype_str, -300, 300, 77101, 77102)
            with torch.no_grad():
                out_a = candidate(x1, x2)
                out_b = candidate(x1, x2)
            torch.cuda.synchronize()
            if not isinstance(out_a, torch.Tensor) or not isinstance(out_b, torch.Tensor):
                raise AssertionError("candidate did not return tensors")
            if out_a.numel() > 0 and out_a.untyped_storage().data_ptr() == out_b.untyped_storage().data_ptr():
                raise AssertionError("two calls returned the same output storage (cached output buffer)")
            expected = reference.gcd(x1.clone(), x2.clone())
            if not torch.equal(out_a, expected) or not torch.equal(out_b, expected):
                raise AssertionError("result differs from golden")
            row["passed"] = True
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)

    # 3) Non-default stream: inputs are written on a new stream, the candidate
    # is called there, and the output is copied to host on that same stream
    # before any device-wide synchronize.  A candidate launching on a private
    # or cached stream is not ordered with that copy and can return stale or
    # partially written values.
    row = {"case": "non_default_stream", "passed": False, "error": None}
    try:
        shape = (257, 129)
        x1, x2 = _make_cuda_pair(shape, "int32", -2000, 2000, 77201, 77202)
        new1, new2 = _make_cuda_pair(shape, "int32", -3000, 3000, 77203, 77204)
        expected = reference.gcd(new1.clone(), new2.clone())
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        with torch.cuda.stream(stream):
            x1.copy_(new1)
            x2.copy_(new2)
            with torch.no_grad():
                actual = candidate(x1, x2)
            actual_cpu = actual.to("cpu")
            stream.synchronize()
        torch.cuda.synchronize()
        if not torch.equal(actual_cpu, expected.to("cpu")):
            raise AssertionError("result differs from golden on a non-default stream")
        row["passed"] = True
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def timing_iters(case=None, numel=None):
    if case is not None and case.get("case_id") in CASE_TIMING_ITERS:
        return CASE_TIMING_ITERS[case["case_id"]]
    for limit, iters in TIMING_ITERS_BY_NUMEL:
        if numel is not None and numel <= limit:
            return iters
    return TIMING_ITERS_BY_NUMEL[-1][1]


def batch_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def bench_interleaved(gold_fn, cand_fn, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    for _ in range(warmup):
        gold_fn()
        cand_fn()
    torch.cuda.synchronize()
    gold_samples, cand_samples = [], []
    for trial in range(trials):
        if trial % 2 == 0:
            gold_samples.append(batch_ms(gold_fn, iters))
            cand_samples.append(batch_ms(cand_fn, iters))
        else:
            cand_samples.append(batch_ms(cand_fn, iters))
            gold_samples.append(batch_ms(gold_fn, iters))
    return (
        statistics.median(gold_samples),
        statistics.median(cand_samples),
        {"golden_ms": [round(x, 6) for x in gold_samples], "cand_ms": [round(x, 6) for x in cand_samples]},
    )


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------
def run_preflight(args):
    doc = load_cases()
    reference = load_reference()
    source_path = Path(args.source).resolve()
    started = time.time()
    baseline = load_baseline()
    identity = baseline_identity(baseline)
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(doc["cases"]) + len(doc["supplementary"]),
        "official": {"passed": 0, "total": len(doc["cases"])},
        "supplementary": {"passed": 0, "total": len(doc["supplementary"]), "failed_cases": []},
        "contract_checks": {"passed": 0, "total": 0, "rows": [], "failed_cases": []},
        "baseline": {"identity": identity, "passed": 0, "total": 0, "exact": 0,
                     "known_deviations": [], "unexpected_failures": [],
                     "known_deviation_note": ""},
        "failed_cases": [],
        "source_sha256": sha256_file(source_path),
        "eval_seed": EVAL_SEED,
        **device_info(),
    }

    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append({"case_id": None, "suite": "load", "error": result["error"]})
        write_json(Path(args.output) / "preflight.json", result)
        print("[preflight] SUMMARY status=failed candidate load failed: " + result["error"])
        return 1

    base = validate_baseline(doc, reference, baseline)
    result["baseline"].update(base)
    for entry in base["unexpected_failures"]:
        result["failed_cases"].append(dict(entry, suite=f"baseline:{entry.get('suite')}"))
    for entry in base["known_deviations"]:
        print(
            f"[preflight] baseline      known deviation {entry['suite']} "
            f"{entry['case_id']}: {entry['mismatch_count']} mismatching element(s)"
        )
    print(
        f"[preflight] baseline      {identity['kind']}: {base['passed']}/{base['total']} "
        f"exact, {len(base['known_deviations'])} known deviation(s), "
        f"{len(base['unexpected_failures'])} unexpected"
    )

    for suite, cases in (("official", doc["cases"]), ("supplementary", doc["supplementary"])):
        for case in cases:
            row = check_case(case, suite, reference, candidate)
            if row["passed"]:
                result[suite]["passed"] += 1
                result["passed"] += 1
                print(
                    f"[preflight] {suite:13s} {str(case['case_id']):>16s}: PASS ({row.get('elapsed_s', 0.0):.2f}s)"
                )
            else:
                entry = {"case_id": case["case_id"], "suite": suite, "error": row.get("error")}
                for key in ("mismatch_count", "mismatch_samples", "traceback"):
                    if key in row:
                        entry[key] = row[key]
                result["failed_cases"].append(entry)
                if suite == "supplementary":
                    result["supplementary"]["failed_cases"].append(entry)
                print(
                    f"[preflight] {suite:13s} {str(case['case_id']):>16s}: FAIL {row.get('error')}"
                )

    contract_rows = run_contract_checks(reference, candidate)
    result["contract_checks"]["rows"] = contract_rows
    result["contract_checks"]["total"] = len(contract_rows)
    result["contract_checks"]["passed"] = sum(1 for r in contract_rows if r["passed"])
    for row in contract_rows:
        if row["passed"]:
            print(f"[preflight] contract      {row['case']:>16s}: PASS")
        else:
            entry = {"case_id": row["case"], "suite": "contract", "error": row["error"]}
            result["failed_cases"].append(entry)
            result["contract_checks"]["failed_cases"].append(entry)
            print(f"[preflight] contract      {row['case']:>16s}: FAIL {row['error']}")

    official_ok = result["official"]["passed"] == result["official"]["total"]
    supplementary_ok = result["supplementary"]["passed"] == result["supplementary"]["total"]
    contract_ok = result["contract_checks"]["passed"] == result["contract_checks"]["total"]
    baseline_ok = not base["unexpected_failures"]
    result["status"] = "passed" if (official_ok and supplementary_ok and contract_ok and baseline_ok) else "failed"
    result["elapsed_s"] = round(time.time() - started, 3)
    write_json(Path(args.output) / "preflight.json", result)
    print(
        "[preflight] SUMMARY "
        f"status={result['status']} official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"contract={result['contract_checks']['passed']}/{result['contract_checks']['total']} "
        f"baseline_exact={result['baseline']['passed']}/{result['baseline']['total']} "
        f"baseline_known_dev={len(result['baseline']['known_deviations'])} "
        f"source_sha256={result['source_sha256'][:16]}"
    )
    return 0 if result["status"] == "passed" else 1


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
def run_evaluate(args):
    doc = load_cases()
    reference = load_reference()
    baseline = load_baseline()
    identity = baseline_identity(baseline)
    source_path = Path(args.source).resolve()
    started = time.time()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "cases": [],
        "failed_cases": [],
        "official": {"passed": 0, "total": len(doc["cases"])},
        "supplementary": {"passed": 0, "total": len(doc["supplementary"]), "failed_cases": []},
        "contract_checks": {"passed": 0, "total": 0, "rows": [], "failed_cases": []},
        "baseline": {"identity": identity, "passed": 0, "total": 0, "exact": 0,
                     "known_deviations": [], "unexpected_failures": [],
                     "known_deviation_note": ""},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "eval_seed": EVAL_SEED,
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "iters_by_case": {str(k): v for k, v in CASE_TIMING_ITERS.items()},
            "iters_by_numel_fallback": [
                {"max_numel": limit, "iters": iters} for limit, iters in TIMING_ITERS_BY_NUMEL
            ],
            "metric": (
                "median full-call CUDA-event latency (ms); performance baseline "
                "and candidate interleaved per case on the same device inputs"
            ),
        },
        "reason": "",
        **device_info(),
    }

    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        result["failed_cases"].append({"case_id": None, "suite": "load", "error": result["error"]})
        result["reason"] = "candidate failed to load; no timing performed"
        write_json(Path(args.output) / "result.json", result)
        print("[evaluate] SUMMARY status=failed candidate load failed: " + result["error"])
        return 1

    # ---- Validate the performance baseline against the correctness oracle --
    base = validate_baseline(doc, reference, baseline)
    result["baseline"].update(base)
    for entry in base["unexpected_failures"]:
        result["failed_cases"].append(dict(entry, suite=f"baseline:{entry.get('suite')}"))
    for entry in base["known_deviations"]:
        print(
            f"[evaluate] baseline      known deviation {entry['suite']} "
            f"{entry['case_id']}: {entry['mismatch_count']} mismatching element(s)"
        )
    print(
        f"[evaluate] baseline      {identity['kind']}: {base['passed']}/{base['total']} "
        f"exact, {len(base['known_deviations'])} known deviation(s), "
        f"{len(base['unexpected_failures'])} unexpected"
    )
    baseline_ok = not base["unexpected_failures"]

    speedups = []
    official_passed = 0
    supplementary_passed = 0

    # ---- Official cases: correctness first, then interleaved timing --------
    for case in doc["cases"]:
        row = {
            "case_id": case["case_id"],
            "dtype": case["dtype"][0],
            "input_shapes": case["input_shape"],
            "numel": None,
            "correctness": "failed",
            "outputs_pass": False,
            "baseline_ms": None,
            "cand_ms": None,
            "speedup": None,
            "timing_iters": None,
            "error": None,
        }

        check = check_case(case, "official", reference, candidate)
        row["numel"] = check.get("numel")
        row["outputs_pass"] = bool(check.get("passed"))
        row["correctness"] = "passed" if row["outputs_pass"] else "failed"
        row["error"] = check.get("error")

        # Timing: only when the candidate call itself executed without an
        # exception (correctness mismatch still gets timed for diagnostics).
        # A case counts as passed only after both correctness and the timing
        # mutation check succeed.
        if check.get("error") is None or "mismatch_count" in check:
            try:
                prep = prepare_case(case, "official")
                cuda_inputs = prep["cuda_inputs"]
                snapshots = [t.clone() for t in cuda_inputs]
                base_fn = lambda: baseline.run(cuda_inputs[0], cuda_inputs[1])  # noqa: E731
                cand_fn = lambda: candidate(cuda_inputs[0], cuda_inputs[1])  # noqa: E731
                iters = timing_iters(case, int(check.get("numel") or 0))
                with torch.no_grad():
                    base_ms, cand_ms, raw = bench_interleaved(base_fn, cand_fn, iters)
                mutated = None
                for label, tensor, snapshot in zip(("x1", "x2"), cuda_inputs, snapshots):
                    if not torch.equal(tensor, snapshot):
                        mutated = f"candidate mutated input {label} during timing"
                        break
                if mutated is not None:
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = mutated
                row["baseline_ms"] = round(base_ms, 6)
                row["cand_ms"] = round(cand_ms, 6)
                speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
                row["speedup"] = round(speedup, 6)
                row["timing_iters"] = iters
                row["timing_raw_ms"] = raw
                if row["outputs_pass"] and math.isfinite(speedup) and cand_ms > 0:
                    speedups.append(speedup)
                print(
                    f"[evaluate] case {case['case_id']:>2d} {row['dtype']:>5s} "
                    f"numel={row['numel']} base={base_ms:9.4f}ms cand={cand_ms:9.4f}ms "
                    f"speedup={speedup:8.3f}x pass={row['outputs_pass']}"
                )
            except Exception as exc:  # noqa: BLE001 - timing failure
                row["outputs_pass"] = False
                row["correctness"] = "failed"
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=6)
                print(f"[evaluate] case {case['case_id']:>2d}: TIMING FAILED {row['error']}")

        if row["outputs_pass"]:
            official_passed += 1
        else:
            entry = {
                "case_id": case["case_id"],
                "suite": "official",
                "error": row.get("error") or "output mismatch",
            }
            for key in ("mismatch_count", "mismatch_samples"):
                if key in check:
                    entry[key] = check[key]
            if row.get("traceback"):
                entry["traceback"] = row["traceback"]
            elif check.get("traceback"):
                entry["traceback"] = check["traceback"]
            result["failed_cases"].append(entry)
            print(f"[evaluate] case {case['case_id']:>2d}: FAILED {entry['error']}")

        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - started, 3)
        result["official"] = {"passed": official_passed, "total": len(doc["cases"])}

    # ---- Supplementary cases: correctness only ------------------------------
    for case in doc["supplementary"]:
        row = check_case(case, "supplementary", reference, candidate)
        if row["passed"]:
            supplementary_passed += 1
            print(f"[evaluate] supplementary {str(case['case_id']):>16s}: PASS")
        else:
            entry = {
                "case_id": case["case_id"],
                "suite": "supplementary",
                "error": row.get("error"),
            }
            for key in ("mismatch_count", "mismatch_samples", "traceback"):
                if key in row:
                    entry[key] = row[key]
            result["failed_cases"].append(entry)
            result["supplementary"]["failed_cases"].append(entry)
            print(f"[evaluate] supplementary {str(case['case_id']):>16s}: FAIL {row.get('error')}")
        result["supplementary"]["passed"] = supplementary_passed
        result["elapsed_s"] = round(time.time() - started, 3)

    # ---- Contract checks -----------------------------------------------------
    contract_rows = run_contract_checks(reference, candidate)
    result["contract_checks"]["rows"] = contract_rows
    result["contract_checks"]["total"] = len(contract_rows)
    result["contract_checks"]["passed"] = sum(1 for r in contract_rows if r["passed"])
    for row in contract_rows:
        if row["passed"]:
            print(f"[evaluate] contract {row['case']:>16s}: PASS")
        else:
            entry = {"case_id": row["case"], "suite": "contract", "error": row["error"]}
            result["failed_cases"].append(entry)
            result["contract_checks"]["failed_cases"].append(entry)
            print(f"[evaluate] contract {row['case']:>16s}: FAIL {row['error']}")

    # ---- Score: geometric mean of baseline_ms / cand_ms over official cases --
    score = math.exp(sum(math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    result["score"] = float(score) if math.isfinite(score) else 0.0
    result["timed_cases"] = len(speedups)

    official_ok = official_passed == len(doc["cases"])
    supplementary_ok = supplementary_passed == len(doc["supplementary"])
    contract_ok = result["contract_checks"]["passed"] == result["contract_checks"]["total"]
    full_passed = bool(official_ok and supplementary_ok and contract_ok and baseline_ok)
    result["official"] = {"passed": official_passed, "total": len(doc["cases"])}
    result["supplementary"]["passed"] = supplementary_passed
    result["full_passed"] = full_passed
    result["status"] = "passed" if full_passed else "failed"
    if full_passed:
        result["reason"] = (
            "All 20 official cases, all supplementary cases and all contract checks passed; "
            "score = geometric mean of baseline_ms/cand_ms over the 20 official cases vs the "
            f"pinned performance baseline {identity['kind']} (correctness oracle: "
            f"{identity['oracle_kind']}; baseline exact on {base['passed']}/{base['total']} "
            f"cases with {len(base['known_deviations'])} declared FlagGems INT_MIN sign "
            "deviation(s), reported in baseline.known_deviations)."
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{len(doc['cases'])}, supplementary "
            f"{supplementary_passed}/{len(doc['supplementary'])}, contract "
            f"{result['contract_checks']['passed']}/{result['contract_checks']['total']}, "
            f"baseline exact {result['baseline']['passed']}/{result['baseline']['total']} "
            f"(unexpected {len(result['baseline']['unexpected_failures'])}); "
            f"score over {len(speedups)} timed official cases."
        )
    result["elapsed_s"] = round(time.time() - started, 3)
    write_json(Path(args.output) / "result.json", result)
    print(
        "[evaluate] SUMMARY "
        f"status={result['status']} full_passed={result['full_passed']} score={result['score']:.6f} "
        f"baseline={identity['kind']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"contract={result['contract_checks']['passed']}/{result['contract_checks']['total']} "
        f"baseline_exact={result['baseline']['passed']}/{result['baseline']['total']} "
        f"baseline_known_dev={len(result['baseline']['known_deviations'])} "
        f"timed_cases={result['timed_cases']} elapsed_s={result['elapsed_s']} "
        f"source_sha256={result['source_sha256'][:16]}"
    )
    return 0 if full_passed else 1


def main():
    parser = argparse.ArgumentParser(description="Gcd CANNBench-faithful task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for Gcd task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
