#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ScatterBlockUpdate optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Semantics follow CANNBench official-tasks v2.1.1 `level3/ScatterBlockUpdate`:

  * Official cases: 20 cases copied verbatim from the imported v2.1.1
    `cases.json` (shape, dtype, value_range, note).
  * Input construction mirrors the official golden `get_input` hook: indices
    are the regular distinct mapping `(k // bs, k % bs)` for k in 0..T-1,
    independent of the case value_range for indices; `input` and `update` are
    uniform random in the case value_range with a deterministic per-case seed.
  * Correctness: `output = input.clone(); output[rows, cols, :] = update` is
    the golden (fast distinct-index branch of the official golden).  The
    candidate must update `input` in place, return a tensor sharing the input
    storage with the same shape/dtype, leave `indices`/`update` untouched, and
    match the golden **bit-for-bit** (a pure copy; NaN payloads, -0.0 and
    int8 extremes included).  This is stricter than the CANNBench
    relative-error thresholds but exact for a copy operator.
  * Supplementary cases: non-contiguous input/update/indices (strided views),
    negative indices, non-power-of-two D, int32/int64 indices, special float
    values.  They are correctness-only.
  * Timing: full-call CUDA-event latency on cuda:0, candidate vs a
    correctness-preserving PyTorch CUDA reference:

        def baseline(input, indices, update):
            input[indices[:, 0], indices[:, 1]] = update
            return input

    which is the in-place semantics of the operator contract (the official
    golden additionally clones `input`; cloning is NOT part of the operator
    contract and is not timed here).  Baseline and candidate run on separate
    copies; warmup 10 calls; 7 interleaved trials with alternating order;
    per-call ms = CUDA elapsed / iters; reported value = median over trials.
    The iteration count is derived from the moved bytes to keep each trial
    around tens of milliseconds.  Input mutation during timing is detected and
    invalidates the case.
  * Score = geometric mean of baseline_ms / candidate_ms over the 20 official
    cases; reported only when all 20 official and all 16 supplementary cases
    pass.  `full_passed` requires both suites.

Only tensor metadata and host-side scheduling appear outside the candidate;
all device work must be Triton (checked by review, gate is `none`).
"""

import sys

sys.dont_write_bytecode = True  # keep the task directory free of __pycache__

import argparse
import hashlib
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
EVAL_SEED = 0
OP_NAME = "ScatterBlockUpdate"
OFFICIAL_CASE_PREFIX = "level3/ScatterBlockUpdate"

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int8": torch.int8,
    "int32": torch.int32,
    "int64": torch.int64,
}

TIMING_WARMUP = 10
TIMING_TRIALS = 7


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cases():
    official = json.loads((HERE / "cases.json").read_text())
    supplementary = json.loads((HERE / "supplementary_cases.json").read_text())
    return {"cases": official, "supplementary": supplementary}


def load_candidate(path):
    spec = importlib.util.spec_from_file_location("scatter_block_update_candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "scatter_block_update"):
        raise AttributeError("candidate must define scatter_block_update(input, indices, update)")
    return module.scatter_block_update


def case_seed(case, suite):
    cid = case["case_id"]
    if suite == "official":
        key = f"{OFFICIAL_CASE_PREFIX}_{cid}"
    else:
        key = f"{OFFICIAL_CASE_PREFIX}_supplementary_{cid}"
    digest = hashlib.sha256(key.encode()).digest()
    return (EVAL_SEED + int.from_bytes(digest[:8], "big")) % (2 ** 31)


def _gen_uniform(shape, dtype, lo, hi, gen):
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        t = torch.rand(shape, dtype=torch.float64, generator=gen) * (hi - lo) + lo
        return t.to(dtype)
    return torch.randint(int(lo), int(hi) + 1, shape, generator=gen, dtype=torch.int64).to(dtype)


def _make_noncontig(tensor, pad, dim):
    """Mirror golden.make_noncontig: pad `dim` so the tensor is a strided view."""
    shape = list(tensor.shape)
    shape[dim] += pad
    padded = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(0, tensor.shape[dim])
    padded[tuple(slices)] = tensor
    return padded[tuple(slices)]


def _inject_special(inp, upd):
    """Inject NaN/Inf/-0.0 bit patterns into a float tensor pair (in place)."""
    if not inp.is_floating_point():
        return
    flat_i = inp.reshape(-1)
    n = flat_i.numel()
    if n >= 8:
        flat_i[0] = float("inf")
        flat_i[1] = float("-inf")
        flat_i[2] = float("nan")
        flat_i[3] = -0.0
        flat_i[4] = 0.0
        flat_i[5] = 1e-30
        flat_i[6] = -1e-30
        flat_i[7] = 3.4028234663852886e38 if inp.dtype == torch.float32 else 6.5504e4
    flat_u = upd.reshape(-1)
    m = flat_u.numel()
    if m >= 8:
        flat_u[0] = float("nan")
        flat_u[1] = float("inf")
        flat_u[2] = float("-inf")
        flat_u[3] = -0.0
        flat_u[4] = 0.0
        flat_u[5] = -1e-30
        flat_u[6] = 1e-30
        flat_u[7] = -3.4028234663852886e38 if upd.dtype == torch.float32 else -6.5504e4


def build_device_inputs(case, suite):
    """Return (input, indices, update) on cuda:0 following the case spec."""
    gen = torch.Generator(device="cpu").manual_seed(case_seed(case, suite))
    shapes = case["input_shape"]
    dtypes = case["dtype"]
    bn, bs, d = (int(x) for x in shapes[0])
    t = int(shapes[1][0])
    in_dt = DTYPE_MAP[dtypes[0]]
    idx_dt = DTYPE_MAP[dtypes[1]]
    upd_dt = DTYPE_MAP[dtypes[2]]
    vr = case["value_range"]

    inp_cpu = _gen_uniform((bn, bs, d), in_dt, vr[0][0], vr[0][1], gen)
    upd_cpu = _gen_uniform((t, d), upd_dt, vr[2][0], vr[2][1], gen)
    if case.get("special"):
        _inject_special(inp_cpu, upd_cpu)

    kind = case.get("kind", "regular")
    if kind == "regular":
        k = torch.arange(t, dtype=torch.int64)
        rows = k // bs
        cols = k % bs
    elif kind in ("random", "negative"):
        if t > bn * bs:
            raise ValueError(f"T={t} exceeds distinct destinations bn*bs={bn * bs}")
        perm = torch.randperm(bn * bs, generator=gen)[:t]
        rows = perm // bs
        cols = perm % bs
        if kind == "negative":
            neg_r = torch.rand((t,), generator=gen) < 0.5
            neg_c = torch.rand((t,), generator=gen) < 0.5
            rows = torch.where(neg_r, rows - bn, rows)
            cols = torch.where(neg_c, cols - bs, cols)
    else:
        raise ValueError(f"unknown case kind {kind!r}")

    dev = torch.device(DEVICE)
    inp = inp_cpu.to(dev)
    upd = upd_cpu.to(dev)
    rows_dev = rows.to(dev).to(idx_dt)
    cols_dev = cols.to(dev).to(idx_dt)

    if case.get("indices_noncontig"):
        storage = torch.empty((2, t), dtype=idx_dt, device=dev)
        storage[0] = rows_dev
        storage[1] = cols_dev
        idx = storage.t()  # shape (t, 2), stride (1, t)
    else:
        idx = torch.stack([rows_dev, cols_dev], dim=1)

    if case.get("input_pad"):
        dim, pad = case["input_pad"]
        inp = _make_noncontig(inp, int(pad), int(dim))
    if case.get("update_pad"):
        dim, pad = case["update_pad"]
        upd = _make_noncontig(upd, int(pad), int(dim))
    return inp, idx, upd


def golden_scatter(input, indices, update):
    """Official golden fast branch: clone input, assign indexed rows."""
    output = input.clone()
    if indices.shape[0] == 0:
        return output
    rows, cols = indices.to(torch.int64).unbind(dim=1)
    output[rows, cols, :] = update.to(dtype=output.dtype)
    return output


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8).cpu()


def bitwise_equal(a, b):
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    return torch.equal(_bytes(a), _bytes(b))


def _mismatch_summary(a, b):
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return {
            "shape_a": list(a.shape),
            "shape_b": list(b.shape),
            "dtype_a": str(a.dtype),
            "dtype_b": str(b.dtype),
        }
    if a.numel() == 0:
        return {}
    ba = _bytes(a)
    bb = _bytes(b)
    neq = ba != bb
    idxs = neq.nonzero(as_tuple=False).reshape(-1)
    first = int(idxs[0].item()) if idxs.numel() else -1
    return {
        "mismatch_bytes": int(neq.sum().item()),
        "total_bytes": int(ba.numel()),
        "first_byte_offset": first,
    }


def call_candidate(func, inp, idx, upd):
    ret = func(inp, idx, upd)
    torch.cuda.synchronize()
    return ret


def check_case(case, suite, cand_func):
    """Correctness + in-place contract for one case."""
    result = {
        "case_id": case["case_id"],
        "suite": suite,
        "outputs_pass": False,
    }
    try:
        inp, idx, upd = build_device_inputs(case, suite)
        expected = golden_scatter(inp, idx, upd)
        upd_copy = upd.clone()
        idx_copy = idx.clone()
        inp_ptr = inp.data_ptr()
        inp_storage = inp.untyped_storage().data_ptr()
        result["seed"] = case_seed(case, suite)

        t0 = time.time()
        ret = call_candidate(cand_func, inp, idx, upd)
        result["elapsed_s"] = round(time.time() - t0, 6)

        if not torch.is_tensor(ret):
            result["structure_error"] = f"candidate returned {type(ret).__name__}, not a tensor"
            return result
        if tuple(ret.shape) != tuple(inp.shape):
            result["structure_error"] = (
                f"returned shape {tuple(ret.shape)} != input shape {tuple(inp.shape)}"
            )
            return result
        if ret.dtype != inp.dtype:
            result["structure_error"] = f"returned dtype {ret.dtype} != input dtype {inp.dtype}"
            return result
        if ret.device != inp.device:
            result["structure_error"] = f"returned device {ret.device} != input device {inp.device}"
            return result
        if ret.data_ptr() != inp_ptr or ret.untyped_storage().data_ptr() != inp_storage:
            result["structure_error"] = (
                "candidate did not update input in place: returned tensor does not share "
                "the input storage"
            )
            return result

        result["inplace_ok"] = True
        result["update_unchanged"] = bool(bitwise_equal(upd, upd_copy))
        result["indices_unchanged"] = bool(bitwise_equal(idx, idx_copy))
        if not result["update_unchanged"]:
            result["structure_error"] = "candidate mutated the update tensor"
            return result
        if not result["indices_unchanged"]:
            result["structure_error"] = "candidate mutated the indices tensor"
            return result

        if not bitwise_equal(inp, expected):
            result["structure_error"] = "output mismatch vs golden (bitwise)"
            result["mismatch"] = _mismatch_summary(inp, expected)
            return result

        result["outputs_pass"] = True
        return result
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        return result


def baseline_scatter(inp, idx, upd):
    inp[idx[:, 0], idx[:, 1]] = upd
    return inp


def timing_iters_for_case(case):
    shapes = case["input_shape"]
    dtypes = case["dtype"]
    t = int(shapes[1][0])
    d = int(shapes[0][2])
    es = torch.empty((), dtype=DTYPE_MAP[dtypes[0]]).element_size()
    isz = torch.empty((), dtype=DTYPE_MAP[dtypes[1]]).element_size()
    nbytes = max(1, t * d * es * 2 + t * 2 * isz + t * 8)
    return max(20, min(1500, int(6e10 // nbytes)))


def _bench_ms(fn, iters):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bench_case(case, cand_func):
    """Interleaved candidate vs PyTorch baseline timing for one official case."""
    inp, idx, upd = build_device_inputs(case, "official")
    expected = golden_scatter(inp, idx, upd)
    cand_inp = inp.clone()
    base_inp = inp.clone()
    del inp
    upd_copy = upd.clone()
    idx_copy = idx.clone()

    base_fn = lambda: baseline_scatter(base_inp, idx, upd)  # noqa: E731
    cand_fn = lambda: cand_func(cand_inp, idx, upd)  # noqa: E731

    with torch.no_grad():
        for _ in range(TIMING_WARMUP):
            base_fn()
            cand_fn()
        torch.cuda.synchronize()

        iters = timing_iters_for_case(case)
        base_ms_list = []
        cand_ms_list = []
        for trial in range(TIMING_TRIALS):
            if trial % 2 == 0:
                b = _bench_ms(base_fn, iters)
                c = _bench_ms(cand_fn, iters)
            else:
                c = _bench_ms(cand_fn, iters)
                b = _bench_ms(base_fn, iters)
            base_ms_list.append(b)
            cand_ms_list.append(c)

    mutated = False
    mutation_detail = ""
    if not bitwise_equal(cand_inp, expected):
        mutated = True
        mutation_detail = "candidate timing input differs from golden output after repeated calls"
    if not bitwise_equal(base_inp, expected):
        mutation_detail += "; baseline timing input differs from golden output"
    if not bitwise_equal(upd, upd_copy):
        mutated = True
        mutation_detail += "; update mutated during timing"
    if not bitwise_equal(idx, idx_copy):
        mutated = True
        mutation_detail += "; indices mutated during timing"

    base_ms = statistics.median(base_ms_list)
    cand_ms = statistics.median(cand_ms_list)
    speedup = base_ms / cand_ms if cand_ms > 0 else float("inf")
    return {
        "baseline_ms": base_ms,
        "cand_ms": cand_ms,
        "speedup": speedup,
        "timing_iters": iters,
        "baseline_raw_ms": base_ms_list,
        "cand_raw_ms": cand_ms_list,
        "mutation_detected": bool(mutated),
        "mutation_detail": mutation_detail,
    }


def device_info():
    props = torch.cuda.get_device_properties(DEVICE_INDEX)
    return {
        "name": torch.cuda.get_device_name(DEVICE_INDEX),
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_bytes": int(props.total_memory),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def run_preflight(args):
    source_path = Path(args.source).resolve()
    doc = load_cases()
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(doc["cases"]) + len(doc["supplementary"]),
        "official": {"passed": 0, "total": len(doc["cases"])},
        "supplementary": {"passed": 0, "total": len(doc["supplementary"])},
        "cases": [],
        "source_sha256": sha256_file(source_path),
        "device": device_info(),
    }
    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        _write_output(args.output, "preflight.json", result)
        _print_preflight_summary(result)
        return 1

    t_start = time.time()
    for suite, key in (("official", "cases"), ("supplementary", "supplementary")):
        for case in doc[key]:
            check = check_case(case, suite, cand_func)
            result["cases"].append(check)
            if check.get("outputs_pass"):
                result[suite]["passed"] += 1
                result["passed"] += 1
                print(f"[preflight] {suite:13s} case {str(case['case_id']):>4s}: PASS")
            else:
                print(
                    f"[preflight] {suite:13s} case {str(case['case_id']):>4s}: FAIL "
                    f"{check.get('structure_error') or check.get('error')}"
                )
    result["elapsed_s"] = round(time.time() - t_start, 3)
    result["status"] = "passed" if result["passed"] == result["total"] else "failed"
    _write_output(args.output, "preflight.json", result)
    _print_preflight_summary(result)
    return 0 if result["status"] == "passed" else 1


def _print_preflight_summary(result):
    print(
        "[preflight] SUMMARY "
        f"status={result['status']} passed={result['passed']}/{result['total']} "
        f"official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"elapsed_s={result.get('elapsed_s')} source_sha256={result['source_sha256'][:16]}"
    )


def run_evaluate(args):
    source_path = Path(args.source).resolve()
    doc = load_cases()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "cases": [],
        "failed_cases": [],
        "official": {"passed": 0, "total": len(doc["cases"])},
        "supplementary": {"passed": 0, "total": len(doc["supplementary"])},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        "device": device_info(),
        "timing": {
            "warmup": TIMING_WARMUP,
            "trials": TIMING_TRIALS,
            "metric": "median full-call CUDA-event latency (ms); interleaved, alternating order",
            "baseline": "in-place PyTorch advanced-indexing assignment input[idx[:,0], idx[:,1]] = update",
        },
        "reason": "",
    }
    try:
        cand_func = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        _write_output(args.output, "result.json", result)
        _print_evaluate_summary(result)
        return 1

    t_start = time.time()
    speedups = []
    official_passed = 0
    supplementary_passed = 0

    for case in doc["cases"]:
        cid = case["case_id"]
        check = check_case(case, "official", cand_func)
        row = {
            "case_id": cid,
            "suite": "official",
            "note": case.get("note", ""),
            "correctness": "passed" if check.get("outputs_pass") else "failed",
        }
        if check.get("outputs_pass"):
            official_passed += 1
            row["outputs_pass"] = True
        else:
            row["outputs_pass"] = False
            fail = {
                "case_id": cid,
                "suite": "official",
                "error": check.get("structure_error") or check.get("error") or "mismatch",
            }
            if check.get("mismatch"):
                fail["mismatch"] = check["mismatch"]
            if check.get("traceback"):
                fail["traceback"] = check["traceback"]
            result["failed_cases"].append(fail)

        if check.get("inplace_ok"):
            try:
                timing = bench_case(case, cand_func)
                if timing["mutation_detected"]:
                    if row["outputs_pass"]:
                        official_passed -= 1
                    row["outputs_pass"] = False
                    row["correctness"] = "failed"
                    row["error"] = "mutation during timing: " + timing["mutation_detail"]
                    result["failed_cases"].append(
                        {"case_id": cid, "suite": "official", "error": row["error"]}
                    )
                row.update(
                    {
                        "baseline_ms": round(timing["baseline_ms"], 6),
                        "cand_ms": round(timing["cand_ms"], 6),
                        "speedup": round(timing["speedup"], 6),
                        "timing_iters": timing["timing_iters"],
                        "timing_raw_ms": {
                            "baseline": [round(x, 6) for x in timing["baseline_raw_ms"]],
                            "cand": [round(x, 6) for x in timing["cand_raw_ms"]],
                        },
                    }
                )
                if (
                    row["outputs_pass"]
                    and math.isfinite(timing["speedup"])
                    and timing["cand_ms"] > 0
                ):
                    speedups.append(timing["speedup"])
                print(
                    f"[evaluate] case {cid:>2d} {case['dtype'][0]:>8s} "
                    f"base={timing['baseline_ms']:9.4f}ms cand={timing['cand_ms']:9.4f}ms "
                    f"speedup={timing['speedup']:8.3f}x pass={row['outputs_pass']}"
                )
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"timing failed: {type(exc).__name__}: {exc}"
                row["traceback"] = traceback.format_exc(limit=4)
                result["failed_cases"].append(
                    {"case_id": cid, "suite": "official", "error": row["error"]}
                )
                print(f"[evaluate] case {cid:>2d}: TIMING FAILED {row['error']}")
        else:
            print(
                f"[evaluate] case {cid:>2d}: CANDIDATE FAILED "
                f"{check.get('structure_error') or check.get('error')}"
            )
        result["cases"].append(row)
        result["elapsed_s"] = round(time.time() - t_start, 3)

    for case in doc["supplementary"]:
        check = check_case(case, "supplementary", cand_func)
        if check.get("outputs_pass"):
            supplementary_passed += 1
            print(f"[evaluate] supplementary case {case['case_id']}: PASS")
        else:
            fail = {
                "case_id": case["case_id"],
                "suite": "supplementary",
                "error": check.get("structure_error") or check.get("error") or "mismatch",
            }
            if check.get("mismatch"):
                fail["mismatch"] = check["mismatch"]
            if check.get("traceback"):
                fail["traceback"] = check["traceback"]
            result["failed_cases"].append(fail)
            print(
                f"[evaluate] supplementary case {case['case_id']}: FAIL "
                f"{fail['error']}"
            )
        result["elapsed_s"] = round(time.time() - t_start, 3)

    result["official"] = {"passed": official_passed, "total": len(doc["cases"])}
    result["supplementary"] = {
        "passed": supplementary_passed,
        "total": len(doc["supplementary"]),
    }
    if speedups:
        score = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    else:
        score = 0.0
    result["score"] = float(score) if math.isfinite(score) else 0.0
    result["timed_cases"] = len(speedups)

    official_ok = official_passed == len(doc["cases"])
    supplementary_ok = supplementary_passed == len(doc["supplementary"])
    result["full_passed"] = bool(official_ok and supplementary_ok)
    result["status"] = "passed" if result["full_passed"] else "failed"
    if result["full_passed"]:
        result["reason"] = (
            "20 official + 16 supplementary cases passed (bitwise golden match, in place); "
            "score is the geometric mean of per-case speedups vs the in-place PyTorch "
            "advanced-indexing baseline"
        )
    else:
        result["reason"] = (
            f"FAILED: official {official_passed}/{len(doc['cases'])}, supplementary "
            f"{supplementary_passed}/{len(doc['supplementary'])}; score over "
            f"{len(speedups)} timed official cases vs the in-place PyTorch baseline; "
            "full_passed requires all official and supplementary cases to pass"
        )
    result["elapsed_s"] = round(time.time() - t_start, 3)
    _write_output(args.output, "result.json", result)
    _print_evaluate_summary(result)
    return 0 if result["full_passed"] else 1


def _print_evaluate_summary(result):
    print(
        "[evaluate] SUMMARY "
        f"status={result['status']} full_passed={result['full_passed']} "
        f"score={result['score']:.6f} official={result['official']['passed']}/{result['official']['total']} "
        f"supplementary={result['supplementary']['passed']}/{result['supplementary']['total']} "
        f"timed_cases={result.get('timed_cases', 0)} elapsed_s={result.get('elapsed_s')} "
        f"source_sha256={result['source_sha256'][:16]}"
    )


def _write_output(output_dir, filename, payload):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / filename).write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="ScatterBlockUpdate CANNBench-faithful task evaluator"
    )
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True, help="path to candidate python file")
    parser.add_argument("--output", required=True, help="output directory")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device is required for ScatterBlockUpdate task evaluation")
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
