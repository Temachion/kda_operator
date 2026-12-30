#!/usr/bin/env python3
"""Trusted task-mode evaluator for the upsample_bilinear2d task on Hygon BW1000.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract (copied from the frozen delivered ``operators/upsample_bilinear2d``
contract):
  * API: ``run(input, output_size, align_corners=False, scales_h=None,
    scales_w=None) -> out``; a new contiguous NCHW tensor of shape
    ``(N, C, OH, OW)`` in the input dtype/device, matching the PyTorch
    ``aten.upsample_bilinear2d`` coordinate map and clamping; no alias of the
    input storage, input not mutated, and the input may be a non-contiguous
    strided view (the output is still dense contiguous).
  * Correctness oracle: ``reference.py`` (``aten.upsample_bilinear2d``).
    It is used for value/shape/dtype/alias/layout/stream checks and is NOT the
    timing denominator.
  * Performance baseline (speedup denominator): ``baseline.py``, the pinned
    FlagGems 5.4.0 ``upsample_bilinear2d`` (full-call Python function) with the
    exact autotune space FlagGems resolves on Hygon.  ``eval.py`` validates the
    baseline on every official correctness case before timing.
  * Timing cases: the 6 official timing cases from ``timing.jsonl``; the score
    is the geometric mean of ``baseline_ms / candidate_ms``.

Scores are ``flag_gems_hygon_upsample_bilinear2d``-series only (Hygon BW1000,
torch 2.9.0); never compare with CANN/Ascend, NVIDIA, or ``dcu_native_pytorch``
records.
"""

import sys

sys.dont_write_bytecode = True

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
TIMING_WARMUP = 5
TIMING_TRIALS = 11
TIMING_ITERS_BY_NUMEL = (
    (1 << 16, 200),
    (1 << 20, 80),
    (1 << 22, 30),
    (1 << 24, 10),
)
TOKENS = ("run", "upsample_bilinear2d")
SUPPLEMENTARY = 24
CONTRACT = 8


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
    return {
        "device": torch.cuda.get_device_name(DEVICE_INDEX),
        "device_index": DEVICE_INDEX,
        "device_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "visible_env": env,
    }


def load_cases():
    return [json.loads(line) for line in (HERE / "correctness.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]


def load_timing_cases():
    return [json.loads(line) for line in (HERE / "timing.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]


def load_reference():
    spec = importlib.util.spec_from_file_location("upsample_reference", str(HERE / "reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(input, output_size, align_corners)")
    return module


def load_baseline():
    spec = importlib.util.spec_from_file_location("upsample_baseline", str(HERE / "baseline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("baseline.py must define callable run(input, output_size, align_corners)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("upsample_candidate", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run/upsample_bilinear2d")
    return func


def baseline_identity(baseline):
    return {
        "kind": str(getattr(baseline, "BASELINE_KIND", "flag_gems_hygon_upsample_bilinear2d")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "FlagGems upsample_bilinear2d (full-call)")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_upsample_bilinear2d_pytorch_v1")),
    }


def dtype_of(spec):
    return getattr(torch, spec.get("dtype", "float32"))


def make_input(case):
    """Build the input tensor for a case via the frozen oracle's generator."""
    spec = case["inputs"]["spec"]
    dtype = dtype_of(spec)
    g = torch.Generator().manual_seed(case.get("seed", 0))
    x = torch.randn(tuple(spec["shape"]), generator=g).to(dtype=dtype, device=DEVICE)
    return x


def tolerance_of(case, dtype_str):
    tol = case.get("tolerance") or {}
    if "atol" in tol:
        return float(tol["atol"]), float(tol["rtol"])
    if dtype_str == "float32":
        return 1e-4, 1e-4
    return 15e-3, 15e-3


def check_values(out, ref, atol, rtol):
    d = (out.float() - ref.float()).abs()
    limit = atol + rtol * ref.float().abs()
    return int((d > limit).sum().item())


def check_case(case, suite, think):
    spec = case["inputs"]["spec"]
    dtype_str = spec.get("dtype", "float32")
    atol, rtol = tolerance_of(case, dtype_str)
    row = {"case_id": case.get("name"), "suite": suite, "tolerance": {"atol": atol, "rtol": rtol}}
    try:
        x = make_input(case)
        out_size = list(spec["output_size"])
        ac = bool(spec.get("align_corners", False))
        ref = torch.ops.aten.upsample_bilinear2d(x, out_size, ac, None, None)
        out = think(x, out_size, ac)
        if not isinstance(out, torch.Tensor):
            raise AssertionError("candidate did not return a tensor")
        exp_shape = (int(x.shape[0]), int(x.shape[1]), int(out_size[0]), int(out_size[1]))
        if tuple(out.shape) != exp_shape:
            raise AssertionError(f"shape mismatch: {tuple(out.shape)} != {exp_shape}")
        if out.dtype != x.dtype:
            raise AssertionError(f"dtype mismatch: {out.dtype} != {x.dtype}")
        if out.device != x.device:
            raise AssertionError("output device mismatch")
        if not out.is_contiguous():
            raise AssertionError("output is not contiguous")
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise AssertionError("non-finite output")
        v = check_values(out, ref, atol, rtol)
        row["violations"] = v
        if v != 0:
            raise AssertionError(f"{v} values outside atol={atol} rtol={rtol}")
        row["passed"] = True
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_supplementary(reference, think):
    """Extra shapes / layouts / edge outputs beyond the 18 frozen cases."""
    rows = []
    extra = [
        ("float16", [2, 4, 16, 16], [32, 32], False),
        ("float16", [2, 4, 16, 16], [32, 32], True),
        ("float16", [1, 8, 33, 17], [65, 33], False),
        ("bfloat16", [1, 8, 33, 17], [65, 33], False),
        ("float32", [3, 5, 19, 23], [7, 5], False),     # downscale
        ("float32", [3, 5, 19, 23], [7, 5], True),
        ("float16", [1, 1, 1, 1], [4, 4], False),
        ("bfloat16", [1, 1, 1, 1], [1, 1], True),
        ("float32", [2, 2, 3, 3], [6, 6], False),
        ("float16", [2, 2, 128, 128], [256, 256], False),
        ("float32", [2, 2, 128, 128], [256, 256], False),
        ("bfloat16", [2, 2, 128, 128], [256, 256], False),
        ("float16", [4, 8, 31, 29], [62, 58], False),
        ("float32", [1, 16, 64, 64], [128, 128], False),
        ("bfloat16", [1, 16, 64, 64], [128, 128], False),
        ("float16", [1, 3, 7, 9], [14, 18], True),
        ("float16", [1, 3, 7, 9], [15, 19], False),
        ("float32", [1, 3, 7, 9], [1, 13], False),
        ("float16", [1, 3, 7, 9], [13, 1], True),
        ("bfloat16", [2, 3, 5, 7], [10, 14], False),
        ("float32", [2, 3, 5, 7], [10, 14], True),
        ("float16", [1, 3, 7, 9], [7, 9], False),
        ("bfloat16", [1, 3, 7, 9], [7, 9], True),
        ("float32", [1, 3, 7, 9], [13, 17], False),
    ]
    for i, (dtype_str, shape, out_size, ac) in enumerate(extra):
        case = {
            "name": f"S_{i}_{dtype_str}_{'x'.join(map(str, shape))}_{'x'.join(map(str, out_size))}_{int(ac)}",
            "inputs": {"spec": {"dtype": dtype_str, "shape": list(shape), "output_size": list(out_size), "align_corners": ac}},
            "seed": 5000 + i,
            "tolerance": {"atol": 1e-4 if dtype_str == "float32" else 15e-3,
                          "rtol": 1e-4 if dtype_str == "float32" else 15e-3},
        }
        row = check_case(case, "supplementary", think)
        rows.append(row)
    return rows


def check_contract(reference, candidate, baseline):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # fresh output / non-alias / no input mutation
    try:
        x = torch.randn((1, 2, 8, 8), dtype=torch.float16, device=DEVICE)
        before = x.clone()
        a = candidate(x, [16, 16], False)
        b = candidate(x, [16, 16], False)
        torch.cuda.synchronize()
        assert a.data_ptr() != x.data_ptr(), "output aliases input storage"
        assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr(), "two calls share output storage"
        assert torch.equal(x, before), "candidate mutated input"
        add("fresh_output_non_alias", True)
    except Exception as exc:  # noqa: BLE001
        add("fresh_output_non_alias", False, f"{type(exc).__name__}: {exc}")

    # output_size == input size (identity) still matches aten
    try:
        x = torch.randn((1, 2, 8, 8), dtype=torch.float32, device=DEVICE)
        out = candidate(x, [8, 8], False)
        ref = torch.ops.aten.upsample_bilinear2d(x, [8, 8], False, None, None)
        torch.cuda.synchronize()
        assert check_values(out, ref, 1e-4, 1e-4) == 0, "identity output mismatch"
        add("identity_ratio", True)
    except Exception as exc:  # noqa: BLE001
        add("identity_ratio", False, f"{type(exc).__name__}: {exc}")

    # align_corners True vs False must differ on an asymmetric size
    try:
        x = torch.randn((1, 2, 5, 3), dtype=torch.float32, device=DEVICE)
        a = candidate(x, [9, 7], True)
        b = candidate(x, [9, 7], False)
        torch.cuda.synchronize()
        assert not torch.equal(a, b), "align_corners True/False produced identical output"
        add("align_corners_distinction", True)
    except Exception as exc:  # noqa: BLE001
        add("align_corners_distinction", False, f"{type(exc).__name__}: {exc}")

    # explicit positive scales: matches aten with the same scales
    try:
        x = torch.randn((1, 2, 8, 8), dtype=torch.float32, device=DEVICE)
        out = candidate(x, [16, 16], False, 2.0, 2.0)
        ref = torch.ops.aten.upsample_bilinear2d(x, [16, 16], False, 2.0, 2.0)
        torch.cuda.synchronize()
        assert check_values(out, ref, 1e-4, 1e-4) == 0, "explicit scales mismatch"
        add("explicit_scales", True)
    except Exception as exc:  # noqa: BLE001
        add("explicit_scales", False, f"{type(exc).__name__}: {exc}")

    # non-default stream: result is produced on the active stream
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        x = torch.randn((1, 4, 16, 16), dtype=torch.float16, device=DEVICE)
        ref = torch.ops.aten.upsample_bilinear2d(x, [32, 32], False, None, None)
        with torch.cuda.stream(stream):
            out = candidate(x, [32, 32], False)
            out_cpu = out.to("cpu")
        stream.synchronize()
        torch.cuda.synchronize()
        assert check_values(out_cpu, ref.cpu(), 15e-3, 15e-3) == 0, "non-default stream result mismatch"
        add("non_default_stream", True)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # strided (non-contiguous) input view: still correct, dense contiguous output
    try:
        base = torch.randn((1, 2, 8, 16), dtype=torch.float16, device=DEVICE)
        view = base[:, :, :, ::2]
        assert not view.is_contiguous()
        out = candidate(view, [16, 8], False)
        ref = torch.ops.aten.upsample_bilinear2d(view, [16, 8], False, None, None)
        torch.cuda.synchronize()
        assert out.is_contiguous() and tuple(out.shape) == (1, 2, 16, 8), "strided view output layout wrong"
        assert check_values(out, ref, 15e-3, 15e-3) == 0, "strided input mismatch"
        add("strided_input", True)
    except Exception as exc:  # noqa: BLE001
        add("strided_input", False, f"{type(exc).__name__}: {exc}")

    # negative spikes / large magnitudes (special values)
    try:
        x = torch.randn((1, 2, 8, 8), dtype=torch.float32, device=DEVICE) * 1e3
        x[0, 0, 0, 0] = 65504.0
        x[0, 1, 3, 3] = -65504.0
        out = candidate(x, [16, 16], False)
        ref = torch.ops.aten.upsample_bilinear2d(x, [16, 16], False, None, None)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        assert check_values(out, ref, 1e-3, 1e-3) == 0, "special value mismatch"
        add("special_values", True)
    except Exception as exc:  # noqa: BLE001
        add("special_values", False, f"{type(exc).__name__}: {exc}")

    # baseline sanity: baseline must satisfy the same basic contract
    try:
        x = torch.randn((1, 2, 8, 8), dtype=torch.float16, device=DEVICE)
        v = baseline(x, [16, 16], False)
        ref = torch.ops.aten.upsample_bilinear2d(x, [16, 16], False, None, None)
        torch.cuda.synchronize()
        assert tuple(v.shape) == (1, 2, 16, 16) and v.dtype == x.dtype
        assert check_values(v, ref, 15e-3, 15e-3) == 0, "baseline output mismatch"
        add("baseline_sanity", True)
    except Exception as exc:  # noqa: BLE001
        add("baseline_sanity", False, f"{type(exc).__name__}: {exc}")

    return rows


def timing_iters(numel):
    for limit, iters in TIMING_ITERS_BY_NUMEL:
        if numel <= limit:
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


def bench_interleaved(base_fn, cand_fn, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
    for _ in range(warmup):
        base_fn()
        cand_fn()
    torch.cuda.synchronize()
    base_samples, cand_samples = [], []
    for trial in range(trials):
        if trial % 2 == 0:
            base_samples.append(batch_ms(base_fn, iters))
            cand_samples.append(batch_ms(cand_fn, iters))
        else:
            cand_samples.append(batch_ms(cand_fn, iters))
            base_samples.append(batch_ms(base_fn, iters))
    return (
        statistics.median(base_samples),
        statistics.median(cand_samples),
        {"baseline_ms": [round(x, 6) for x in base_samples],
         "candidate_ms": [round(x, 6) for x in cand_samples]},
    )


def run_preflight(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(cases) + SUPPLEMENTARY + CONTRACT,
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": baseline_identity(baseline),
        "source_sha256": sha256_file(source_path),
        **device_info(),
    }
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc(limit=6)
        write_json(Path(args.output) / "preflight.json", result)
        print("[preflight] SUMMARY status=failed candidate load failed: " + result["error"])
        return 1
    official = [check_case(c, "official", candidate) for c in cases]
    supplementary = run_supplementary(reference, candidate)
    contract = check_contract(reference, candidate, baseline.run)
    passed = sum(r["passed"] for r in official) + sum(r["passed"] for r in supplementary) + sum(r["passed"] for r in contract)
    result["official"]["passed"] = sum(r["passed"] for r in official)
    result["supplementary"]["passed"] = sum(r["passed"] for r in supplementary)
    result["contract_checks"]["passed"] = sum(r["passed"] for r in contract)
    result["passed"] = passed
    result["failed_cases"] = [r for r in official + supplementary if not r["passed"]] + [
        r for r in contract if not r["passed"]
    ]
    result["status"] = "passed" if not result["failed_cases"] else "failed"
    write_json(Path(args.output) / "preflight.json", result)
    print(f"[preflight] SUMMARY status={result['status']} passed={passed}/{result['total']}")
    return 0 if result["status"] == "passed" else 1


def run_evaluate(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    timing_cases = load_timing_cases()
    result = {
        "mode": "evaluate",
        "status": "failed",
        "full_passed": False,
        "score": 0.0,
        "raw_score": 0.0,
        "cases": [],
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": SUPPLEMENTARY},
        "contract_checks": {"passed": 0, "total": CONTRACT},
        "baseline": {**baseline_identity(baseline), "passed": 0, "total": len(cases)},
        "timed_cases": 0,
        "source_sha256": sha256_file(source_path),
        **device_info(),
    }
    try:
        candidate = load_candidate(source_path)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"candidate load failed: {type(exc).__name__}: {exc}"
        write_json(Path(args.output) / "result.json", result)
        print("[evaluate] candidate load failed: " + result["error"])
        return 1
    official = [check_case(c, "official", candidate) for c in cases]
    supplementary = run_supplementary(reference, candidate)
    contract = check_contract(reference, candidate, baseline.run)
    base_rows = [check_case(c, "official", baseline.run) for c in cases]
    result["official"]["passed"] = sum(r["passed"] for r in official)
    result["supplementary"]["passed"] = sum(r["passed"] for r in supplementary)
    result["contract_checks"]["passed"] = sum(r["passed"] for r in contract)
    result["baseline"]["passed"] = sum(r["passed"] for r in base_rows)
    result["cases"] = official
    result["supplementary_cases"] = supplementary
    result["contract_rows"] = contract
    result["failed_cases"] = (
        [r for r in official + supplementary if not r["passed"]]
        + [r for r in contract if not r["passed"]]
    )
    all_correct = not result["failed_cases"] and result["baseline"]["passed"] == len(base_rows)
    if not all_correct:
        result["error"] = "correctness or contract check failed"
        write_json(Path(args.output) / "result.json", result)
        print(f"[evaluate] correctness failed: {json.dumps(result['failed_cases'])[:500]}")
        return 1
    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        x = make_input(case)
        out_size = list(spec["output_size"])
        ac = bool(spec.get("align_corners", False))
        iters = timing_iters(x.numel())

        def base_fn(x=x, out_size=out_size, ac=ac):
            return baseline.run(x, out_size, ac)

        def cand_fn(x=x, out_size=out_size, ac=ac):
            return candidate(x, out_size, ac)

        # warm both so the autotuned baseline has resolved its config
        base_fn()
        cand_fn()
        torch.cuda.synchronize()
        base_ms, cand_ms, samples = bench_interleaved(base_fn, cand_fn, iters)
        ratio = base_ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append({
            "name": case.get("name"),
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
            "output_size": out_size,
            "numel": int(x.numel()),
            "iters": iters,
            "baseline_ms": round(base_ms, 6),
            "candidate_ms": round(cand_ms, 6),
            "speedup": round(ratio, 4),
            "samples": samples,
        })
        print(f"[evaluate] {case.get('name')} base={base_ms:.4f}ms cand={cand_ms:.4f}ms speedup={ratio:.3f}")
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["score"] = round(math.exp(sum(math.log(c["speedup"]) for c in per_case) / len(per_case)), 4)
    result["raw_score"] = result["score"]
    result["status"] = "passed"
    result["full_passed"] = True
    write_json(Path(args.output) / "result.json", result)
    print(f"[evaluate] SUMMARY status=passed score={result['score']}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="upsample_bilinear2d trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for upsample_bilinear2d task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
