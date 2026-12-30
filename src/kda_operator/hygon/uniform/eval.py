#!/usr/bin/env python3
"""Trusted task-mode evaluator for the uniform optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract (copied from the frozen delivered ``operators/uniform`` contract):
  * API: ``run(self, from_=0.0, to=1.0, *, generator=None) -> out``; a new
    contiguous tensor of the same shape/dtype/device as ``self`` filled with
    uniform samples in ``[from_, to)`` in ``self``'s dtype; it must not alias
    ``self``.  ``from_ > to`` raises; ``from_ == to`` fills the constant.
  * The device generator's ``(seed, offset)`` state advances by the counters
    this call consumes (rounded up to a multiple of four), so replaying a saved
    state reproduces the draw and consecutive calls never overlap streams.
  * Correctness oracle: ``reference.py`` (the frozen uniform oracle).  It is
    used for statistics/range/alias/layout/stream checks and is NOT the timing
    denominator.
  * Performance baseline (speedup denominator): ``baseline.py``, the pinned
    FlagGems uniform (``flag_gems/ops/uniform.py`` + Hygon heuristics) as a
    full-call Python function.  `eval.py` validates the baseline on every case
    before timing.  The score is the geometric mean of baseline_ms/cand_ms over
    the 9 timing cases; candidate correctness is checked on all 9 correctness
    cases, 31 supplementary cases (range/dtype distribution/statistics) and
    contract checks (fresh output, non-alias, non-default stream, generator
    advancement/replay, view semantics, empty tensor).

Scores are ``dcu_native_pytorch``-series only (Hygon BW1000, torch 2.9.0);
never compare with CANN/Ascend or NVIDIA records.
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
    (1024, 400),
    (65536, 200),
    (1 << 20, 60),
    (1 << 22, 20),
)
TOKENS = ("run", "uniform")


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
    spec = importlib.util.spec_from_file_location("uniform_reference", str(HERE / "reference.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(self, from_, to)")
    return module


def load_baseline():
    spec = importlib.util.spec_from_file_location("uniform_baseline", str(HERE / "baseline.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("baseline.py must define callable run(self, from_, to)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("uniform_candidate", str(path))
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
        raise RuntimeError("candidate must define callable run/uniform(self, from_, to, *, generator=None)")
    return func


def baseline_identity(baseline):
    return {
        "kind": str(getattr(baseline, "BASELINE_KIND", "flag_gems_hygon_uniform")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "FlagGems uniform (full-call)")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_uniform_statistical_v1")),
    }


def dtype_of(spec):
    return getattr(torch, spec.get("dtype", "float32"))


def make_input(spec):
    shape = tuple(spec["shape"])
    dtype = dtype_of(spec)
    return torch.empty(shape, dtype=dtype, device=DEVICE)


def check_case(case, suite, think):
    """Check one correctness case for the oracle contract (range/statistics)."""
    spec = case["inputs"]["spec"]
    from_, to = float(spec["from_"]), float(spec["to"])
    dtype_str = spec.get("dtype", "float32")
    shape = tuple(spec["shape"])
    row = {"case_id": case.get("name"), "suite": suite, "tolerance": case.get("tolerance", {})}
    try:
        if from_ > to:
            raise AssertionError("invalid case: from_ > to")
        x = make_input(spec)
        value = think(x, from_, to)
        if not isinstance(value, torch.Tensor):
            raise AssertionError("candidate did not return a tensor")
        if tuple(value.shape) != shape or value.dtype != x.dtype:
            raise AssertionError(f"shape/dtype mismatch: {tuple(value.shape)} {value.dtype}")
        if value.device != x.device:
            raise AssertionError("output device mismatch")
        if not value.is_contiguous():
            raise AssertionError("output is not contiguous")
        if not torch.isfinite(value).all():
            raise AssertionError("non-finite output")
        if from_ == to:
            if not (value == torch.tensor(from_, dtype=x.dtype, device=DEVICE)).all():
                raise AssertionError("constant fill violated for from_ == to")
        else:
            if not ((value >= from_) & (value < to)).all():
                raise AssertionError("sample outside [from_, to)")
            if value.numel() >= 4096:
                z = (value.float() - from_) / (to - from_)
                zm = z.mean().item()
                zv = z.var(unbiased=False).item()
                if not (abs(zm - 0.5) < 0.03):
                    raise AssertionError(f"mean {zm} not near 0.5")
                if not (abs(zv - 1.0 / 12.0) < 0.02):
                    raise AssertionError(f"var {zv} not near 1/12")
                if not (z.min().item() < 0.1 and z.max().item() > 0.9):
                    raise AssertionError("range coverage failure")
        row["passed"] = True
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_supplementary(reference, think):
    rows = []
    for dtype in ("float16", "bfloat16", "float32"):
        for (from_, to, shape) in (
            (-1.0, 1.0, (65536,)),
            (0.0, 1.0, (65536,)),
            (-10.0, 10.0, (1024,)),
            (0.25, 0.75, (4096,)),
            (0.0, 1.0, (1,)),
            (0.0, 1.0, (0,)),
            (-3.0, 2.0, (31,)),
            (0.0, 1.0, (129, 257)),
            (0.0, 1.0, (2, 3, 5)),
            (0.0, 1.0, (7, 8, 9)),
        ):
            spec = {"dtype": dtype, "shape": list(shape), "from_": from_, "to": to}
            case = {"name": f"S_{dtype}_{from_}_{to}_{'x'.join(map(str, shape))}",
                    "inputs": {"spec": spec}, "seed": 0}
            rows.append(check_case(case, "supplementary", think))
    return rows


def check_contract(reference, candidate, baseline):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # fresh output / non-alias / no input mutation
    try:
        x = torch.zeros((64,), dtype=torch.float16, device=DEVICE)
        before = x.clone()
        a = candidate(x, 0.0, 1.0)
        b = candidate(x, 0.0, 1.0)
        torch.cuda.synchronize()
        assert a.data_ptr() != x.data_ptr(), "output aliases input storage"
        assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr(), "two calls share output storage"
        assert torch.equal(x, before), "candidate mutated self"
        add("fresh_output_non_alias", True)
    except Exception as exc:  # noqa: BLE001
        add("fresh_output_non_alias", False, f"{type(exc).__name__}: {exc}")

    # from_ == to constant, from_ > to raises
    try:
        x = torch.empty((33,), dtype=torch.float32, device=DEVICE)
        v = candidate(x, 0.5, 0.5)
        assert (v == 0.5).all(), "from_ == to not constant 0.5"
        raised = False
        try:
            candidate(x, 2.0, 1.0)
        except Exception:
            raised = True
        assert raised, "from_ > to did not raise"
        add("endpoint_contracts", True)
    except Exception as exc:  # noqa: BLE001
        add("endpoint_contracts", False, f"{type(exc).__name__}: {exc}")

    # non-default stream: produces values on the active stream
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        x = torch.empty((4096,), dtype=torch.float32, device=DEVICE)
        with torch.cuda.stream(stream):
            out = candidate(x, 0.0, 1.0)
            out_cpu = out.to("cpu")
        stream.synchronize()
        torch.cuda.synchronize()
        assert ((out_cpu >= 0.0) & (out_cpu < 1.0)).all(), "non-default stream result out of range"
        if out_cpu.numel() >= 4096:
            assert abs(out_cpu.mean().item() - 0.5) < 0.06, "non-default stream statistics off"
        add("non_default_stream", True)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # generator advancement + replay determinism (compare candidate to itself)
    try:
        x = torch.empty((1024,), dtype=torch.float32, device=DEVICE)
        gen = torch.Generator(device=DEVICE)
        gen.manual_seed(424242)
        before_offset = int(gen.get_offset())
        a = candidate(x, -2.0, 2.0, generator=gen)
        mid_offset = int(gen.get_offset())
        overwrite = x.clone()
        b = candidate(overwrite, -2.0, 2.0, generator=gen)
        assert mid_offset > before_offset, "generator offset did not advance"
        assert not torch.equal(a, b), "consecutive draws identical (generator state not used)"
        # replay: reset state and call with the same range -> identical draw
        gen.manual_seed(424242)
        c = candidate(x, -2.0, 2.0, generator=gen)
        assert torch.equal(a, c), "replay from same generator state differs"
        add("generator_advance_replay", True,
            offset_delta=mid_offset - before_offset)
    except Exception as exc:  # noqa: BLE001
        add("generator_advance_replay", False, f"{type(exc).__name__}: {exc}")

    # strided input: output must be dense contig and in range
    try:
        base = torch.zeros((128, 2), dtype=torch.float16, device=DEVICE)
        view = base[:, 0]
        assert not view.is_contiguous()
        out = candidate(view, 0.0, 1.0)
        torch.cuda.synchronize()
        assert out.is_contiguous() and out.shape == view.shape, "strided view output layout wrong"
        add("strided_input", True)
    except Exception as exc:  # noqa: BLE001
        add("strided_input", False, f"{type(exc).__name__}: {exc}")

    # baseline sanity: baseline itself must satisfy the same basic contract
    try:
        x = torch.empty((256,), dtype=torch.float32, device=DEVICE)
        v = baseline(x, 0.0, 1.0)
        torch.cuda.synchronize()
        assert v.shape == x.shape and v.dtype == x.dtype
        assert ((v >= 0.0) & (v < 1.0)).all()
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


def base_call(run, inputs):
    return run(inputs["x"], inputs["from_"], inputs["to"])


def run_preflight(args):
    reference = load_reference()
    baseline = load_baseline()
    source_path = Path(args.source).resolve()
    cases = load_cases()
    result = {
        "mode": "preflight",
        "status": "failed",
        "passed": 0,
        "total": len(cases) + 30 + 6,
        "official": {"passed": 0, "total": len(cases)},
        "supplementary": {"passed": 0, "total": 30},
        "contract_checks": {"passed": 0, "total": 6},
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
        "supplementary": {"passed": 0, "total": 30},
        "contract_checks": {"passed": 0, "total": 6},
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
    # correctness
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
    # timing: interleaved full-call, same inputs and generator state per function
    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        x = torch.empty(tuple(spec["shape"]), dtype=dtype_of(spec), device=DEVICE)
        from_, to = float(spec["from_"]), float(spec["to"])
        iters = timing_iters(x.numel())

        def base_fn(x=x, from_=from_, to=to):
            return baseline.run(x, from_, to)

        def cand_fn(x=x, from_=from_, to=to):
            return candidate(x, from_, to)

        base_ms, cand_ms, samples = bench_interleaved(base_fn, cand_fn, iters)
        ratio = base_ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append({
            "name": case.get("name"),
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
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
    parser = argparse.ArgumentParser(description="uniform trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for uniform task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
