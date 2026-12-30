#!/usr/bin/env python3
"""Trusted task-mode evaluator for the uniform operator on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract
--------
This is a random operator: ``aten::uniform(self, from_, to, generator=None)``
returns a **new** tensor of ``self``'s shape/dtype/device filled with
independent uniform samples in the half-open ``[from_, to)`` interval; it does
not alias or mutate ``self``.  Two draws from the same generator state are
independent, so element-wise equality with a reference draw is not the
contract.  Correctness is the delivered ``operators/uniform`` contract:

  * output is a new tensor (never aliases ``self``), same shape/dtype/device;
  * finite values inside ``[from_, to)`` after the output-dtype rounding
    (compared in CPU float64, so a float16 value near the upper bound is not
    falsely rejected by a low-precision comparison);
  * ``from_ == to`` produces the constant; ``from_ > to`` raises;
  * large samples meet the statistical band (mean ~ 1/2, variance ~ 1/12,
    coverage over both tails);
  * the generator's ``(seed, offset)`` state advances, replaying a saved state
    reproduces the draw, and both 32-bit words of seed and offset affect it;
  * strided / empty / transposed / offset / permuted views work and adjacent
    storage is untouched (storage sentinels);
  * fresh inputs on a non-default stream use the live stream (no stale replay).

The frozen ``correctness.jsonl`` cases and the ``reference.py`` oracle
(== delivered ``operators/uniform/references/pytorch/oracle.py``) supply the
case specs and input builder; the oracle's ``run`` is the CUDA ``aten::uniform``
draw and is used as a same-contract cross-check of the range/statistics
properties (not element-wise equality).

Performance baseline
--------------------
The pinned community-SOTA implementation is FlagGems ``uniform``
(``flag_gems/ops/uniform.py`` plus its ``random_utils`` helpers and NVIDIA
heuristics), inlined verbatim in ``baseline.py``; provenance is recorded in
``baseline-notes.md``.  Baseline and candidate are both timed as **full calls**
from the python entry point, in the same process, stream and clock state,
back-to-back.  ``score`` = geometric mean of ``baseline_ms / cand_ms`` over the
nine frozen ``timing.jsonl`` cases; ``min_speedup`` is the worst case.

Only tensor metadata and host-side scheduling may appear outside the
candidate; all device work must be Triton (reviewed separately, gate ``none``).
"""

import sys

sys.dont_write_bytecode = True  # keep the task directory free of __pycache__

import argparse
import copy
import importlib.util
import json
import math
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
OP_NAME = "uniform"

WARMUP_MS = 1000
BENCHMARK_MS = 100
NUM_TRIALS = 3
TIMING_REPEATS_CAP = 20000


def sha256_file(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding="utf8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_candidate(path):
    module = load_module("uniform_candidate", path)
    if not hasattr(module, "run"):
        raise AttributeError("candidate must define run(self, from_=..., to=..., *, generator=None)")
    return module.run


def load_baseline():
    module = load_module("uniform_baseline", HERE / "baseline.py")
    return module.run


def load_reference():
    return load_module("uniform_reference", HERE / "reference.py")


# ------------------------------------------------------------------ semantics


def dtype_name(dtype):
    return str(dtype).split(".")[-1]


def check_semantics(actual, source, low, high, label=""):
    """Delivered random-operator contract in CPU float64."""
    assert actual.shape == source.shape, f"{label} output shape differs"
    assert actual.dtype == source.dtype, f"{label} output dtype differs"
    assert actual.device == source.device, f"{label} output device differs"
    assert not torch._C._is_alias_of(actual, source), (
        f"{label} candidate aliased the input; uniform returns a new tensor"
    )
    values = actual.detach().to("cpu", torch.float64)
    assert torch.isfinite(values).all(), f"{label} output contains non-finite values"
    if low == high:
        assert (actual == low).all(), f"{label} degenerate range must produce the constant"
        return
    assert ((values >= low) & (values < high)).all(), (
        f"{label} output [{values.min().item():.17g}, {values.max().item():.17g}] "
        f"outside [{low!r}, {high!r})"
    )
    if actual.numel() >= 4096 and (high - low) > 0:
        # Quantized low-precision dtypes (float16 near 1000) cannot represent
        # the mean/variance exactly; the statistical band is meaningful only
        # when the stored grid resolves it, checked on the z-scores.
        z = (values - low) / (high - low)
        mean = z.mean().item()
        var = z.var(unbiased=False).item()
        # Grid resolution relative to the interval: when a single dtype ulp
        # spans a large fraction of the interval (e.g. float16 in [1000,1001])
        # the mean/variance cannot be resolved, so only range/coverage apply.
        ulp = torch.nextafter(
            torch.tensor([1.0], dtype=actual.dtype), torch.tensor([2.0], dtype=actual.dtype)
        ).item() - 1.0
        resolved = (ulp * max(abs(low), abs(high))) < 1e-2 * (high - low)
        if resolved:
            assert abs(mean - 0.5) < 0.03, f"{label} mean {mean} outside statistical band"
            assert abs(var - 1.0 / 12.0) < 0.02, f"{label} variance {var} outside statistical band"
            assert z.min().item() < 0.1 and z.max().item() > 0.9, f"{label} coverage too narrow"


def run_contract_cases(candidate_run, reference_module, cases):
    """Frozen correctness.jsonl cases: build inputs with the oracle, then check
    the delivered random-operator contract; the oracle's own draw is checked
    with the same contract as a control."""
    gen_inputs = reference_module.gen_inputs
    rows = []
    for case in cases:
        row = dict(case=case["name"], passed=False, check="frozen_contract")
        try:
            spec = case["inputs"]["spec"]
            low, high = spec["from_"], spec["to"]
            ref_inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            source = inputs["self"]
            before = source.clone()
            oracle = reference_module.run(**ref_inputs)
            actual = candidate_run(**inputs)
            torch.cuda.synchronize(DEVICE)
            check_semantics(oracle, ref_inputs["self"], low, high, "oracle-control")
            check_semantics(actual, source, low, high, "candidate")
            assert torch.equal(source, before), "candidate mutated its input"
            row["passed"] = True
        except Exception as error:
            row["error"] = type(error).__name__ + ": " + str(error)[:2000]
        rows.append(row)
    return rows


def run_supplementary(candidate_run, reference_module, gen_inputs):
    """Layout, alias, generator-state and argument semantics."""
    rows = []

    def record(name, check, fn):
        row = dict(case=name, passed=False, check=check)
        try:
            fn()
            row["passed"] = True
        except Exception as error:
            row["error"] = type(error).__name__ + ": " + str(error)[:2000]
        rows.append(row)

    # Layout semantics: new dense output; the input view is untouched and
    # adjacent storage sentinels stay intact for strided views.
    def layout_case(dtype, kind, low=0.0, high=1.0, strided=False):
        def fn():
            original = torch.randn((9, 13), generator=torch.Generator().manual_seed(91731)).to(
                dtype=dtype, device=DEVICE
            )
            makers = {
                "empty": lambda: torch.empty(0, dtype=dtype, device=DEVICE),
                "scalar": lambda: original[0, 0].clone(),
                "offset": lambda: original.flatten()[1:67].clone(),
                "transpose": lambda: original.t(),
                "slice2d": lambda: original[1:8:2, 2:12:3],
                "permuted3d": lambda: original.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
                "tail": lambda: original.flatten()[:113],
            }
            if kind == "strided1d":
                base = torch.full((4096,), 37.0, dtype=dtype, device=DEVICE)
                tensor = base[::2]
                untouched = torch.ones_like(base, dtype=torch.bool)
                untouched[::2] = False
                before_gap = base[untouched].clone()
            else:
                tensor = makers[kind]()
            before = tensor.clone() if kind != "strided1d" else None
            actual = candidate_run(tensor, low, high)
            torch.cuda.synchronize(DEVICE)
            if kind == "strided1d":
                assert torch.equal(base[untouched], before_gap), "strided view wrote adjacent storage"
            else:
                assert torch.equal(tensor, before), "candidate mutated its input"
            check_semantics(actual, tensor, low, high, f"layout-{kind}")
            if tensor.numel() and tensor.is_contiguous():
                assert actual.is_contiguous(), f"{kind} input produced a non-contiguous output"
            else:
                assert actual.numel() == tensor.numel()
                assert actual.is_contiguous() or actual.stride() == tensor.stride()
        return fn

    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for kind in ("empty", "scalar", "offset", "transpose", "slice2d", "permuted3d", "tail"):
            record(f"supp-{dtype_name(dtype)}-{kind}", "layout",
                   layout_case(dtype, kind))
        record(f"supp-{dtype_name(dtype)}-range", "range",
               layout_case(dtype, "tail", -3.0, 2.0))
        record(f"supp-{dtype_name(dtype)}-degenerate", "degenerate",
               layout_case(dtype, "tail", 0.5, 0.5))
        record(f"supp-{dtype_name(dtype)}-strided1d", "strided_storage_guard",
               layout_case(dtype, "strided1d", 0.0, 1.0, strided=True))

    # Range battery across dtypes and magnitudes (bounds compared in float64).
    def value_battery():
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            info = torch.finfo(dtype)
            ranges = [(0.0, 1.0), (-3.0, 2.0), (info.tiny, 1.0), (-1.0, -info.tiny),
                      (1e3, 1e3 + 1.0), (info.max / 8.0, info.max / 4.0)]
            for low, high in ranges:
                x = torch.empty(4096, dtype=dtype, device=DEVICE)
                out = candidate_run(x, low, high)
                torch.cuda.synchronize(DEVICE)
                check_semantics(out, x, low, high, f"battery-{dtype_name(dtype)}-{low}-{high}")

    record("supp-value-battery", "magnitude_battery", value_battery)

    # Generator state: replay, offset advance, seed/offset high bits.
    def gen_case(seed_bits=False):
        def fn():
            gen = torch.cuda.default_generators[DEVICE_INDEX]
            saved = gen.get_state()
            probe = torch.empty(4096, dtype=torch.float32, device=DEVICE)

            def sample(seed, offset):
                gen.manual_seed(seed)
                gen.set_offset(offset)
                out = candidate_run(probe, 0.0, 1.0)
                torch.cuda.synchronize(DEVICE)
                return out.clone()

            try:
                if seed_bits:
                    first = sample(12345, 0)
                    assert torch.equal(first, sample(12345, 0)), "same seed/offset must replay"
                    for bit in (31, 32, 40):
                        assert not torch.equal(first, sample(12345 + (1 << bit), 0)), (
                            f"seed bit {bit} ignored"
                        )
                else:
                    first = sample(12345, 0)
                    assert torch.equal(first, sample(12345, 0)), "same seed/offset must replay"
                    assert not torch.equal(first, sample(12345, 1 << 32)), "offset high word ignored"
                    assert not torch.equal(first, sample(12345, 1 << 31)), "offset bit 31 ignored"
                # Advance and replay: two consecutive draws consume different
                # streams, and replaying from the saved offset reproduces the
                # second draw.
                gen.manual_seed(12345)
                gen.set_offset(0)
                a = candidate_run(probe, 0.0, 1.0).clone()
                mid = gen.get_offset()
                assert mid > 0, "call did not advance the generator offset"
                b = candidate_run(probe, 0.0, 1.0).clone()
                assert not torch.equal(a, b), "consecutive calls repeated the draw"
                gen.manual_seed(12345)
                gen.set_offset(mid)
                b2 = candidate_run(probe, 0.0, 1.0).clone()
                assert torch.equal(b, b2), "replaying from the saved offset differs"
            finally:
                gen.set_state(saved)
        return fn

    record("supp-generator-replay", "generator_state", gen_case(seed_bits=False))
    record("supp-generator-highbits", "generator_state", gen_case(seed_bits=True))

    # Explicit generator argument is honoured and advances that generator.
    def explicit_gen():
        g1 = torch.Generator(device=DEVICE)
        g1.manual_seed(777)
        g2 = torch.Generator(device=DEVICE)
        g2.manual_seed(777)
        x = torch.empty(4096, dtype=torch.float32, device=DEVICE)
        a = candidate_run(x, 0.0, 1.0, generator=g1).clone()
        assert g1.get_offset() > 0, "explicit generator offset was not advanced"
        assert g2.get_offset() == 0, "unused generator was advanced"
        b = candidate_run(x, 0.0, 1.0, generator=g1).clone()
        assert not torch.equal(a, b), "successive explicit-generator draws repeated"
        g3 = torch.Generator(device=DEVICE)
        g3.manual_seed(778)
        c = candidate_run(x, 0.0, 1.0, generator=g3).clone()
        assert not torch.equal(a, c), "explicit generator seed ignored"

    record("supp-explicit-generator", "generator_argument", explicit_gen)

    # from > to must raise before any launch.
    def inverted_range():
        x = torch.empty(16, dtype=torch.float32, device=DEVICE)
        raised = False
        try:
            candidate_run(x, 1.0, 0.0)
        except Exception:
            raised = True
        assert raised, "from > to must raise"

    record("supp-inverted-range", "argument_validation", inverted_range)

    # Empty tensor: new empty tensor, no crash, generator untouched.
    def empty_case():
        x = torch.empty(0, dtype=torch.float32, device=DEVICE)
        gen = torch.cuda.default_generators[DEVICE_INDEX]
        saved = gen.get_state()
        out = candidate_run(x, 0.0, 1.0)
        assert out.numel() == 0 and out.shape == x.shape and out.dtype == x.dtype
        assert out is not x
        assert torch.equal(gen.get_state(), saved), "empty call must not advance the generator"
        gen.set_state(saved)

    record("supp-empty", "empty_tensor", empty_case)

    # Non-default stream: the draw must run on the live stream and be visible
    # after that stream synchronizes.
    def fresh_streams():
        stream = torch.cuda.Stream(device=DEVICE)
        with torch.cuda.stream(stream):
            x = torch.empty(65536, dtype=torch.float32, device=DEVICE)
            out = candidate_run(x, 0.0, 1.0)
            snap = out.clone()
        stream.synchronize()
        check_semantics(snap, x, 0.0, 1.0, "fresh-stream")
        # A second draw on the default stream must differ.
        other = candidate_run(x, 0.0, 1.0).clone()
        torch.cuda.synchronize(DEVICE)
        assert not torch.equal(snap, other), "draw repeated across streams"

    record("supp-fresh-stream", "fresh_input_and_stream", fresh_streams)

    # Timing-input correctness: the exact frozen timing cases satisfy the
    # range/statistical contract (all dtypes/shapes).
    def timing_inputs_contract():
        for case in read_jsonl(HERE / "timing.jsonl"):
            spec = case["inputs"]["spec"]
            low, high = spec["from_"], spec["to"]
            inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            out = candidate_run(**inputs)
            torch.cuda.synchronize(DEVICE)
            check_semantics(out, inputs["self"], low, high, "timing-input")

    record("supp-timing-inputs", "timing_contract_correctness", timing_inputs_contract)
    return rows


# ------------------------------------------------------------------------ timing


def time_call(function, argument, device):
    """Median CUDA-event span of the complete call (mirrors the pinned harness)."""
    stream = torch.cuda.current_stream(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    warmup_s = WARMUP_MS / 1000.0
    stream.synchronize()
    window_s = BENCHMARK_MS / 1000.0
    trial_means = []
    for _ in range(NUM_TRIALS):
        stream.synchronize()
        deadline = time.perf_counter() + warmup_s
        while time.perf_counter() < deadline:
            function(argument)
        torch.cuda.synchronize(device)
        calls = 0
        wall = time.perf_counter()
        while time.perf_counter() - wall < 0.05:
            function(argument)
            calls += 1
        torch.cuda.synchronize(device)
        per_call = max((time.perf_counter() - wall) / max(calls, 1), 1e-9)
        repeats = max(1, min(int(window_s / per_call), TIMING_REPEATS_CAP))
        out = None
        start.record(stream)
        for _ in range(repeats):
            out = function(argument)
        end.record(stream)
        end.synchronize()
        trial_means.append(start.elapsed_time(end) / repeats)
        del out
    trial_means.sort()
    return trial_means[len(trial_means) // 2], trial_means


def interleaved_timing(candidate_run, baseline_run, case, gen_inputs):
    """Back-to-back A/B timing in one process, stream and clock state.

    The candidate and baseline each get their own copy of the case input and
    the same full-call timing scope; the caller runs C-B-C-B blocks so both
    see identical drift.  The timed outputs must satisfy the contract.
    """
    spec = case["inputs"]["spec"]
    low, high = spec["from_"], spec["to"]
    inputs = gen_inputs(copy.deepcopy(case), DEVICE)
    cand_input = inputs["self"].clone()
    base_input = inputs["self"].clone()

    def call_cand(tensor):
        return candidate_run(tensor, low, high)

    def call_base(tensor):
        return baseline_run(tensor, low, high)

    check_semantics(call_cand(cand_input), cand_input, low, high, "timed-candidate")
    check_semantics(call_base(base_input), base_input, low, high, "timed-baseline")
    torch.cuda.synchronize(DEVICE)

    blocks = []
    for _ in range(2):
        blocks.append(time_call(call_cand, cand_input, DEVICE))
        blocks.append(time_call(call_base, base_input, DEVICE))
    cand_ms = min(b[0] for b in blocks[0::2])
    base_ms = min(b[0] for b in blocks[1::2])
    cand_trials = sorted(v for b in blocks[0::2] for v in b[1])
    base_trials = sorted(v for b in blocks[1::2] for v in b[1])
    return cand_ms, base_ms, cand_trials, base_trials


def evaluate(source_path, output_dir):
    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_run = load_candidate(source_path)
    baseline_run = load_baseline()
    reference_module = load_reference()
    gen_inputs = reference_module.gen_inputs
    cases = read_jsonl(HERE / "correctness.jsonl")
    timing_cases = read_jsonl(HERE / "timing.jsonl")

    rows = run_contract_cases(candidate_run, reference_module, cases)
    rows.extend(run_supplementary(candidate_run, reference_module, gen_inputs))

    timing_rows = []
    speedups = []
    for case in timing_cases:
        row = dict(uuid=case["name"], phase="timing", case=case["name"], status="FAILED",
                   speedup=None, latency_ms=None, baseline_latency_ms=None, log="")
        try:
            torch.cuda.empty_cache()
            cand_ms, base_ms, cand_trials, base_trials = interleaved_timing(
                candidate_run, baseline_run, case, gen_inputs
            )
            row.update(status="PASSED", speedup=base_ms / cand_ms,
                       latency_ms=cand_ms, baseline_latency_ms=base_ms,
                       candidate_trials_ms=cand_trials, baseline_trials_ms=base_trials)
            speedups.append(row["speedup"])
        except Exception as error:
            row["log"] = type(error).__name__ + ": " + str(error)[:2000]
        timing_rows.append(row)

    correctness_passed = sum(1 for r in rows if r["passed"])
    correctness_ok = correctness_passed == len(rows)
    timing_ok = all(r["status"] == "PASSED" for r in timing_rows)
    geo = 0.0
    min_speedup = 0.0
    if speedups:
        geo = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
        min_speedup = min(speedups)
    score = geo if (correctness_ok and timing_ok and speedups) else 0.0
    worst = min(timing_rows, key=lambda r: r.get("speedup") or 0.0) if timing_rows else None
    result = dict(
        schema="uniform.eval/v1",
        operator=OP_NAME,
        gpu=torch.cuda.get_device_name(DEVICE_INDEX),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        reference="CUDA/PyTorch aten::uniform (reference.py == delivered operators/uniform/references/pytorch/oracle.py); random-operator contract: non-alias new tensor, [from_,to) range, statistics, generator state",
        baseline="FlagGems uniform (pinned full-call adapter, see baseline-notes.md)",
        baseline_reference_kind="flag_gems_uniform_rtx5090",
        source_sha256=sha256_file(source_path),
        contract_identity={
            name: sha256_file(HERE / name)
            for name in ("definition.json", "reference.py", "correctness.jsonl", "timing.jsonl")
        },
        status="PASSED" if (correctness_ok and timing_ok and speedups) else "FAILED",
        score=score,
        geo_mean=geo,
        min_speedup=min_speedup,
        worst_workload_uuid=worst["uuid"] if worst else None,
        correctness_passed=correctness_passed,
        correctness_total=len(rows),
        timing_passed=sum(1 for r in timing_rows if r["status"] == "PASSED"),
        timing_total=len(timing_rows),
        full_passed=bool(correctness_ok and timing_ok),
        cases=rows,
        per_workload=timing_rows,
        settings=dict(warmup_ms=WARMUP_MS, benchmark_ms=BENCHMARK_MS, num_trials=NUM_TRIALS),
        recorded_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    (output_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return result


def preflight(source_path, output_dir):
    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_run = load_candidate(source_path)
    reference_module = load_reference()
    gen_inputs = reference_module.gen_inputs
    cases = read_jsonl(HERE / "correctness.jsonl")
    rows = run_contract_cases(candidate_run, reference_module, cases)
    rows.extend(run_supplementary(candidate_run, reference_module, gen_inputs))
    passed = sum(1 for r in rows if r["passed"])
    result = dict(
        schema="uniform.eval.preflight/v1",
        status="PASSED" if passed == len(rows) else "FAILED",
        passed=passed,
        total=len(rows),
        source_sha256=sha256_file(source_path),
        cases=rows,
    )
    (output_dir / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "evaluate"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight(args.source, args.output)
        print(json.dumps(dict(status=result["status"], passed=result["passed"], total=result["total"])))
    else:
        result = evaluate(args.source, args.output)
        print(json.dumps(dict(status=result["status"], score=result["score"],
                              geo_mean=result["geo_mean"], min_speedup=result["min_speedup"],
                              correctness=f'{result["correctness_passed"]}/{result["correctness_total"]}',
                              timing=f'{result["timing_passed"]}/{result["timing_total"]}')))


if __name__ == "__main__":
    main()
