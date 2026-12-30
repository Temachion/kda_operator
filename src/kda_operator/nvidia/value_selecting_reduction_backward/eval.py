#!/usr/bin/env python3
"""Trusted task-mode evaluator for value_selecting_reduction_backward on RTX 5090 (CUDA).

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract
--------
``value_selecting_reduction_backward(grad, dim, indices, sizes, keepdim)`` is the
backward of ``max.dim`` / ``min.dim`` selection.  With the output viewed as
``(outer, red, inner)`` around ``dim``, each source element ``(o, i)`` scatters
its gradient to ``(o, idx[o, i], i)`` and every other output element is filled
with zero.  The ``(o, i) -> (o, idx[o, i], i)`` map is injective, so the whole
operation is a deterministic selection::

    out[o, r, i] = grad[o, i] if idx[o, i] == r else 0

Returns a **new** dense tensor of shape ``sizes``, dtype ``grad.dtype`` and the
same device; ``grad`` and ``indices`` are not mutated.

Correctness is the delivered ``operators/value_selecting_reduction_backward``
contract (``correctness.jsonl`` 78 cases + ``reference.py`` oracle, which is the
delivered ``references/pytorch/oracle.py`` and calls the CUDA
``torch.ops.aten.value_selecting_reduction_backward``):

  * output shape, dtype and device match; values match the aten oracle within
    each case's frozen ``atol``/``rtol`` tolerance;
  * the reference contract (``torch.ops.aten``) accepts the exact inputs built
    by ``reference.gen_inputs`` (list ``sizes``);
  * supplementary layout semantics: empty / scalar / offset / transposed /
    sliced / permuted / tail views, strided (2x span) inputs, value magnitude
    battery (subnormal .. 1e30), special values (nan, inf, -0.0) and a
    same-shape pointer-alignment sequence, with storage sentinels on the
    non-contiguous views;
  * fresh inputs on a non-default stream use the live stream (no stale replay
    or cached device data).

Performance baseline
--------------------
The pinned baseline is the FlagGems ``value_selecting_reduction_backward``
implementation (``baseline.py``, verbatim inline of
``flag_gems/ops/value_selecting_reduction_backward.py``: ``new_zeros(sizes)`` +
``unsqueeze`` + ``scatter_(dim, indices, grad)``), provenance in
``baseline-notes.md``.  Baseline and candidate are both timed as **full calls**
from the Python entry point, in the same process, stream and clock state,
back-to-back (C-B-C-B).  ``score`` = geometric mean of ``baseline_ms / cand_ms``
over the eighteen frozen ``timing.jsonl`` cases; ``min_speedup`` is the worst
case.  The ``aten`` oracle is also measured for reporting only (it is the
correctness oracle, not the speed denominator).  cuDNN has no API for this op
and is not a baseline candidate.

Only tensor metadata and host-side scheduling may appear outside the candidate;
all device work must be Triton (reviewed separately, gate is strict_triton).
"""

import argparse
import copy
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
DEVICE = "cuda:0"
DEVICE_INDEX = 0
OP_NAME = "value_selecting_reduction_backward"

WARMUP_MS = 1000
BENCHMARK_MS = 100
NUM_TRIALS = 3
TIMING_REPEATS_CAP = 20000


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    module = load_module("vsrb_candidate", path)
    if not hasattr(module, "run"):
        raise AttributeError(
            "candidate must define run(grad, dim, indices, sizes, keepdim)"
        )
    return module.run


def load_baseline():
    module = load_module("vsrb_baseline", HERE / "baseline.py")
    return module.run


def load_reference():
    return load_module("vsrb_reference", HERE / "reference.py")


# ------------------------------------------------------------------ semantics


def check_value(actual, expected, tolerance, label=""):
    import torch

    assert isinstance(actual, torch.Tensor), f"{label} output is not a tensor"
    assert actual.shape == expected.shape, f"{label} shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label} dtype {actual.dtype} != {expected.dtype}"
    assert actual.device == expected.device, f"{label} device {actual.device} != {expected.device}"
    # NaN positions must match exactly; finite positions use the frozen tolerance.
    nan_expected = torch.isnan(expected)
    nan_actual = torch.isnan(actual)
    assert torch.equal(nan_actual, nan_expected), f"{label} NaN mask differs"
    finite = ~nan_expected
    if finite.any():
        torch.testing.assert_close(
            actual[finite], expected[finite],
            atol=tolerance["atol"], rtol=tolerance["rtol"], equal_nan=True,
        )


def storage_guards(inputs):
    """Sentinel every element of a small non-contiguous view's storage that the
    view does not address, so an out-of-view write is detected."""
    import torch

    guards = []
    for name, tensor in inputs.items():
        if not isinstance(tensor, torch.Tensor) or tensor.is_contiguous() or tensor.numel() > 65536:
            continue
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        if size > 262144 or any(s < 0 for s in tensor.stride()):
            continue
        index = torch.full(tuple(tensor.shape), tensor.storage_offset(), dtype=torch.int64)
        for axis, (n, stride) in enumerate(zip(tensor.shape, tensor.stride())):
            shape = [1] * tensor.ndim
            shape[axis] = n
            index += torch.arange(n).reshape(shape) * stride
        occupied = torch.zeros(size, dtype=torch.bool)
        occupied[index.flatten()] = True
        gap = (~occupied).to(tensor.device)
        if not gap.any().item():
            continue
        storage = torch.as_strided(tensor, (size,), (1,), storage_offset=0)
        storage[gap] = 37
        guards.append((name, storage, gap, storage[gap].clone()))
    return guards


def run_contract_cases(candidate_run, reference_module, cases):
    """Frozen correctness.jsonl cases: build with the oracle, compare against the
    CUDA aten oracle, verify the output is a fresh tensor and inputs are intact."""
    import torch

    gen_inputs = reference_module.gen_inputs
    rows = []
    for case in cases:
        row = dict(case=case["name"], passed=False, check="frozen_correctness")
        try:
            ref_inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            inputs = gen_inputs(copy.deepcopy(case), DEVICE)
            guards = storage_guards(inputs)
            expected = reference_module.run(**ref_inputs)
            grad_before = inputs["grad"].clone()
            index_before = inputs["indices"].clone()
            actual = candidate_run(**inputs)
            torch.cuda.synchronize(DEVICE)
            for name, storage, gap, before in guards:
                assert torch.equal(storage[gap], before), f"wrote adjacent storage: {name}"
            assert torch.equal(inputs["grad"], grad_before), "candidate mutated grad"
            assert torch.equal(inputs["indices"], index_before), "candidate mutated indices"
            assert not torch._C._is_alias_of(actual, inputs["grad"]), "output aliases grad"
            check_value(actual, expected, case["tolerance"], case["name"])
            rows.append(row)
            rows[-1]["passed"] = True
        except Exception as error:
            row["error"] = type(error).__name__ + ": " + str(error)[:2000]
            rows.append(row)
    return rows


def run_supplementary(candidate_run, reference_module):
    """Layout, value magnitude, special value and stream semantics."""
    import torch

    rows = []

    def record(name, check, fn):
        row = dict(case=name, passed=False, check=check)
        try:
            fn()
            row["passed"] = True
        except Exception as error:
            import traceback
            row["error"] = type(error).__name__ + ": " + str(error)[:2000] + " || " + traceback.format_exc()[-800:]
        rows.append(row)

    def run_pair(grad, indices, dim, sizes, keepdim, tol, label):
        inputs = dict(grad=grad.clone(), dim=dim, indices=indices.clone(), sizes=sizes, keepdim=keepdim)
        guards = storage_guards(dict(grad=inputs["grad"], indices=inputs["indices"]))
        expected = reference_module.run(**{k: (v.clone() if torch.is_tensor(v) else v)
                                           for k, v in inputs.items()})
        actual = candidate_run(**inputs)
        torch.cuda.synchronize(DEVICE)
        for name, storage, gap, before in guards:
            assert torch.equal(storage[gap], before), f"{label} wrote adjacent storage: {name}"
        check_value(actual, expected, tol, label)
        return actual

    # 1) exact frozen correctness cases with independent seeds
    def frozen_contract():
        cases = read_jsonl(HERE / "correctness.jsonl")
        gen_inputs = reference_module.gen_inputs
        for case in cases:
            fresh = copy.deepcopy(case)
            fresh["seed"] = 90000 + int(case["seed"])
            inputs = gen_inputs(fresh, DEVICE)
            expected = reference_module.run(**{k: (v.clone() if torch.is_tensor(v) else v)
                                               for k, v in inputs.items()})
            actual = candidate_run(**inputs)
            torch.cuda.synchronize(DEVICE)
            check_value(actual, expected, case["tolerance"], case["name"])

    record("supp-frozen-cases-fresh-seeds", "independent_seed_correctness", frozen_contract)

    # 2) supplementary layout semantics: views, strided (2x span) inputs
    def layout():
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = next(c["tolerance"] for c in read_jsonl(HERE / "correctness.jsonl")
                       if c["inputs"]["spec"]["dtype"] == str(dtype).split(".")[-1])
            base = torch.randn((9, 13), generator=torch.Generator().manual_seed(91731)).to(
                dtype=dtype, device=DEVICE)
            makers = {
                "empty": lambda: torch.empty(0, dtype=dtype, device=DEVICE),
                "scalar": lambda: base[0, 0].clone(),
                "offset": lambda: base.flatten()[1:67],
                "transpose": lambda: base.t(),
                "slice2d": lambda: base[1:8:2, 2:12:3],
                "permuted3d": lambda: base.flatten()[:72].reshape(3, 4, 6).permute(2, 0, 1),
                "tail": lambda: base.flatten()[:113],
            }
            for kind, maker in makers.items():
                g = maker()
                if kind == "empty":
                    # Empty output: the input has the same zero-sized shape.
                    out = candidate_run(g, 0, g, list(g.shape), True)
                    assert out.shape == g.shape, f"layout-empty-{dtype}: {out.shape}"
                    assert out.dtype == dtype
                    continue
                if kind == "scalar":
                    # Scalar value as the reduced element of a 1-element reduction.
                    s_grad = g.reshape(1, 1)
                    s_idx = torch.zeros((1, 1), dtype=torch.int64, device=DEVICE)
                    run_pair(s_grad, s_idx, 1, [1, 1], True, tol, f"layout-scalar-{dtype}")
                    continue
                if g.ndim == 0:
                    g2 = g.reshape(1)
                else:
                    g2 = g
                sizes = list(g2.shape)
                dim = 0
                shape = list(sizes)
                shape[dim] = 1
                idx = torch.zeros(shape, dtype=torch.int64, device=DEVICE)
                run_pair(g2, idx, dim, sizes, True, tol, f"layout-{dtype}-{kind}")
            # keepdim=False path on the transposed/sliced views: take the first
            # slice along `dim` so grad/indices have shape sizes-without-dim.
            for kind in ("transpose", "slice2d", "permuted3d", "tail"):
                g = makers[kind]()
                for dim in range(g.ndim):
                    sizes = list(g.shape)
                    shape = list(sizes)
                    shape.pop(dim)
                    g_sel = g.select(dim, 0)
                    idx = torch.randint(0, sizes[dim], shape, device=DEVICE)
                    run_pair(g_sel, idx, dim, sizes, False, tol, f"layout-nokd-{dtype}-{kind}-{dim}")

            # strided (2x physical span) grad and indices
            for sizes, dim, keep in (((1024, 1024), 1, False),
                                     ((1024, 1024), 1, True),
                                     ((32, 64, 128), 2, False),
                                     ((4, 8), 0, False),
                                     ((4, 8), 1, True)):
                shape = list(sizes)
                if keep:
                    shape[dim] = 1
                else:
                    shape.pop(dim)
                grad = torch.randn(shape, generator=torch.Generator().manual_seed(7)).to(
                    dtype=dtype, device=DEVICE)
                index = torch.randint(0, sizes[dim], shape, device=DEVICE)
                gb = torch.empty((*shape, 2), dtype=dtype, device=DEVICE)
                ib = torch.empty((*shape, 2), dtype=torch.int64, device=DEVICE)
                gb[..., 0] = grad
                ib[..., 0] = index
                run_pair(gb[..., 0], ib[..., 0], dim, list(sizes), keep, tol,
                         f"strided-{dtype}-{sizes}-{dim}-{keep}")

    record("supp-layout-and-strides", "layout_and_strides", layout)

    # 3) value magnitude battery with strided inputs and storage sentinels
    def magnitude_battery():
        scales = [1e-1, 1.0, 1e1, 1e2, 1e3, 1e8, 1e20, 1e30]
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = next(c["tolerance"] for c in read_jsonl(HERE / "correctness.jsonl")
                       if c["inputs"]["spec"]["dtype"] == str(dtype).split(".")[-1])
            generator = torch.Generator().manual_seed(4242)
            values = torch.rand((8 * len(scales) * 2,), generator=generator, dtype=torch.float32)
            values = values[values > 0].repeat(4)[:8 * len(scales) * 2]
            values = torch.cat([values * s for s in scales])[:8 * len(scales) * 2].to(dtype)
            n = values.numel()
            for strided in (False, True):
                if strided:
                    backing = torch.full((2 * n + 3,), 37.0, dtype=dtype, device=DEVICE)
                    tensor = backing[1:1 + 2 * n:2]
                    tensor.copy_(values.to(DEVICE))
                    untouched = torch.ones_like(backing, dtype=torch.bool)
                    untouched[1:1 + 2 * n:2] = False
                    before = backing[untouched].clone()
                else:
                    tensor = values.clone().to(DEVICE)
                sizes = [n]
                idx = torch.full((1,), 0, dtype=torch.int64, device=DEVICE)
                expected = reference_module.run(tensor.clone(), 0, idx, sizes, True)
                actual = candidate_run(tensor, 0, idx, sizes, True)
                torch.cuda.synchronize(DEVICE)
                check_value(actual, expected, tol, f"battery-{dtype}-{strided}")
                if strided:
                    assert torch.equal(backing[untouched], before), "battery wrote outside view"

    record("supp-value-battery", "magnitude_battery", magnitude_battery)

    # 4) special values and math boundaries
    def edge_values():
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            info = torch.finfo(dtype)
            tol = next(c["tolerance"] for c in read_jsonl(HERE / "correctness.jsonl")
                       if c["inputs"]["spec"]["dtype"] == str(dtype).split(".")[-1])
            values = torch.tensor(
                [0.0, -0.0, float("nan"), float("inf"), -float("inf"), -1.0, 1.0,
                 info.tiny, info.tiny * info.eps, info.max, info.eps, 1 - info.eps,
                 1 + info.eps, -info.tiny], dtype=dtype, device=DEVICE)
            boundaries = torch.tensor([2 / 3, 4 / 3, 1.0, 2.0, info.tiny], dtype=dtype, device=DEVICE)
            values = torch.cat([
                values, boundaries,
                torch.nextafter(boundaries, torch.full_like(boundaries, float("inf"))),
                torch.nextafter(boundaries, torch.full_like(boundaries, -float("inf"))),
            ])
            n = values.numel()
            # red=1, inner=n: every special value is selected into row 0.
            g1 = values.reshape(1, n)
            idx = torch.zeros((1, n), dtype=torch.int64, device=DEVICE)
            run_pair(g1, idx, 0, [1, n], True, tol, f"edges-{dtype}")
            # outer=2, red=2, inner=n: selection mixes copies and zeros.
            sizes = [2, 2, n]
            grad = torch.cat([values, values]).reshape(2, 1, n)
            idx3 = torch.randint(0, 2, (2, 1, n), device=DEVICE)
            run_pair(grad, idx3, 1, sizes, True, tol, f"edges3-{dtype}")

    record("supp-special-values", "special_values_and_math_boundaries", edge_values)

    # 5) same-shape pointer alignment sequence (offsets 0,1,3,0)
    def alignment_sequence():
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            tol = next(c["tolerance"] for c in read_jsonl(HERE / "correctness.jsonl")
                       if c["inputs"]["spec"]["dtype"] == str(dtype).split(".")[-1])
            cpu = torch.randn((1024,), generator=torch.Generator().manual_seed(110730)).to(dtype)
            base = torch.full((1032,), 37.0, dtype=dtype, device=DEVICE)
            for offset in (0, 1, 3, 0):
                base.fill_(37.0)
                tensor = base[offset:offset + 1024]
                tensor.copy_(cpu)
                idx = torch.randint(0, 1024, (1,), device=DEVICE)
                expected = reference_module.run(tensor.clone(), 0, idx, [1024], True)
                actual = candidate_run(tensor, 0, idx, [1024], True)
                torch.cuda.synchronize(DEVICE)
                check_value(actual, expected, tol, f"align-{dtype}-{offset}")
                assert torch.all(base[:offset] == 37).item(), "offset view wrote prefix"
                assert torch.all(base[offset + 1024:] == 37).item(), "offset view wrote suffix"

    record("supp-alignment-sequence", "same_shape_pointer_alignment", alignment_sequence)

    # 6) fresh inputs and a new stream: live stream must be used
    def fresh_streams():
        cases = read_jsonl(HERE / "timing.jsonl")
        stream = torch.cuda.Stream(device=DEVICE)
        for index, case in enumerate([cases[0], cases[2], cases[4], cases[15]]):
            fresh = copy.deepcopy(case)
            fresh["seed"] = fresh.get("seed", 0) + 100003 + index
            with torch.cuda.stream(stream):
                ref_inputs = reference_module.gen_inputs(fresh, DEVICE)
                inputs = reference_module.gen_inputs(fresh, DEVICE)
                expected = reference_module.run(**ref_inputs)
                actual = candidate_run(**inputs)
                snap = actual.clone()
                expected_snap = expected.clone()
            stream.synchronize()
            check_value(snap, expected_snap, fresh["tolerance"], case["name"] + "-stream")

    record("supp-fresh-stream", "fresh_input_and_stream", fresh_streams)

    return rows


# ------------------------------------------------------------------------ timing


def time_call(function, argument, device):
    """Median CUDA-event span of the complete call (mirrors the pinned harness)."""
    import torch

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


def interleaved_timing(candidate_run, baseline_run, aten_run, inputs, case):
    """Back-to-back A/B timing in one process, stream and clock state.

    The candidate and baseline each get their own copy of the case inputs and
    the same full-call timing scope; blocks are C-B-C-B so both see identical
    drift.  The timed outputs must satisfy the contract; aten is recorded for
    reporting only.
    """
    import torch

    spec = case["inputs"]["spec"]
    tol = case["tolerance"]
    expected = aten_run(**{k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()})
    cand_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    base_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}

    def call_cand(_args):
        return candidate_run(**cand_inputs)

    def call_base(_args):
        return baseline_run(**base_inputs)

    check_value(call_cand(None), expected, tol, case["name"] + "-timed-candidate")
    check_value(call_base(None), expected, tol, case["name"] + "-timed-baseline")
    torch.cuda.synchronize(DEVICE)

    blocks = []
    for _ in range(2):
        blocks.append(time_call(call_cand, None, DEVICE))
        blocks.append(time_call(call_base, None, DEVICE))
    # aten reporting: time the complete call against a fresh input copy
    aten_inputs = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inputs.items()}
    aten_ms, _ = time_call(lambda _a: aten_run(**aten_inputs), None, DEVICE)
    cand_ms = min(b[0] for b in blocks[0::2])
    base_ms = min(b[0] for b in blocks[1::2])
    cand_trials = sorted(v for b in blocks[0::2] for v in b[1])
    base_trials = sorted(v for b in blocks[1::2] for v in b[1])
    return cand_ms, base_ms, aten_ms, cand_trials, base_trials


def evaluate(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    candidate_run = load_candidate(source_path)
    baseline_run = load_baseline()
    reference_module = load_reference()
    cases = read_jsonl(HERE / "correctness.jsonl")
    timing_cases = read_jsonl(HERE / "timing.jsonl")

    rows = run_contract_cases(candidate_run, reference_module, cases)
    rows.extend(run_supplementary(candidate_run, reference_module))

    timing_rows = []
    speedups = []
    for case in timing_cases:
        row = dict(uuid=case["name"], phase="timing", case=case["name"], status="FAILED",
                   speedup=None, latency_ms=None, baseline_latency_ms=None,
                   aten_latency_ms=None, log="")
        try:
            torch.cuda.empty_cache()
            inputs = reference_module.gen_inputs(copy.deepcopy(case), DEVICE)
            cand_ms, base_ms, aten_ms, cand_trials, base_trials = interleaved_timing(
                candidate_run, baseline_run, reference_module.run, inputs, case)
            row.update(status="PASSED", speedup=base_ms / cand_ms,
                       latency_ms=cand_ms, baseline_latency_ms=base_ms,
                       aten_latency_ms=aten_ms,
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
        schema="vsrb.eval/v1",
        operator=OP_NAME,
        gpu=torch.cuda.get_device_name(DEVICE_INDEX),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        reference=("CUDA/PyTorch aten::value_selecting_reduction_backward "
                   "(reference.py == delivered references/pytorch/oracle.py)"),
        baseline="FlagGems value_selecting_reduction_backward (pinned full-call adapter, see baseline-notes.md)",
        baseline_reference_kind="flag_gems_value_selecting_reduction_backward_rtx5090",
        source_sha256=sha256_file(source_path),
        contract_identity={name: sha256_file(HERE / name)
                           for name in ("definition.json", "reference.py",
                                        "correctness.jsonl", "timing.jsonl")},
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
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return result


def preflight(source_path, output_dir):
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(DEVICE_INDEX)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_run = load_candidate(source_path)
    reference_module = load_reference()
    cases = read_jsonl(HERE / "correctness.jsonl")

    rows = run_contract_cases(candidate_run, reference_module, cases)
    rows.extend(run_supplementary(candidate_run, reference_module))
    passed = sum(1 for r in rows if r["passed"])
    result = dict(
        schema="vsrb.eval.preflight/v1",
        status="PASSED" if passed == len(rows) else "FAILED",
        passed=passed,
        total=len(rows),
        source_sha256=sha256_file(source_path),
        cases=rows,
    )
    (output_dir / "preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "evaluate"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "preflight":
        result = preflight(args.source, args.output)
        print(json.dumps(dict(status=result["status"], passed=result["passed"],
                              total=result["total"])))
    else:
        result = evaluate(args.source, args.output)
        print(json.dumps(dict(status=result["status"], score=result["score"],
                              geo_mean=result["geo_mean"], min_speedup=result["min_speedup"],
                              correctness=f'{result["correctness_passed"]}/{result["correctness_total"]}',
                              timing=f'{result["timing_passed"]}/{result["timing_total"]}')))


if __name__ == "__main__":
    main()
