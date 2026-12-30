#!/usr/bin/env python3
"""Trusted task-mode evaluator for the ``_conj_physical`` optimization task.

Usage:
  python eval.py preflight --source <candidate.py> --output <dir>
  python eval.py evaluate  --source <candidate.py> --output <dir>

Contract (copied from the frozen delivered ``operators/_conj_physical``):
  * API: ``run(input) -> out``; a fresh tensor (never aliasing the input) whose
    layout matches ATen's ``_conj_physical`` (``torch.empty_like`` preserve_format:
    dense inputs keep their strides, non-dense views materialise contiguous).
  * Complex semantics: conjugate the *logical* value.  A clear conjugate bit
    negates the imaginary part; a set conjugate bit cancels the negation (the
    output is a physical copy of the storage).  The output conjugate bit is
    always clear.  Real dtypes are an identity value-wise but still a physical
    copy.  Empty tensors and 0-d scalars are supported; the kernel must run on
    the current stream and never mutate the input.
  * Correctness oracle: ``reference.py`` (``torch.ops.aten._conj_physical`` on
    the target), values are exact (copy / sign flip) and the output is compared
    bitwise for the special-value contract.
  * Performance baselines (speedup denominator pool): ``baseline.py`` provides
    two pinned full-call implementations:
      1. native torch ``aten._conj_physical`` (ATen CUDA/HIP kernel, the
         high-performance vendor counterpart on this backend; cuDNN has no such
         kernel), and
      2. the FlagGems implementation (FlagGems 5.4.0 copy_ + conj_physical
         kernel driven with FlagGems-main ``_conj_physical`` orchestration).
    The evaluator validates both baselines on every official correctness case,
    then for every timing case times candidate, native and FlagGems interleaved
    with the same event protocol and uses
    ``baseline_ms = min(native_ms, flag_gems_ms)``; the score is the geometric
    mean of ``baseline_ms / candidate_ms`` over the 6 official timing cases.

Scores are ``dcu_conj_physical_best_of_native_torch_flag_gems_5.4.0``-series
only (Hygon BW1000 DCU, torch 2.9.0); never compare with CANN/Ascend, NVIDIA,
or other reference_kind records.
"""

import sys

sys.dont_write_bytecode = True

import argparse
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
    (1 << 20, 60),
)
TOKENS = ("run", "_conj_physical", "conj_physical")

# Supplementary specs: (dtype, shape, layout, conjugate_bit, seed)
SUPPLEMENTARY_SPECS = [
    ("float16", [129], "contig", False, 5001),
    ("bfloat16", [129], "contig", False, 5002),
    ("float32", [257], "contig", False, 5003),
    ("float64", [257], "contig", False, 5004),
    ("complex64", [257], "contig", False, 5005),
    ("complex128", [129], "contig", False, 5006),
    ("int8", [130], "contig", False, 5007),
    ("int16", [131], "contig", False, 5008),
    ("int32", [132], "contig", False, 5009),
    ("int64", [133], "contig", False, 5010),
    ("uint8", [134], "contig", False, 5011),
    ("bool", [135], "contig", False, 5012),
    ("float32", [7, 9], "transpose", False, 5013),
    ("float32", [7, 9], "transpose", True, 5014),
    ("complex64", [7, 9], "transpose", False, 5015),
    ("complex64", [7, 9], "transpose", True, 5016),
    ("complex128", [7, 9], "transpose", False, 5017),
    ("complex128", [7, 9], "transpose", True, 5018),
    ("float32", [2, 3, 4], "permute", False, 5019),
    ("complex64", [2, 3, 4], "permute", False, 5020),
    ("complex64", [2, 3, 4], "permute", True, 5021),
    ("float32", [5, 7], "gap", False, 5022),
    ("complex64", [5, 7], "gap", False, 5023),
    ("complex64", [5, 7], "gap", True, 5024),
    ("complex128", [5, 7], "gap", False, 5025),
    ("float32", [1031], "offset", False, 5026),
    ("complex64", [1031], "offset", False, 5027),
    ("complex128", [1031], "offset", False, 5028),
    ("float16", [513], "offset", False, 5029),
    ("float32", [2, 3, 4, 4], "channels_last", False, 5030),
    ("float16", [2, 3, 4, 4], "channels_last", False, 5031),
    ("complex64", [2, 3, 4, 4], "channels_last", False, 5032),
    ("complex64", [2, 3, 4, 4], "channels_last", True, 5033),
    ("float32", [], "scalar", False, 5034),
    ("complex64", [], "scalar", False, 5035),
    ("complex64", [], "scalar", True, 5036),
    ("float32", [0], "empty", False, 5037),
    ("complex64", [0, 5], "empty", False, 5038),
    ("float32", [2, 0, 3], "empty", False, 5039),
    ("complex64", [7, 9], "contig", True, 5040),
    ("complex128", [7, 9], "contig", True, 5041),
    ("float32", [7, 9], "contig", True, 5042),
    ("complex64", [3, 5, 7, 11], "transpose", False, 5043),
    ("float16", [3, 5, 7, 11], "transpose", False, 5044),
    ("int32", [7, 9], "transpose", False, 5045),
    ("uint8", [5, 7], "gap", False, 5046),
    ("complex64", [129, 257], "transpose", False, 5047),
    ("bfloat16", [7, 9], "transpose", True, 5048),
]
SUPPLEMENTARY = len(SUPPLEMENTARY_SPECS)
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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_reference():
    module = load_module("conj_reference", HERE / "reference.py")
    if not callable(getattr(module, "run", None)):
        raise RuntimeError("reference.py must define callable run(input)")
    return module


def load_baseline():
    module = load_module("conj_baseline", HERE / "baseline.py")
    for name in ("run", "native_run", "flag_gems_run"):
        if not callable(getattr(module, name, None)):
            raise RuntimeError(f"baseline.py must define callable {name}(input)")
    return module


def load_candidate(path):
    path = Path(path).resolve()
    module = load_module("conj_candidate", path)
    func = None
    for name in TOKENS:
        if callable(getattr(module, name, None)):
            func = getattr(module, name)
            break
    if func is None:
        raise RuntimeError("candidate must define callable run(input)")
    return func


def baseline_identity(baseline):
    return {
        "kind": str(getattr(baseline, "BASELINE_KIND", "dcu_conj_physical_best_of_native_torch_flag_gems_5.4.0")),
        "label": str(getattr(baseline, "BASELINE_LABEL", "native torch + FlagGems _conj_physical full-call pool")),
        "oracle_kind": str(getattr(baseline, "ORACLE_KIND", "dcu_conj_physical_pytorch_v1")),
        "native_label": str(getattr(baseline, "NATIVE_LABEL", "native torch _conj_physical")),
        "flag_gems_label": str(getattr(baseline, "FLAG_GEMS_LABEL", "FlagGems _conj_physical")),
    }


def make_input(case):
    """Build the input for a frozen official case exactly like the oracle."""
    spec = case["inputs"]["spec"]
    dtype = getattr(torch, spec.get("dtype", "float32"))
    g = torch.Generator().manual_seed(case.get("seed", 0))
    shape = tuple(spec["shape"])
    x = torch.randn(shape, generator=g).to(dtype=dtype, device=DEVICE)
    if dtype.is_complex:
        x = torch.complex(
            torch.randn(shape, generator=g),
            torch.randn(shape, generator=g),
        ).to(dtype=dtype, device=DEVICE)
    if spec.get("transpose"):
        x = x.transpose(-1, -2)
    if spec.get("conj"):
        x = x.conj()
    return x


def _make_base(dtype, shape, seed, device):
    g = torch.Generator().manual_seed(seed)
    if dtype.is_complex:
        re = torch.randn(shape, generator=g)
        im = torch.randn(shape, generator=g)
        return torch.complex(re, im).to(dtype=dtype, device=device)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, generator=g, dtype=torch.int8).to(device).to(torch.bool)
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8).to(device)
    if not dtype.is_floating_point:
        return torch.randint(-1000, 1000, shape, generator=g).to(dtype=dtype).to(device)
    return torch.randn(shape, generator=g).to(dtype=dtype, device=device)


def build_spec_input(spec, device=DEVICE):
    dtype = getattr(torch, spec["dtype"])
    shape = list(spec["shape"])
    layout = spec.get("layout", "contig")
    seed = spec.get("seed", 0)
    if layout == "empty":
        x = torch.empty(shape, dtype=dtype, device=device)
    elif layout == "scalar":
        x = _make_base(dtype, (), seed, device)
    elif layout == "offset":
        total = 1
        for s in shape:
            total *= s
        base = _make_base(dtype, (total + 7,), seed, device)
        x = base[3:3 + total].reshape(shape)
    elif layout == "gap":
        bshape = list(shape)
        bshape[-1] *= 2
        base = _make_base(dtype, tuple(bshape), seed, device)
        x = base[..., ::2]
    elif layout == "transpose":
        bshape = list(shape)
        if len(bshape) >= 2:
            bshape[-2], bshape[-1] = bshape[-1], bshape[-2]
        base = _make_base(dtype, tuple(bshape), seed, device)
        x = base.transpose(-1, -2)
    elif layout == "permute":
        rank = len(shape)
        bshape = list(shape[1:]) + [shape[0]]
        base = _make_base(dtype, tuple(bshape), seed, device)
        x = base.permute(rank - 1, *range(rank - 1))
    elif layout == "channels_last":
        base = _make_base(dtype, tuple(shape), seed, device)
        x = base.to(memory_format=torch.channels_last)
    else:
        x = _make_base(dtype, tuple(shape), seed, device)
    if spec.get("conj"):
        x = x.conj()
    return x


def _raw_storage(t):
    st = t.untyped_storage()
    nbytes = st.nbytes()
    v = torch.empty(0, dtype=torch.uint8, device=t.device)
    v.set_(st, 0, (nbytes,))
    return v.clone()


def _bits(t):
    return t.contiguous().cpu().view(torch.uint8)


def _check_output(x, out, ref):
    if not isinstance(out, torch.Tensor):
        raise AssertionError("candidate did not return a tensor")
    if tuple(out.shape) != tuple(ref.shape):
        raise AssertionError(f"shape mismatch: {tuple(out.shape)} != {tuple(ref.shape)}")
    if out.dtype != ref.dtype:
        raise AssertionError(f"dtype mismatch: {out.dtype} != {ref.dtype}")
    if out.device != ref.device:
        raise AssertionError("output device mismatch")
    if out.is_conj():
        raise AssertionError("output still carries the conjugate bit")
    if tuple(out.stride()) != tuple(ref.stride()):
        raise AssertionError(f"layout mismatch: stride {tuple(out.stride())} != {tuple(ref.stride())}")
    if out.storage_offset() != ref.storage_offset():
        raise AssertionError(f"storage_offset mismatch: {out.storage_offset()} != {ref.storage_offset()}")
    if x.numel() > 0 and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
        raise AssertionError("output aliases the input storage")
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0, equal_nan=True)


def check_case(case, suite, think, reference):
    spec = case["inputs"]["spec"]
    row = {"case_id": case.get("name"), "suite": suite, "tolerance": case.get("tolerance", {})}
    try:
        x = make_input(case) if "seed" in case and "inputs" in case and "spec" in case["inputs"] else build_spec_input(spec)
        before = _raw_storage(x)
        ref = reference.run(x)
        out = think(x)
        _check_output(x, out, ref)
        if not torch.equal(_raw_storage(x), before):
            raise AssertionError("candidate mutated the input storage")
        row["passed"] = True
    except Exception as exc:  # noqa: BLE001
        row["passed"] = False
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_supplementary(think, reference):
    rows = []
    for dtype, shape, layout, conj, seed in SUPPLEMENTARY_SPECS:
        case = {
            "name": f"S_{dtype}_{'x'.join(map(str, shape))}_{layout}_conj{int(conj)}",
            "inputs": {"spec": {"dtype": dtype, "shape": shape, "layout": layout, "conj": conj, "seed": seed}},
        }
        rows.append(check_case(case, "supplementary", think, reference))
    return rows


def _check_contract_rows(reference, candidate, baseline):
    rows = []

    def add(name, ok, error=None, **extra):
        row = {"case": name, "passed": bool(ok), "error": error}
        row.update(extra)
        rows.append(row)

    # 1. fresh output / non-alias / no input mutation
    try:
        for dtype, shape in ((torch.float32, (4, 8)), (torch.complex64, (4, 8))):
            x = _make_base(dtype, shape, 7100, DEVICE)
            before = _raw_storage(x)
            a = candidate(x)
            b = candidate(x)
            torch.cuda.synchronize()
            assert a.data_ptr() != x.data_ptr(), "output aliases input storage"
            assert a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr(), "two calls share output storage"
            assert not a.is_conj() and not b.is_conj(), "output conj bit set"
            assert torch.equal(_raw_storage(x), before), "candidate mutated input"
        add("fresh_output_non_alias", True)
    except Exception as exc:  # noqa: BLE001
        add("fresh_output_non_alias", False, f"{type(exc).__name__}: {exc}")

    # 2. preserve_format layout: dense transpose/channels-last preserved, gap -> contiguous
    try:
        base = _make_base(torch.complex64, (5, 7, 4, 4), 7200, DEVICE)
        for x in (base.transpose(2, 3), base.to(memory_format=torch.channels_last), base[:, :, :, ::2]):
            ref = reference.run(x)
            out = candidate(x)
            assert tuple(out.stride()) == tuple(ref.stride()), f"stride {tuple(out.stride())} != {tuple(ref.stride())}"
            torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0, equal_nan=True)
        add("layout_preserve_format", True)
    except Exception as exc:  # noqa: BLE001
        add("layout_preserve_format", False, f"{type(exc).__name__}: {exc}")

    # 3. conjugate-bit semantics: bit set cancels the negation, output bit clear
    try:
        for dt, real in ((torch.complex64, torch.float32), (torch.complex128, torch.float64)):
            re = torch.randn((6, 8), device=DEVICE, dtype=real)
            im = torch.randn((6, 8), device=DEVICE, dtype=real)
            plain = torch.complex(re, im).to(dt)
            for x in (plain.conj(), plain.conj().transpose(-1, -2), plain, plain.transpose(-1, -2)):
                ref = reference.run(x)
                out = candidate(x)
                assert not out.is_conj()
                torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0, equal_nan=True)
                torch.testing.assert_close(out, torch.conj(x), atol=0.0, rtol=0.0, equal_nan=True)
        add("conj_bit_semantics", True)
    except Exception as exc:  # noqa: BLE001
        add("conj_bit_semantics", False, f"{type(exc).__name__}: {exc}")

    # 4. special values: signed zero, ±inf, NaN stay exact (except sign of zero)
    try:
        x32 = torch.tensor([0.0, -0.0, float("nan"), float("inf"), -float("inf"), 1.5, -2.25], dtype=torch.float32, device=DEVICE)
        re = torch.tensor([0.0, -0.0, float("nan"), float("inf"), -float("inf"), 1.5, -2.25, 3.0], dtype=torch.float32, device=DEVICE)
        im = torch.tensor([-0.0, 0.0, float("nan"), 2.0, -2.0, -1.5, 2.25, 0.0], dtype=torch.float32, device=DEVICE)
        xc = torch.complex(re, im)
        xc128 = torch.complex(re.double(), im.double())
        for x in (x32, xc, xc128, xc.conj(), xc128.conj()):
            ref = reference.run(x)
            out = candidate(x)
            assert not out.is_conj()
            torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0, equal_nan=True)
            assert torch.equal(torch.isnan(out), torch.isnan(ref))
            assert torch.equal(torch.isinf(out), torch.isinf(ref))
        add("special_values", True)
    except Exception as exc:  # noqa: BLE001
        add("special_values", False, f"{type(exc).__name__}: {exc}")

    # 5. empty tensors and 0-d scalars
    try:
        for dt, shape in ((torch.float32, (0,)), (torch.complex64, (0, 5)), (torch.float32, (2, 0, 3)), (torch.float64, ()), (torch.complex64, ()), (torch.complex128, ()), (torch.bool, (0, 3))):
            x = _make_base(dt, shape, 7300, DEVICE)
            ref = reference.run(x)
            out = candidate(x)
            _check_output(x, out, ref)
        add("empty_and_scalar", True)
    except Exception as exc:  # noqa: BLE001
        add("empty_and_scalar", False, f"{type(exc).__name__}: {exc}")

    # 6. storage offsets / pointer alignments across dtypes
    try:
        for dt in (torch.float32, torch.float16, torch.complex64, torch.complex128):
            total = 1024 if dt != torch.complex128 else 256
            base = _make_base(dt, (total + 16,), 7400, DEVICE)
            for off in (0, 1, 3, 7, 8):
                x = base[off:off + total]
                ref = reference.run(x)
                out = candidate(x)
                assert out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
                torch.testing.assert_close(out, ref, atol=0.0, rtol=0.0, equal_nan=True)
        add("offset_and_alignment", True)
    except Exception as exc:  # noqa: BLE001
        add("offset_and_alignment", False, f"{type(exc).__name__}: {exc}")

    # 7. non-default stream is honoured
    try:
        stream = torch.cuda.Stream(device=DEVICE_INDEX)
        for dt in (torch.float32, torch.complex64):
            x = make_input({"inputs": {"spec": {"dtype": str(dt).split(".")[-1], "shape": [1, 4, 16, 16]}}, "seed": 7500})
            ref = reference.run(x)
            with torch.cuda.stream(stream):
                out = candidate(x)
                out_cpu = out.to("cpu")
            stream.synchronize()
            torch.cuda.synchronize()
            torch.testing.assert_close(out_cpu, ref.cpu(), atol=0.0, rtol=0.0, equal_nan=True)
        add("non_default_stream", True)
    except Exception as exc:  # noqa: BLE001
        add("non_default_stream", False, f"{type(exc).__name__}: {exc}")

    # 8. baselines satisfy the same contract
    try:
        for entry in (baseline.native_run, baseline.flag_gems_run):
            for dt in (torch.float32, torch.complex64):
                x = make_input({"inputs": {"spec": {"dtype": str(dt).split(".")[-1], "shape": [7, 9], "transpose": True, "conj": False}}, "seed": 7600})
                out = entry(x)
                ref = reference.run(x)
                _check_output(x, out, ref)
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


def bench_pool(fns, labels, iters, warmup=TIMING_WARMUP, trials=TIMING_TRIALS):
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
    official = [check_case(c, "official", candidate, reference) for c in cases]
    supplementary = run_supplementary(candidate, reference)
    contract = _check_contract_rows(reference, candidate, baseline)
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
        "baseline": {**baseline_identity(baseline), "passed": 0, "total": 2 * len(cases),
                     "native": {"label": str(getattr(baseline, "NATIVE_LABEL", "native")), "passed": 0, "total": len(cases)},
                     "flag_gems": {"label": str(getattr(baseline, "FLAG_GEMS_LABEL", "flag_gems")), "passed": 0, "total": len(cases)}},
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
    official = [check_case(c, "official", candidate, reference) for c in cases]
    supplementary = run_supplementary(candidate, reference)
    contract = _check_contract_rows(reference, candidate, baseline)
    native_rows = [check_case(c, "official", baseline.native_run, reference) for c in cases]
    fg_rows = [check_case(c, "official", baseline.flag_gems_run, reference) for c in cases]
    result["official"]["passed"] = sum(r["passed"] for r in official)
    result["supplementary"]["passed"] = sum(r["passed"] for r in supplementary)
    result["contract_checks"]["passed"] = sum(r["passed"] for r in contract)
    result["baseline"]["native"]["passed"] = sum(r["passed"] for r in native_rows)
    result["baseline"]["flag_gems"]["passed"] = sum(r["passed"] for r in fg_rows)
    result["baseline"]["passed"] = result["baseline"]["native"]["passed"] + result["baseline"]["flag_gems"]["passed"]
    result["cases"] = official
    result["supplementary_cases"] = supplementary
    result["contract_rows"] = contract
    result["failed_cases"] = (
        [r for r in official + supplementary if not r["passed"]]
        + [r for r in contract if not r["passed"]]
        + [dict(r, suite="baseline_native") for r in native_rows if not r["passed"]]
        + [dict(r, suite="baseline_flag_gems") for r in fg_rows if not r["passed"]]
    )
    all_correct = not result["failed_cases"]
    if not all_correct:
        result["error"] = "correctness or contract check failed"
        write_json(Path(args.output) / "result.json", result)
        print(f"[evaluate] correctness failed: {json.dumps(result['failed_cases'])[:800]}")
        return 1
    per_case = []
    for case in timing_cases:
        spec = case["inputs"]["spec"]
        x = make_input(case)
        numel = int(x.numel())
        iters = timing_iters(numel)
        ref = reference.run(x)
        # validate candidate and both baselines on the timed input before timing
        for label, fn in (("candidate", candidate), ("native", baseline.native_run), ("flag_gems", baseline.flag_gems_run)):
            try:
                _check_output(x, fn(x), ref)
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"timing input check failed for {label}: {type(exc).__name__}: {exc}"
                write_json(Path(args.output) / "result.json", result)
                print("[evaluate] " + result["error"])
                return 1
        torch.cuda.synchronize()
        cand_fn = lambda x=x: candidate(x)
        native_fn = lambda x=x: baseline.native_run(x)
        fg_fn = lambda x=x: baseline.flag_gems_run(x)
        medians, samples = bench_pool(
            [cand_fn, native_fn, fg_fn],
            ["candidate", "native", "flag_gems"],
            iters,
        )
        cand_ms = medians["candidate"]
        native_ms = medians["native"]
        fg_ms = medians["flag_gems"]
        baseline_ms = min(native_ms, fg_ms)
        ratio = baseline_ms / cand_ms if cand_ms > 0 else 0.0
        per_case.append({
            "name": case.get("name"),
            "dtype": spec.get("dtype"),
            "shape": spec.get("shape"),
            "numel": numel,
            "iters": iters,
            "baseline_ms": round(baseline_ms, 6),
            "candidate_ms": round(cand_ms, 6),
            "speedup": round(ratio, 4),
            "native_ms": round(native_ms, 6),
            "native_speedup": round(native_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "flag_gems_ms": round(fg_ms, 6),
            "flag_gems_speedup": round(fg_ms / cand_ms if cand_ms > 0 else 0.0, 4),
            "baseline_source": "native" if native_ms <= fg_ms else "flag_gems",
            "samples": {
                "candidate_ms": [round(v, 6) for v in samples["candidate"]],
                "native_ms": [round(v, 6) for v in samples["native"]],
                "flag_gems_ms": [round(v, 6) for v in samples["flag_gems"]],
            },
        })
        print(f"[evaluate] {case.get('name')} dtype={spec.get('dtype')} numel={numel} "
              f"native={native_ms:.4f}ms flag_gems={fg_ms:.4f}ms cand={cand_ms:.4f}ms speedup={ratio:.3f}")
    result["timed_cases"] = len(per_case)
    result["timing"] = per_case
    result["score"] = round(math.exp(sum(math.log(c["speedup"]) for c in per_case) / len(per_case)), 4)
    result["raw_score"] = result["score"]
    result["native_geo_mean"] = round(math.exp(sum(math.log(c["native_speedup"]) for c in per_case) / len(per_case)), 4)
    result["flag_gems_geo_mean"] = round(math.exp(sum(math.log(c["flag_gems_speedup"]) for c in per_case) / len(per_case)), 4)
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
    print(f"[evaluate] SUMMARY status=passed score={result['score']} native_geo={result['native_geo_mean']} flag_gems_geo={result['flag_gems_geo_mean']}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="_conj_physical trusted task evaluator")
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA/HIP device is required for _conj_physical task evaluation")
    torch.cuda.set_device(DEVICE_INDEX)
    if args.mode == "preflight":
        return run_preflight(args)
    return run_evaluate(args)


if __name__ == "__main__":
    sys.exit(main())
