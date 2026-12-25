"""Ascend A/B tests against the vendored FlagGems baseline at the pinned commit."""
from __future__ import annotations

import importlib.util
import statistics
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
ROOT = Path(__file__).resolve().parents[3]
CASES = ("selu_", "log10_")
SHAPE = (1 << 20,)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pair(operator: str):
    directory = ROOT / "src" / "kda_operator" / "ascend" / operator
    baseline = load_module(directory / "baseline.py", f"flag_gems_{operator}")
    optimized = load_module(directory / "optimized.py", f"kda_{operator}")
    return getattr(baseline, operator), optimized.run


def make_input(operator: str, seed: int, dtype):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    value = torch.rand(SHAPE, generator=generator, dtype=torch.float32)
    if operator == "selu_":
        value = value * 8 - 4
    else:
        value = value + 0.05
    return value.to(device="npu:0", dtype=dtype)


def time_inplace(fn, template, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn(template.clone())
    torch.npu.synchronize()
    samples = []
    for _ in range(repeats):
        value = template.clone()
        torch.npu.synchronize()
        start = time.perf_counter()
        fn(value)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


@pytest.fixture(scope="session", autouse=True)
def require_ascend():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Huawei Ascend and torch_npu")


@pytest.mark.parametrize("operator", CASES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_correctness_and_alias(operator, dtype):
    baseline, optimized = load_pair(operator)
    source = make_input(operator, 20261225, dtype)
    expected, actual = source.clone(), source.clone()
    expected_result, actual_result = baseline(expected), optimized(actual)
    torch.npu.synchronize()
    assert expected_result.data_ptr() == expected.data_ptr()
    assert actual_result.data_ptr() == actual.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("operator", CASES)
def test_speedup_vs_flaggems(operator, record_property):
    baseline, optimized = load_pair(operator)
    template = make_input(operator, 20261225, torch.float32)
    warmup, repeats = 5, 20
    baseline_ms = time_inplace(baseline, template, warmup, repeats)
    optimized_ms = time_inplace(optimized, template, warmup, repeats)
    speedup = baseline_ms / optimized_ms
    record_property("baseline_median_ms", baseline_ms)
    record_property("optimized_median_ms", optimized_ms)
    record_property("speedup_vs_flaggems", speedup)
    print(f"{operator}: baseline={baseline_ms:.6f} ms, optimized={optimized_ms:.6f} ms, speedup={speedup:.4f}x")
    assert baseline_ms > 0 and optimized_ms > 0
