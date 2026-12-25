"""Re-run migrated NVIDIA benchmarks with their original timing denominators."""

import os
from pathlib import Path

import pytest

from kda_operator.tests._replay import run_replay, verify_snapshot

ROOT = Path(__file__).resolve().parents[1] / "nvidia"
OPERATORS = sorted(path.parent.name for path in ROOT.glob("*/score.json"))


@pytest.mark.parametrize("operator", OPERATORS)
def test_frozen_snapshot(operator):
    verify_snapshot(ROOT / operator)


@pytest.fixture(scope="session")
def nvidia_device():
    if os.environ.get("KDA_RUN_NVIDIA") != "1":
        pytest.skip("set KDA_RUN_NVIDIA=1 to run on a reserved NVIDIA GPU")
    import torch

    assert torch.version.cuda and torch.cuda.is_available(), "CUDA PyTorch and a visible NVIDIA GPU are required"
    return torch


def test_gcd_device_smoke(nvidia_device):
    from kda_operator.nvidia.gcd.baseline import gcd as baseline
    from kda_operator.nvidia.gcd.optimized import gcd as optimized

    torch = nvidia_device
    left = torch.tensor([[0], [-27], [14]], dtype=torch.int32, device="cuda:0")
    right = torch.tensor([0, 18, -21, 17], dtype=torch.int32, device="cuda:0")
    expected = torch.gcd(left, right)
    for operation in (baseline, optimized):
        torch.testing.assert_close(operation(left, right), expected, rtol=0, atol=0)


@pytest.mark.parametrize("operator", OPERATORS)
def test_replay(operator, nvidia_device, tmp_path, record_property):
    run_replay(ROOT / operator, tmp_path, record_property)
