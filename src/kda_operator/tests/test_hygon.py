"""Check migrated BW1000 artifacts and opt in to the frozen HIP benchmarks."""

from pathlib import Path
import os

import pytest

from kda_operator.tests._replay import read_json, run_replay, sha256, verify_snapshot

ROOT = Path(__file__).resolve().parents[1] / "hygon"
OPERATORS = sorted(path.parent.name for path in ROOT.glob("*/score.json"))


def check_baseline(operator, directory, result):
    if operator == "gcd":
        assert result["baseline"]["identity"]["kind"] == "flag_gems_5.4.0_gcd"
        assert not result["baseline"]["unexpected_failures"]
    elif operator == "apply_rotary_pos_emb":
        assert result["baseline"]["sha256"] == sha256(directory / "baseline.py")
    elif operator == "selective_scan":
        provenance = result["baseline_provenance"]
        assert provenance["kind"] == "community_sota_mamba_ssm"
        assert provenance["version"] == "2.3.2.post1"
        extension = provenance["extension"]
        assert extension["sha256"] == extension["pinned_sha256"]


@pytest.mark.parametrize("operator", OPERATORS)
def test_frozen_snapshot(operator):
    directory = ROOT / operator
    meta = verify_snapshot(directory)
    assert meta["backend"] == "hygon"
    check_baseline(operator, directory, read_json(directory / "result.json"))


@pytest.fixture(scope="session")
def hygon_device():
    if os.environ.get("KDA_RUN_HYGON") != "1":
        pytest.skip("set KDA_RUN_HYGON=1 to run on a reserved Hygon BW1000")
    import torch

    assert torch.version.hip and torch.cuda.is_available(), "HIP PyTorch and a visible DCU are required"
    properties = torch.cuda.get_device_properties(0)
    assert properties.gcnArchName.split(":", 1)[0] == "gfx936", "the frozen cases target BW1000/gfx936"
    return torch


def test_gcd_device_smoke(hygon_device):
    from kda_operator.hygon.gcd.baseline import run as baseline
    from kda_operator.hygon.gcd.optimized import gcd as optimized

    torch = hygon_device
    left = torch.tensor([[0], [-27], [14]], dtype=torch.int32, device="cuda:0")
    right = torch.tensor([0, 18, -21, 17], dtype=torch.int32, device="cuda:0")
    expected = torch.tensor([[0, 18, 21, 17], [27, 9, 3, 1], [14, 2, 7, 1]],
                            dtype=torch.int32, device="cuda:0")
    for operation in (baseline, optimized):
        torch.testing.assert_close(operation(left, right), expected, rtol=0, atol=0)


@pytest.mark.parametrize("operator", OPERATORS)
def test_replay(operator, hygon_device, tmp_path, record_property):
    directory = ROOT / operator
    if operator == "apply_rotary_pos_emb":
        from importlib.util import find_spec
        from kda_operator.hygon.apply_rotary_pos_emb import baseline

        for module, digest in (("flash_attn.ops.triton.rotary", baseline.FLASH_ATTN_ROTARY_SHA256),
                               ("flag_gems.fused.rotary_embedding", baseline.FLAG_GEMS_ROTARY_SHA256)):
            spec = find_spec(module)
            assert spec and spec.origin and sha256(Path(spec.origin)) == digest, f"baseline source differs: {module}"
    result = run_replay(directory, tmp_path, record_property)
    check_baseline(operator, directory, result)
