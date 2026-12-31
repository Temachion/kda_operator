"""Shared assertions and subprocess runner for frozen GPU benchmarks."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "kda_operator"

# Both historical harnesses have identical bytes, including their version string.
HARNESS = PACKAGE_ROOT / "nvidia" / "native_harness.py"


def read_json(path):
    return json.loads(path.read_bytes())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_score(meta, result):
    assert result["source_sha256"] == meta["source_sha256"]
    if meta["replay"] == "native":
        assert result["status"] == "PASSED" and not result["timing_skipped"]
        assert result["num_passed"] == result["num_workloads"] > 0
        assert sum(row["phase"] == "timing" for row in result["per_workload"]) == meta["timed_cases"]
        score = result["geo_mean"]
    else:
        assert result["full_passed"]
        if "timing_total" in result:
            assert result["status"] == "PASSED"
            assert result["timing_passed"] == result["timing_total"] == meta["timed_cases"]
        else:
            assert result["status"] == "passed"
            assert result["timed_cases"] == meta["timed_cases"]
        baseline = result.get("baseline", {})
        reported_kind = result.get("baseline_reference_kind")
        if isinstance(baseline, dict):
            reported_kind = (reported_kind or baseline.get("reference_kind")
                             or baseline.get("identity", {}).get("kind") or baseline.get("kind"))
        reported_kind = (reported_kind or result.get("baseline_provenance", {}).get("reference_kind")
                         or result.get("reference_kind"))
        if reported_kind is not None:
            assert reported_kind == meta["reference_kind"]
        for name, digest in result.get("contract_identity", {}).items():
            assert meta["files"][name] == digest
        score = result["score"]
    assert math.isfinite(score) and score > 0
    return score


def verify_snapshot(directory):
    meta = read_json(directory / "score.json")
    for name, digest in meta["files"].items():
        assert sha256(directory / name) == digest, (directory.name, name)
    assert sha256(directory / "optimized.py") == meta["source_sha256"]
    result = read_json(directory / "result.json")
    assert checked_score(meta, result) == meta["speedup"]
    if "audit-final.json" in meta["files"]:
        audit = read_json(directory / "audit-final.json")
        row, = audit["rows"]
        assert audit["evidence_verified"] and row["accepted"] and row["full_passed"]
        assert audit["backend"] == {"nvidia": "nvidia", "hygon": "dcu"}[meta["backend"]]
        assert row["operator"] == meta["operator"] == directory.name
        assert row["source_sha256"] == meta["source_sha256"]
        assert row["formal_cases"] == meta["timed_cases"] and row["geo_mean"] == meta["speedup"]
    if "task-manifest.json" in meta["files"]:
        manifest = read_json(directory / "task-manifest.json")
        for entry in manifest["files"]:
            assert meta["files"][entry["path"]] == entry["sha256"]
    independent = directory / "independent"
    if independent.is_dir():
        for entry in read_json(independent / "index.json"):
            path = independent / entry["file"]
            assert sha256(path) == entry["sha256"]
            checked_score(meta, read_json(path))
    if meta["replay"] == "native":
        request = read_json(directory / "request.json")
        source, = request["implementation"]["sources"]
        assert source["content"].encode() == (directory / "optimized.py").read_bytes()
        identity = result["identity"]
        assert sha256(HARNESS) == identity["harness"]["sha256"]
        for group, path in (("contract", "contracts"), ("reference", "references/pytorch")):
            for name, digest in identity[group].items():
                assert sha256(directory / path / name) == digest
        for name, digest in identity["checks"].items():
            assert sha256(directory / name) == digest
    return meta


def run_replay(directory, tmp_path, record_property):
    meta = verify_snapshot(directory)
    output = tmp_path / "evaluation"
    if meta["replay"] == "native":
        verify = tmp_path / "verify.json"
        subprocess.run([sys.executable, str(HARNESS), "verify", "--operator-dir", str(directory),
                        "--source", str(directory / "optimized.py"), "--output", str(verify)], check=True)
        verification = read_json(verify)
        assert verification["source_sha256"] == meta["source_sha256"]
        assert verification["passed"] == verification["total"] > 0
        command = [str(HARNESS), "evaluate", "--operator-dir", str(directory), "--request", str(directory / "request.json")]
    else:
        command = [str(directory / "eval.py"), "evaluate", "--source", str(directory / "optimized.py")]
    subprocess.run([sys.executable, *command, "--output", str(output)], cwd=directory, check=True)
    result = read_json(output / "result.json")
    score = checked_score(meta, result)
    gpu = result.get("gpu") or result.get("device")
    if isinstance(gpu, dict):
        gpu = gpu.get("name") or gpu["device"]
    record_property("gpu", gpu)
    record_property("reference_kind", meta["reference_kind"])
    record_property("speedup", score)
    print(f"{directory.name}: {score:.4f}x vs {meta['baseline']} on {gpu} ({meta['timed_cases']} timed cases)")
    return result
