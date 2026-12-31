#!/usr/bin/env python3
"""Run the frozen ``hardswish`` task evaluator inside the remote DCU container.

The HG-KDA task runtime executes this wrapper on the control host.  The task
snapshot (eval.py, baseline.py, reference.py, correctness.jsonl, timing.jsonl)
and the frozen candidate are pushed to a fresh directory inside
``kda-torchprof-bw1000`` on ``baai-bw1000`` (Hygon BW1000, gfx936), run under a
GPU lock with the container's FlagOS Python, and only the produced JSON evidence
is pulled back.

Device selection: HIP_VISIBLE_DEVICES is the reliable selector on this stack;
ROCR_VISIBLE_DEVICES breaks torch initialization.  The default index is 3 (the
prober's initial idle check at 09:0x container time / 17:0x local found all 8
HCUs idle at 0% HCU/VRAM and selected device 3; re-check ``hy-smi`` before long
runs); ``KDA_HARDSWISH_DEVICE`` overrides it.  All devices share
``/work/kda-hardswish/gpu.lock`` (the probe and builder scratch work, and every
formal run, serialize on this lock).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SSH_HOST = "baai-bw1000"
CONTAINER = "kda-torchprof-bw1000"
REMOTE_ROOT = "/work/kda-hardswish/task-runs"
GPU_LOCK = "/work/kda-hardswish/gpu.lock"
TRITON_CACHE = "/work/kda-hardswish/triton-cache"
DEVICE_PYTHON = "/flagos/bin/python3"
DEFAULT_DEVICE = "3"
HERE = Path(__file__).resolve().parent
TASK_FILES = (
    "eval.py",
    "baseline.py",
    "reference.py",
    "correctness.jsonl",
    "timing.jsonl",
)
OFFICIAL = 18
SUPPLEMENTARY = 63
CONTRACT = 8
# Supported baseline checks: native 18 official + FlagGems 18 official (its
# hardswish implementation materialises non-contiguous inputs via x.contiguous()).
BASELINE_TOTAL = 36
BASELINE_KIND = "dcu_hardswish__best_of_native_torch_flag_gems_5.4.0"
ORACLE_KIND = "dcu_hardswish__pytorch_v1"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def docker_inner(script: str) -> list[str]:
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30",
        "-o", "ConnectTimeout=20", SSH_HOST,
        shlex.join([
            "docker", "exec", "-i", "-w", "/", CONTAINER,
            "bash", "-lc", script,
        ]),
    ]


def write_failure(output: Path, mode: str, digest: str, message: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if mode == "preflight":
        payload = {
            "mode": "preflight",
            "status": "failed",
            "passed": 0,
            "total": OFFICIAL + SUPPLEMENTARY + CONTRACT,
            "official": {"passed": 0, "total": OFFICIAL},
            "supplementary": {"passed": 0, "total": SUPPLEMENTARY},
            "contract_checks": {"passed": 0, "total": CONTRACT},
            "baseline": {"kind": BASELINE_KIND, "oracle_kind": ORACLE_KIND, "passed": 0, "total": BASELINE_TOTAL},
            "failed_cases": [{"case_id": None, "suite": "remote", "error": message}],
            "source_sha256": digest,
            "error": message,
        }
        name = "preflight.json"
    else:
        payload = {
            "mode": "evaluate",
            "status": "failed",
            "passed": 0,
            "full_passed": False,
            "score": 0.0,
            "raw_score": 0.0,
            "cases": [],
            "official": {"passed": 0, "total": OFFICIAL},
            "supplementary": {"passed": 0, "total": SUPPLEMENTARY},
            "contract_checks": {"passed": 0, "total": CONTRACT},
            "baseline": {"kind": BASELINE_KIND, "oracle_kind": ORACLE_KIND, "passed": 0, "total": BASELINE_TOTAL},
            "timed_cases": 0,
            "failed_cases": [{"case_id": None, "suite": "remote", "error": message}],
            "source_sha256": digest,
            "error": message,
            "reason": "remote evaluator did not produce a result: " + message,
        }
        name = "result.json"
    (output / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["preflight", "evaluate"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        write_failure(output, args.mode, "", f"missing candidate source: {source}")
        print(f"[remote_eval] missing candidate source: {source}", file=sys.stderr)
        return 1
    for name in TASK_FILES:
        if not (HERE / name).is_file():
            write_failure(output, args.mode, sha256_file(source), f"missing task file: {name}")
            print(f"[remote_eval] missing task file: {HERE / name}", file=sys.stderr)
            return 1
    digest = sha256_file(source)

    device = (os.environ.get("KDA_HARDSWISH_DEVICE") or DEFAULT_DEVICE).strip()
    if not device.isdigit() or not (0 <= int(device) <= 7):
        message = f"invalid KDA_HARDSWISH_DEVICE={device!r} (expected integer 0..7)"
        write_failure(output, args.mode, digest, message)
        print(message, file=sys.stderr)
        return 1

    tag = f"{time.strftime('%Y%m%dT%H%M%S')}-{digest[:12]}-{args.mode}-{os.getpid()}"
    workdir = f"{REMOTE_ROOT}/work/{tag}"

    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name in TASK_FILES:
            archive.add(HERE / name, arcname=name, recursive=False)
        archive.add(source, arcname="candidate.py", recursive=False)
    raw = payload.getvalue()

    push = docker_inner(
        f"mkdir -p {shlex.quote(REMOTE_ROOT)} {shlex.quote(workdir)} "
        f"{shlex.quote(TRITON_CACHE)} && touch {shlex.quote(GPU_LOCK)} && "
        f"tar -xf - -C {shlex.quote(workdir)}"
    )
    pushed = subprocess.run(push, input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if pushed.returncode != 0:
        message = "remote push failed: " + pushed.stderr.decode("utf8", "replace")[-2000:]
        print(message, file=sys.stderr)
        write_failure(output, args.mode, digest, message)
        return 1

    inner = (
        f"cd {shlex.quote(workdir)} && "
        "export PYTHONDONTWRITEBYTECODE=1 "
        f"DTK_VISIBLE_DEVICES={device} HIP_VISIBLE_DEVICES={device} && "
        "unset ROCR_VISIBLE_DEVICES && "
        f"export TRITON_CACHE_DIR={shlex.quote(TRITON_CACHE)} && "
        "export OMP_NUM_THREADS=1 && "
        f"flock {shlex.quote(GPU_LOCK)} {shlex.quote(DEVICE_PYTHON)} eval.py "
        f"{args.mode} --source candidate.py --output out"
    )
    started = time.time()
    completed = subprocess.run(docker_inner(inner), check=False)
    elapsed = time.time() - started
    code = completed.returncode

    result_name = "preflight.json" if args.mode == "preflight" else "result.json"
    remote_result = f"{workdir}/out/{result_name}"
    pulled = subprocess.run(
        docker_inner(f"cat {shlex.quote(remote_result)}"),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if pulled.returncode != 0 or not pulled.stdout.strip():
        message = (
            f"remote evaluator produced no {result_name} (eval exit {code}, elapsed {elapsed:.1f}s): "
            + pulled.stderr.decode("utf8", "replace")[-2000:]
        )
        print(message, file=sys.stderr)
        write_failure(output, args.mode, digest, message)
        return code if code != 0 else 1
    try:
        document = json.loads(pulled.stdout.decode("utf8"))
    except Exception as exc:  # noqa: BLE001
        message = f"remote result is not JSON: {type(exc).__name__}: {exc}"
        print(message, file=sys.stderr)
        write_failure(output, args.mode, digest, message)
        return 1
    if document.get("source_sha256") != digest:
        message = f"remote result source mismatch: {document.get('source_sha256')} != {digest}"
        print(message, file=sys.stderr)
        write_failure(output, args.mode, digest, message)
        return 1
    if args.mode == "evaluate":
        score = document.get("score")
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            message = f"remote evaluate result has non-finite score: {score!r}"
            print(message, file=sys.stderr)
            write_failure(output, args.mode, digest, message)
            return 1
    document["wrapper"] = {
        "ssh_host": SSH_HOST,
        "container": CONTAINER,
        "workdir": workdir,
        "gpu_lock": GPU_LOCK,
        "device_python": DEVICE_PYTHON,
        "device": device,
        "elapsed_seconds": round(elapsed, 1),
        "evaluator_returncode": code,
    }
    (output / result_name).write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps({
        "mode": args.mode,
        "status": document.get("status"),
        "passed": document.get("passed"),
        "score": document.get("score"),
    }, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
