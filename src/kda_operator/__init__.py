"""KDA operator source snapshots and benchmark provenance."""

from __future__ import annotations

from argparse import ArgumentParser
import json
from importlib.resources import files


def records(backend: str = "ascend") -> list[dict]:
    root = files("kda_operator").joinpath(backend)
    rows = []
    for operator in sorted(path.name for path in root.iterdir() if path.is_dir()):
        score_path = root.joinpath(operator, "score.json")
        if score_path.is_file():
            rows.append(json.loads(score_path.read_text(encoding="utf-8")))
    return rows


def main() -> None:
    parser = ArgumentParser(description="List archived operator scores by backend.")
    parser.add_argument("--backend", choices=("ascend", "nvidia", "hygon"), default="ascend")
    backend = parser.parse_args().backend
    for row in records(backend):
        if backend != "ascend":
            print(f"{row['operator']}\t{row['speedup']:.6f}x\t{row['baseline']}")
            continue
        score = row.get("cann_score")
        display = "n/a" if score is None else f"{score:.6f}x"
        print(f"{row['operator']}\t{display}")
