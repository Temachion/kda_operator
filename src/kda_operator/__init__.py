"""KDA operator source snapshots and benchmark provenance."""

from __future__ import annotations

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
