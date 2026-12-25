"""Small console wrappers for listing scores and running pytest."""

from __future__ import annotations

import sys
from pathlib import Path


def run_tests() -> None:
    import pytest

    project = Path(__file__).resolve().parents[2]
    tests = project / "tests" / "test_ascend_benchmarks.py"
    raise SystemExit(pytest.main(["-q", "-s", str(tests), *sys.argv[1:]]))
