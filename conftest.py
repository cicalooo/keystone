"""Repo-wide pytest guard: nothing under engine/ is ever collected.

engine/ holds ComfyUI, whose input/ and output/ folders are off-limits (see
AGENTS.md). pytest.ini keeps a bare `pytest` on tests/ and out of engine/ while
recursing; pytest skips those rules for paths named on the command line, so
this refuses an engine/ argument outright and skips any engine/ path that
collection still reaches.

A path inside engine/comfyui/ picks up ComfyUI's own pytest.ini instead of this
repo's, so this file can't guard it: never point pytest there.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent / "engine"


def _under_engine(path: str | os.PathLike) -> bool:
    candidates = {Path(os.path.abspath(path))}
    try:
        candidates.add(Path(path).resolve())
    except OSError:
        pass
    return any(p == ENGINE or ENGINE in p.parents for p in candidates)


def pytest_configure(config: pytest.Config) -> None:
    for arg in config.args:
        target = Path(config.invocation_params.dir, str(arg).split("::", 1)[0])
        if _under_engine(target):
            raise pytest.UsageError(
                f"{arg}: engine/ is off-limits to pytest (see AGENTS.md). Run `pytest tests/`."
            )


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    return True if _under_engine(collection_path) else None
