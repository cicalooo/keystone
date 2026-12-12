"""pytest hooks: process-wide planner state must not leak between tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))


@pytest.fixture(autouse=True)
def _reset_berth_planner_state():
    from pipeline import berth

    berth.reset_other_apps_history()
    berth.reset_fit_levels()
    yield
    berth.reset_other_apps_history()
    berth.reset_fit_levels()
