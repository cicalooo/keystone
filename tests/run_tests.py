#!/usr/bin/env python3
"""Zero-dependency test runner for standalone keystone Studio."""
from __future__ import annotations

import inspect
import sys
import tempfile
import traceback
import types
from pathlib import Path

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = KEYSTONE_ROOT / "tests"
for p in (KEYSTONE_ROOT, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if "pytest" not in sys.modules:
    try:
        import pytest  # noqa: F401
    except ImportError:
        pmod = types.ModuleType("pytest")

        class _Mark:
            def parametrize(self, argname: str, values):
                def deco(fn):
                    fn._parametrize = (argname, list(values))
                    return fn

                return deco

        pmod.mark = _Mark()  # type: ignore[attr-defined]
        sys.modules["pytest"] = pmod

def _cases_for(mod_name: str, name: str, fn) -> list[tuple[str, dict]]:
    """Expand one test into (label, kwargs) cases.

    Supports the no-pytest shim (`fn._parametrize`) and real pytest
    (`@pytest.mark.parametrize`, stored on `fn.pytestmark`), so the suite
    runs the same whether or not pytest is installed in the venv.
    """
    if hasattr(fn, "_parametrize"):
        arg, vals = fn._parametrize
        return [(f"{mod_name}.{name}[{v}]", {arg: v}) for v in vals]
    for mark in getattr(fn, "pytestmark", []):
        if getattr(mark, "name", "") != "parametrize" or len(mark.args) < 2:
            continue
        names = [n.strip() for n in str(mark.args[0]).split(",")]
        cases = []
        for v in mark.args[1]:
            row = tuple(v) if isinstance(v, (tuple, list)) else (v,)
            cases.append((f"{mod_name}.{name}[{row[0]}]", dict(zip(names, row))))
        return cases
    return [(f"{mod_name}.{name}", {})]


def _reset_shared_state() -> None:
    """Process-wide planner state must not leak between tests (see tests/conftest.py)."""
    from pipeline import berth

    berth.reset_other_apps_history()
    berth.reset_fit_levels()


def main() -> int:
    passed = 0
    failed = 0
    modules = (
        "test_config_and_vram",
        "test_glimmer_video",
        "test_h3_workflow",
        "test_keystone_nodes",
        "test_h3_adaln_lora",
        "test_krea2_edit_nodes",
        "test_stacks",
        "test_krea2_workflow",
        "test_h3_image_workflow",
        "test_hf_hub_and_downloads",
        "test_model_stores_and_llm",
        "test_vault_encryption",
        "test_berth_and_server",
        "test_chat_and_jobs",
        "test_prefetch_and_park",
        "test_gguf_speculation",
        "test_ninfer_engine",
        "test_basalt_engine",
        "test_gpu_fallback",
        "test_refmod_core",
        "test_reference_cluster",
        "test_improvements",
    )
    for mod_name in modules:
        mod = __import__(mod_name)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            cases = _cases_for(mod_name, name, fn)
            sig = inspect.signature(fn)
            for label, kw in cases:
                _reset_shared_state()
                try:
                    if "tmp_path" in sig.parameters:
                        with tempfile.TemporaryDirectory() as td:
                            fn(tmp_path=Path(td), **kw)
                    else:
                        fn(**kw)
                    print(f"PASS {label}")
                    passed += 1
                except Exception:
                    print(f"FAIL {label}")
                    traceback.print_exc()
                    failed += 1
    print(f"\nSummary: {passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
