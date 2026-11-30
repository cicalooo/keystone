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


def main() -> int:
    passed = 0
    failed = 0
    modules = (
        "test_config_and_vram",
        "test_glimmer_video",
        "test_h3_workflow",
        "test_keystone_nodes",
        "test_model_stores_and_ninfer",
        "test_vault_encryption",
        "test_berth_and_server",
        "test_chat_and_jobs",
    )
    for mod_name in modules:
        mod = __import__(mod_name)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("test_"):
                continue
            cases = [(f"{mod_name}.{name}", {})]
            if hasattr(fn, "_parametrize"):
                arg, vals = fn._parametrize
                cases = [(f"{mod_name}.{name}[{v}]", {arg: v}) for v in vals]
            sig = inspect.signature(fn)
            for label, kw in cases:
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
