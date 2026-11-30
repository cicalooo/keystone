"""Local logging helper for the pack.

All node chatter goes through cf_log()/cf_warn() so it can be silenced
(CF_LOG_QUIET=1, or raise the level on the "cuteandfunny" logger) instead of
being ~60 scattered print() calls that ComfyUI always shows.

The handler resolves sys.stdout at emit time, so tests using
contextlib.redirect_stdout still capture the messages.

    CF_LOG_QUIET=1 python ...     # nothing from the pack
    CF_LOG_LEVEL=WARNING python ...
"""
from __future__ import annotations

import logging
import os
import sys

QUIET = os.environ.get("CF_LOG_QUIET", "") == "1"

LOG = logging.getLogger("cuteandfunny")
LOG.setLevel(os.environ.get("CF_LOG_LEVEL", "INFO"))


class _StdoutHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if QUIET:
            return
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:
            pass


if not any(isinstance(h, _StdoutHandler) for h in LOG.handlers):
    LOG.addHandler(_StdoutHandler())


def cf_log(message: str) -> None:
    LOG.info(message)


def cf_warn(message: str) -> None:
    LOG.warning(message)
