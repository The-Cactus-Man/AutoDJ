"""The app's log file, for finding out what happened when there is no console.

Everything the log panel shows, plus unexpected errors with their tracebacks,
goes to autodj.log (rotated at 1 MB, three files). Hard crashes in native code
(the sound driver, Qt) are written by faulthandler to autodj-crash.log.
"""

from __future__ import annotations

import faulthandler
import logging
import platform
from logging.handlers import RotatingFileHandler

from . import __version__, paths

log = logging.getLogger("autodj")
_crash_file = None


def setup() -> None:
    """Start logging to file. Safe to call more than once; never raises."""
    global _crash_file
    if log.handlers:
        return
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        paths.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(paths.LOG_FILE, maxBytes=1 << 20, backupCount=2,
                                encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s",
                                         "%Y-%m-%d %H:%M:%S"))
        log.addHandler(h)
        _crash_file = open(paths.CRASH_FILE, "a", encoding="utf-8")
        faulthandler.enable(_crash_file)
    except OSError:
        log.addHandler(logging.NullHandler())
        return
    frozen = " (portable)" if paths.PORTABLE else " (frozen)" if paths.FROZEN else ""
    log.info("AutoDJ %s%s, Python %s, %s", __version__, frozen,
             platform.python_version(), platform.platform())
    log.info("data: %s; cache and logs: %s", paths.DATA_DIR, paths.CACHE_ROOT)


def info(msg: str) -> None:
    log.info(msg.strip("\r\n"))


def error(msg: str) -> None:
    log.error(msg.strip("\r\n"))


def exception_text(t, v, tb) -> str:
    import traceback
    return "".join(traceback.format_exception(t, v, tb))


def report_header() -> str:
    """First lines of a copied error report."""
    kind = " (portable)" if paths.PORTABLE else " (frozen)" if paths.FROZEN else ""
    return (f"AutoDJ {__version__}{kind}, "
            f"Python {platform.python_version()}, {platform.platform()}\n")

