"""Where AutoDJ keeps its data.

- From source: the project folder, as before.
- Portable (the zip): a file portable.txt next to AutoDJ.exe puts everything
  (queue, settings, corrections, cache, logs) in the folder data\\ beside it,
  so the app leaves nothing on the computer. If that folder cannot be written
  (e.g. unpacked under Program Files), the installed layout below is used.
- Installed: %APPDATA%\\AutoDJ for state and corrections, %LOCALAPPDATA%\\AutoDJ
  for the analysis cache (which can be rebuilt) and the logs.
AUTODJ_DATA overrides all of these.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
SOURCE_ROOT = Path(__file__).resolve().parent.parent


APP_DIR = Path(sys.executable).resolve().parent if FROZEN else SOURCE_ROOT
PORTABLE_MARKER = APP_DIR / "portable.txt"


def _portable_dir() -> Path | None:
    """data\\ next to the exe, if the app is portable and the folder is writable."""
    if not (FROZEN and PORTABLE_MARKER.exists()):
        return None
    d = APP_DIR / "data"
    try:
        d.mkdir(exist_ok=True)
        probe = d / ".write-test"
        probe.write_bytes(b"")
        probe.unlink()
        return d
    except OSError:
        return None


PORTABLE_DIR = _portable_dir()
PORTABLE = PORTABLE_DIR is not None


def _dir(env: str) -> Path:
    override = os.environ.get("AUTODJ_DATA")
    if override:
        return Path(override)
    if not FROZEN:
        return SOURCE_ROOT
    if PORTABLE_DIR is not None:
        return PORTABLE_DIR
    base = os.environ.get(env) or str(Path.home())
    return Path(base) / "AutoDJ"


DATA_DIR = _dir("APPDATA")          # state.json, corrections.json, playlists/
CACHE_ROOT = _dir("LOCALAPPDATA")   # cache/, check/

CACHE_DIR = CACHE_ROOT / "cache"
CHECK_DIR = CACHE_ROOT / "check"
STATE_FILE = DATA_DIR / "state.json"
CORRECTIONS_FILE = DATA_DIR / "corrections.json"
PLAYLIST_DIR = DATA_DIR / "playlists"
LOG_FILE = CACHE_ROOT / "autodj.log"          # rotated: autodj.log.1, .2
CRASH_FILE = CACHE_ROOT / "autodj-crash.log"  # hard crashes (faulthandler)
# Read-only files that ship with the app (icons, licence notices): the bundle in
# a frozen build, the project folder from source.
RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", SOURCE_ROOT))
