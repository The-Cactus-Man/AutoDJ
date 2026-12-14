"""Where AutoDJ keeps its data.

Run from source, everything stays in the project folder, as before. A frozen
build (PyInstaller) must not write next to its own files, so it uses
%APPDATA%\\AutoDJ for state and corrections, and %LOCALAPPDATA%\\AutoDJ for the
analysis cache (which can be rebuilt). AUTODJ_DATA overrides both.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
SOURCE_ROOT = Path(__file__).resolve().parent.parent


def _dir(env: str) -> Path:
    override = os.environ.get("AUTODJ_DATA")
    if override:
        return Path(override)
    if not FROZEN:
        return SOURCE_ROOT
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
