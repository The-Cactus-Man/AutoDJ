"""Playlists in M3U/M3U8 (the format Winamp, foobar2000, VLC and most DJ
programs read).

Written as UTF-8 (.m3u8) with #EXTINF lines and absolute paths. Read with
relative paths resolved from the list's folder; # lines are skipped.
"""

from __future__ import annotations

from pathlib import Path

PLAYLIST_EXT = {".m3u", ".m3u8"}


def read_m3u(path: str) -> tuple[list[str], list[str]]:
    """(tracks that exist, lines pointing at missing files)."""
    p = Path(path)
    raw = p.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:          # old .m3u in the Windows code page
        text = raw.decode("cp1252", errors="replace")
    found, missing = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("file:///"):
            from urllib.parse import unquote
            line = unquote(line[8:])
        f = Path(line)
        if not f.is_absolute():
            f = p.parent / f
        (found if f.is_file() else missing).append(str(f))
    return found, missing


def write_m3u(path: str, tracks: list[str], durations: dict | None = None) -> None:
    durations = durations or {}
    lines = ["#EXTM3U"]
    for t in tracks:
        d = durations.get(t)
        lines.append(f"#EXTINF:{int(round(d)) if d else -1},{Path(t).stem}")
        lines.append(str(Path(t).resolve()))
    tmp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(path)
