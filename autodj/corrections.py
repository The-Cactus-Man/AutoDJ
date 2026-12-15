"""Manual corrections to the analysis, kept in corrections.json (see paths.py).

Key: the file name (without folder). Every field is optional:

  "bpm":             approximate tempo when the analysis chose wrongly (e.g. 106
                     instead of 160); the exact tempo is searched within ±3 %
  "beat_shift":      shift the beat grid by this many beats (e.g. 0.5 if the grid
                     sits on the offbeats; positive = later)
  "beat_at":         time of a beat, "m:ss.sss" or seconds: the phase is set so
                     that a beat lands exactly there (after the beat map; takes
                     precedence over beat_shift and the automatic phase)
  "downbeat":        time of any downbeat, "m:ss.s" or seconds
                     (absolute time, so the correction holds if the automation changes)
  "phrase_bars":     4, 8 or 16
  "phrase_starts":   ["m:ss.s", ...] bars where a phrase starts for sure (snapped
                     to the nearest bar); the phrase grid follows them and may
                     still re-phase elsewhere where the track does
  "phrase_offset_bars": older form: the main phrase starts on a bar with this
                     offset (mod the phrase length); used when phrase_starts is absent
  "bass_in", "bass_out", "mix_in", "mix_out":
                     time as "m:ss.s" or seconds; snapped to the nearest bar
  "fade_start":      "none" = the track has no fade-out (the analysis found
                     one that is not there; mix out is then found without it),
                     or a time = the fade-out starts at that bar (mix out and
                     bass out are moved to it at the latest)
  "beat_at_snap":    true = move beat_at to the nearest clear onset (±40 ms),
                     used when the point was set with a click in the app
  "note":            free text

Corrections are applied during analysis (grid and downbeat affect the
measurements) and stored in the result, so the cache is redone when they change.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import paths

CORRECTIONS_FILE = paths.CORRECTIONS_FILE


def load_all(path: Path = CORRECTIONS_FILE) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def for_file(audio_path: str, path: Path = CORRECTIONS_FILE) -> dict:
    return load_all(path).get(Path(audio_path).name, {})


def with_phrase_start(existing, t: float, window_s: float) -> list[str]:
    """phrase_starts with a new start at time t; earlier starts closer than
    window_s (less than a phrase) are replaced by it."""
    out = [v for v in (existing or []) if abs(parse_time(v) - t) >= window_s]
    return sorted(out + [fmt_time(t)], key=parse_time)


def parse_time(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    v = str(v).strip()
    if ":" in v:
        m, s = v.split(":", 1)
        return int(m) * 60 + float(s)
    return float(v)


def fmt_time(t: float) -> str:
    m, s = divmod(max(0.0, float(t)), 60)
    return f"{int(m)}:{s:06.3f}"


def update(audio_path: str, fields: dict, note: str | None = None,
           remove: tuple = (), path: Path = CORRECTIONS_FILE) -> dict:
    """Set (or remove) fields for a track and write the file. Values of None are
    removed. Returns the track's corrections afterwards. Written via a temp file."""
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    key = Path(audio_path).name
    entry = dict(data.get(key, {}))
    for k in remove:
        entry.pop(k, None)
    for k, v in fields.items():
        if v is None:
            entry.pop(k, None)
        else:
            entry[k] = v
    if note and note not in entry.get("note", ""):
        entry["note"] = (entry.get("note", "") + " " + note).strip()
    if any(k != "note" for k in entry):
        data[key] = entry
    else:
        data.pop(key, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return data.get(key, {})
