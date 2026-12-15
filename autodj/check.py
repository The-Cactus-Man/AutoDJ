"""Listening check: the track with a click track and marker signals, as FLAC.

    python -m autodj.check testmusik              (excerpts around the markers)
    python -m autodj.check track.flac --full      (the whole track)

Sounds:
  tick (soft, 1 kHz)       every beat
  tock (2 kHz)             downbeat
  double tock (2.5 kHz)    phrase start (every 4th, 8th or 16th bar)
  low "bong" (220 Hz)      bass_in / bass_out
  high beep (3.5 kHz)      mix_in / mix_out / fade_start
Excerpts: 8 bars before to 8 bars after each marker, separated by a short
silence and a tone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from . import paths
from .analyze import DEFAULT_CACHE, _collect, analyze_file
from .decode import decode

OUT_DIR = paths.CHECK_DIR
SR = 44100


def _tone(freq, dur, sr=SR, decay=30.0, amp=1.0):
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t) * np.exp(-decay * t)).astype(np.float32)


def _add(buf, sig, at):
    i = int(at * SR)
    if i >= len(buf) or i + len(sig) <= 0:
        return
    a = max(0, i); b = min(len(buf), i + len(sig))
    buf[a:b] += sig[a - i:b - i, None] if buf.ndim == 2 else sig[a - i:b - i]


def render_clicks(r: dict, n: int) -> np.ndarray:
    clicks = np.zeros(n, np.float32)
    P = r["beat_period"]; d = r["downbeat_beat"]; o = r["phrase_offset_bars"]
    phrase_set = set(r.get("phrase_starts") or [])
    tick = _tone(1000, 0.03, amp=0.15)
    tock = _tone(2000, 0.05, amp=0.30)
    phr = _tone(2500, 0.06, amp=0.40)
    bm = r.get("beat_map") or {}
    shift = round((r["first_beat"] - bm.get("grid_offset", 0.0)) / P)
    k = 0
    while True:
        t = r["first_beat"] + k * P
        if bm.get("beats"):                      # same beat times as the engine
            t += float(np.interp(k + shift, bm["beats"], bm["dev_s"]))
        if t * SR >= n:
            break
        if (k - d) % 4 == 0:
            bar = (k - d) // 4
            if bar in phrase_set or (not phrase_set and (bar - o) % r["phrase_bars"] == 0):
                _add(clicks, phr, t); _add(clicks, phr, t + 0.08)
            else:
                _add(clicks, tock, t)
        else:
            _add(clicks, tick, t)
        k += 1
    bong = _tone(220, 0.6, decay=5, amp=0.6) + _tone(440, 0.6, decay=8, amp=0.3)
    pip = _tone(3500, 0.15, decay=10, amp=0.35)
    for name, m in r["markers"].items():
        if not m:
            continue
        if name.startswith("bass"):
            _add(clicks, bong, m["time"])
        else:
            _add(clicks, pip, m["time"]); _add(clicks, pip, m["time"] + 0.2)
    return clicks


def make_check(path: str, full: bool = False, out_dir: Path = OUT_DIR) -> Path:
    r = analyze_file(path, DEFAULT_CACHE, png=True)
    dec = decode(path, sr=SR, channels=2)
    audio = dec.audio * 0.6
    clicks = render_clicks(r, len(audio))
    mix = audio + clicks[:, None]

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    if full:
        out = out_dir / f"{stem} [full].flac"
        sf.write(out, np.clip(mix, -1, 1), SR)
        return out

    bar = r["bar_seconds"]
    pieces = []
    gap = np.zeros((int(0.8 * SR), 2), np.float32)
    marks = [(n, m) for n, m in r["markers"].items() if m]
    marks += [(f"breakdown {i + 1}", b["start"]) for i, b in enumerate(r["breakdowns"])]
    marks.sort(key=lambda x: x[1]["time"])
    merged = []          # markers on the same bar become one excerpt
    for name, m in marks:
        if merged and merged[-1][1]["bar"] == m["bar"]:
            merged[-1] = (merged[-1][0] + " + " + name, merged[-1][1])
        else:
            merged.append((name, m))
    lines = []
    for name, m in merged:
        a = max(0.0, m["time"] - 8 * bar); b = min(len(mix) / SR, m["time"] + 8 * bar)
        pos = sum(len(p) for p in pieces) / SR + (m["time"] - a)
        lines.append(f"  {pos:6.1f}s in the file: {name:24s} bar {m['bar']:4d}  "
                     f"({int(m['time'] // 60)}:{m['time'] % 60:05.2f} in the track)")
        pieces.append(mix[int(a * SR):int(b * SR)])
        pieces.append(gap)
    out = out_dir / f"{stem} [markers].flac"
    sf.write(out, np.clip(np.concatenate(pieces), -1, 1), SR)
    (out_dir / f"{stem} [markers].txt").write_text(
        f"{Path(path).name}\n{r['bpm']} BPM, downbeat on beat {r['downbeat_beat']}, "
        f"phrases of {r['phrase_bars']} bars from bar {r['phrase_offset_bars']}\nEach excerpt: 8 bars before to 8 bars after the marker.\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description="Lyssningskontroll av analysen")
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--full", action="store_true", help="the whole track instead of excerpts")
    args = ap.parse_args(argv)
    for f in _collect(args.inputs):
        out = make_check(f, args.full)
        print(f"  {out}")


if __name__ == "__main__":
    main()
