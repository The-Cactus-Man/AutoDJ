"""Measure the phrase analysis against the hand corrections.

  python tools/phrase_eval.py build [--corrections FILE ...]
  python tools/phrase_eval.py report

build: analyses every corrected track once (corrections to the grid, tempo and
downbeat applied) and keeps the per-beat features in tools/out/phrase_data/, so
phrase rules can be tried on all tracks in seconds. Reads the music only:
nothing is written to corrections.json or the analysis cache (a temporary data
folder is used).

report: runs the phrase rule on the stored tracks and compares with
- phrase corrections (phrase_bars, phrase_offset_bars): the truth where given;
- corrected bass in / bass out: the bass swap should sit on a phrase start
  there, so they show where the phrases really are.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tools" / "out" / "phrase_data"
CACHES = [ROOT / "cache", Path(os.path.expandvars(r"%LOCALAPPDATA%\AutoDJ\cache"))]
CORRECTION_FILES = [ROOT / "corrections.json",
                    Path(os.path.expandvars(r"%APPDATA%\AutoDJ\corrections.json"))]


def _merged(files) -> dict:
    out = {}
    for f in files:
        f = Path(f)
        if f.exists():
            for k, v in json.loads(f.read_text(encoding="utf-8")).items():
                if not k.startswith("_"):
                    out[k] = {**out.get(k, {}), **v}
    return out


def _paths_by_name() -> dict:
    """File name -> full path, from the analysis caches' "file" field."""
    out = {}
    for d in CACHES:
        for f in d.glob("*.json"):
            try:
                a = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(a, dict) and a.get("file") and os.path.exists(a["file"]):
                out[Path(a["file"]).name] = a["file"]
    for f in OUT.glob("*.pkl"):                 # tracks measured before
        p = pickle.loads(f.read_bytes())["file"]
        if os.path.exists(p):
            out.setdefault(Path(p).name, p)
    return out


def build(files):
    corr = _merged(files)
    tmp = Path(tempfile.mkdtemp(prefix="phrase_eval_"))
    (tmp / "corrections.json").write_text(json.dumps(corr, ensure_ascii=False), encoding="utf-8")
    os.environ["AUTODJ_DATA"] = str(tmp)        # before autodj is imported
    sys.path.insert(0, str(ROOT))
    from autodj import analyze, paths
    assert paths.DATA_DIR == tmp, paths.DATA_DIR
    OUT.mkdir(parents=True, exist_ok=True)
    where = _paths_by_name()
    todo = [(n, where.get(n)) for n in corr]
    missing = [n for n, p in todo if not p]
    print(f"{len(corr)} corrected tracks, {len(missing)} without a known file", flush=True)
    for i, (name, path) in enumerate(todo, 1):
        if not path:
            continue
        digest = analyze.file_hash(path)
        dst = OUT / f"{digest}.pkl"
        c = corr[name]
        if dst.exists() and pickle.loads(dst.read_bytes())["corrections"] == c:
            continue
        r = analyze.analyze_file(path, cache=tmp / "cache", force=True, png=False,
                                 keep=True, save=False)
        memo = analyze._MEMO
        (_, _, _, y, sr, duration, env, low_env, ofps, _, _) = memo["file"][()]
        grid, _, _, _, bf = next(iter(memo["beat"].values()))
        dst.write_bytes(pickle.dumps({
            "name": name, "file": path, "corrections": c, "result": r, "bf": bf,
            "env": env, "ofps": ofps, "bar_seconds": 4 * grid.period, "duration": duration,
            "start_beat": r.get("starts_on_kick_beat"),
        }))
        print(f"{i:3d}/{len(todo)}  {name[:60]}", flush=True)
    print("done", flush=True)


# ---------------------------------------------------------------- report

def load():
    return [pickle.loads(f.read_bytes()) for f in sorted(OUT.glob("*.pkl"))]


def _auto(t):
    """The analysis's own phrase result and bar weights (downbeat as analysed or corrected)."""
    if "_auto" not in t:
        from autodj import structure as stm
        bf, c = t["bf"], t["corrections"]
        d = t["result"]["downbeat_beat"]
        res = stm.downbeat_and_phrase(bf, force_downbeat=d) if "downbeat" in c else \
            stm.downbeat_and_phrase(bf, start_beat=t["start_beat"])
        t["_auto"] = res
    return t["_auto"]


def current_rule(t):
    """The analysis as it is: one phrase length and offset for the whole track."""
    _, o, L, _, _, w = _auto(t)
    nb = len(w)
    return L, [b for b in range(nb + 1) if (b - o) % L == 0]


def viterbi_rule(L=16, reset=1.0, off=0.15, half=0.5, quarter=0.2):
    """Phrase grid that may re-phase: the phase counts up one per bar; a bar
    with a strong change scores on a phrase start (less on the half/quarter),
    off the grid it costs `off`; jumping to a new phrase start costs `reset`
    (in units of the track's strong changes)."""
    import numpy as np

    def rule(t):
        w = np.asarray(_auto(t)[5], float)
        nb = len(w)
        if nb == 0:
            return L, [0]
        w = w / (np.percentile(w[w > 0], 90) if (w > 0).any() else 1.0)
        gain = np.full(L, -off)
        gain[0] = 1.0
        for p in range(0, L, 4):
            if p:
                gain[p] = quarter
        if L >= 8:
            gain[L // 2] = half
        score = gain[np.arange(L)] * w[0]           # any starting phase (odd intros)
        back = np.zeros((nb, L), int)
        for b in range(1, nb):
            stay = np.roll(score, 1)                # phase p-1 -> p
            arg_stay = (np.arange(L) - 1) % L
            new = score.max() - reset               # jump to a phrase start
            s = stay.copy()
            back[b] = arg_stay
            if new > s[0]:
                s[0] = new
                back[b, 0] = int(score.argmax())
            score = s + gain * w[b]
        p = int(score.argmax())
        phases = [0] * nb
        for b in range(nb - 1, -1, -1):
            phases[b] = p
            p = back[b, p]
        return L, [b for b in range(nb) if phases[b] == 0] + \
            ([nb] if (phases[-1] + 1) % L == 0 else [])
    return rule


def _nearest(starts, b):
    """Signed distance (bars) from bar b to the nearest phrase start."""
    return min((s - b for s in starts), key=abs) if starts else 99


def evaluate(rule, tracks):
    """Scores of a rule. bass in/out: a hit when a phrase start of at least 8 bars
    is at the corrected bar. phrase: the corrected offset (where the main phrase
    starts) agrees with the phrase starts in the first half of the track."""
    out = {"phrase": [0, 0], "bass_in": Counter(), "bass_out": Counter(), "len": Counter(),
           "rows": [], "resets": 0, "n": len(tracks)}
    for t in tracks:
        L, starts = rule(t)
        out["len"][L] += 1
        # re-phasings: a phrase start that is not L bars after the previous one
        out["resets"] += sum(1 for a, b in zip(starts, starts[1:]) if b - a != L)
        # a 4-bar grid is not good enough for a swap: only every 2nd start counts
        if L < 8:
            starts = starts[::8 // L] if starts else starts
        c, mk = t["corrections"], t["result"]["markers"]
        nb = len(t["result"]["bars"]["start"])
        line = []
        if "phrase_offset_bars" in c:
            tL = int(c.get("phrase_bars", t["result"]["phrase_bars"]))
            to = int(c["phrase_offset_bars"]) % tL
            first = [s for s in starts if s < nb / 2]
            m = min(tL, 8)
            ok = bool(first) and sum((s - to) % m == 0 for s in first) >= len(first) / 2
            out["phrase"][0] += ok
            out["phrase"][1] += 1
            line.append(f"phrase {'ok' if ok else 'WRONG'} ({tL}/{to})")
        for name in ("bass_in", "bass_out"):
            if name in c and mk.get(name):
                dd = _nearest(starts, mk[name]["bar"])
                out[name][max(-4, min(4, dd))] += 1
                line.append(f"{name} {mk[name]['bar']} ({dd:+d})")
        out["rows"].append((t["name"], line))
    return out


def summary(res) -> str:
    def hits(cnt):
        n = sum(cnt.values())
        return f"{cnt[0]}/{n} (±1: {cnt[0] + cnt[1] + cnt[-1]})"
    return (f"phrase {res['phrase'][0]}/{res['phrase'][1]}   bass_in {hits(res['bass_in'])}   "
            f"bass_out {hits(res['bass_out'])}   re-phasings/track {res['resets'] / max(res['n'], 1):.1f}   "
            f"lengths {dict(sorted(res['len'].items()))}")


def app_rule(t):
    """The phrase grid as the app computes it (analyze.py): phrase_grid on the stored
    change per bar, older phrase corrections turned into an anchor."""
    from autodj import structure as stm
    c = t["corrections"]
    change = t["result"]["bars"]["change"]
    L = int(c.get("phrase_bars", stm.PHRASE_BARS))
    anchors = []
    if "phrase_offset_bars" in c:
        m = int(c.get("phrase_bars", _auto(t)[2]))
        o = int(c["phrase_offset_bars"]) % m
        cand = [b for b in range(o, max(o + 1, len(change) // 2), m) if b < len(change)]
        if cand:
            anchors = [max(cand, key=lambda b: (change[b], -b))]
    r = t["result"]
    start = min((r["markers"].get("mix_in") or {}).get("bar", 0), r.get("rhythm_in", 0))
    return L, stm.phrase_grid(change, L, anchors, start=start)


def report(verbose=False):
    sys.path.insert(0, str(ROOT))
    tracks = load()
    print(f"tracks: {len(tracks)}")
    rules = {"current": current_rule, "app (phrase_grid)": app_rule}
    for L in (8, 16):
        for reset in (0.5, 1.0, 2.0, 1e9):
            rules[f"viterbi L{L} reset {reset:g}"] = viterbi_rule(L=L, reset=reset)
    for name, rule in rules.items():
        res = evaluate(rule, tracks)
        print(f"{name:26} {summary(res)}")
        if verbose:
            for n, line in res["rows"]:
                if line:
                    print(f"    {n[:55]:55}  " + "; ".join(line))


# Tracks Cactus called hopeless (no structure to measure against)
IGNORE = ("Insomniak", "Plastic Dreams")


def auto_markers(t, find=None):
    """The markers as the analysis finds them without marker corrections (grid,
    downbeat and phrase corrections still apply). find: a replacement for
    structure.find_markers, to try rules."""
    from autodj import corrections as C, structure as stm
    c, r, bf = t["corrections"], t["result"], t["bf"]
    bars = stm.bars_from_beats(bf, r["downbeat_beat"])
    bars["sync"] = stm.bar_sync(t["env"], t["ofps"], bf.times, bars["beat_index"])
    L, starts = app_rule(t)
    fade = c.get("fade_start")
    force = None
    if fade not in (None, "none"):
        st = np.asarray(bars["start"], float)
        force = int(np.argmin(np.abs(st - C.parse_time(fade))))
    mk = (find or stm.find_markers)(bars, starts, L, t["bar_seconds"], t["duration"],
                                    no_fade=fade == "none", force_fade=force)
    return mk, bars


def markers_report(find=None, verbose=False):
    """Analysis bass in / bass out against the corrected ones (bars, analysis - hand)."""
    sys.path.insert(0, str(ROOT))
    out = {}
    for t in load():
        if any(x in t["name"] for x in IGNORE):
            continue
        mk, _ = auto_markers(t, find)
        for name in ("bass_in", "bass_out"):
            if name in t["corrections"] and t["result"]["markers"].get(name):
                truth = t["result"]["markers"][name]["bar"]
                got = (mk["markers"].get(name) or {}).get("bar")
                out.setdefault(name, []).append((t["name"], truth, got))
    for name, rows in out.items():
        d = [g - tr for _, tr, g in rows if g is not None]
        exact = sum(1 for x in d if x == 0)
        near = sum(1 for x in d if abs(x) <= 1)
        none = sum(1 for _, _, g in rows if g is None)
        print(f"{name}: {len(rows)} corrected; analysis exact {exact}, within 1 bar {near}, "
              f"missing {none}; too early {sum(1 for x in d if x < -1)}, too late {sum(1 for x in d if x > 1)}")
        if verbose:
            for n, tr, g in sorted(rows, key=lambda r: (r[2] or 0) - r[1]):
                if g != tr:
                    print(f"    {n[:50]:50} hand {tr:4d}  analysis {g if g is not None else '-':>4}  "
                          + (f"({g - tr:+d})" if g is not None else ""))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--corrections", nargs="*", default=CORRECTION_FILES)
    r = sub.add_parser("report")
    r.add_argument("-v", "--verbose", action="store_true")
    m = sub.add_parser("markers")
    m.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.corrections)
    elif a.cmd == "markers":
        markers_report(verbose=a.verbose)
    else:
        report(verbose=a.verbose)


if __name__ == "__main__":
    main()
