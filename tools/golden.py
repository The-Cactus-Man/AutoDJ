"""Golden reference, so dependencies can be swapped without anything changing
unnoticed.

    .venv\\Scripts\\python tools\\golden.py save    [analysis|engine|all]
    .venv\\Scripts\\python tools\\golden.py compare [analysis|engine|all]

analysis: analyses every track in testmusik/ afresh (own cache under
          tools/golden/, does not touch the app's cache) and saves the result.
          compare analyses again and shows the differences: BPM, beat grid
          (largest time error over the whole track), downbeat, phrases,
          markers, key, LUFS.
engine:   renders two short mixes offline (keylock off and finer, compressor
          on, "mix now" so a transition is heard) to float32 and compares them.

Runs at low priority, so the app can play at the same time without dropouts.
Nothing under tools/golden/ is checked in (music and private paths).
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GOLD = ROOT / "tools" / "golden"
MUSIC = ROOT / "testmusik"

import numpy as np  # noqa: E402

ENGINE_CASES = {
    "off": dict(keylock="off", tracks=["*Lisa*", "*Moon*"]),
    "finer": dict(keylock="finer", tracks=["*Lisa*", "*Moon*"]),
}
ENGINE_SECONDS = 100


def low_priority():
    if sys.platform == "win32":
        import ctypes
        BELOW_NORMAL = 0x4000           # child processes inherit the class
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL)


# ------------------------------------------------------------------ analysis
def _analyze(args):
    path, cache = args
    from autodj.analyze import analyze_file
    return path, analyze_file(path, cache=Path(cache), force=True, png=False)


def run_analysis(tag: str) -> dict:
    from autodj.director import expand
    paths = expand([str(MUSIC)])
    cache = GOLD / f"cache_{tag}"
    shutil.rmtree(cache, ignore_errors=True)
    t0 = time.time()
    out = {}
    with ProcessPoolExecutor(3) as ex:
        for i, (p, a) in enumerate(ex.map(_analyze, [(p, str(cache)) for p in paths])):
            out[Path(p).name] = a
            print(f"\r  analysed {i + 1}/{len(paths)}", end="", flush=True)
    print(f"  ({time.time() - t0:.0f} s)")
    shutil.rmtree(cache, ignore_errors=True)
    return out


def beat_times(a: dict, n: int) -> np.ndarray:
    """Beat times (s) for the first n beats, as the engine computes them."""
    k = np.arange(n, dtype=float)
    t = a["first_beat"] + k * a["beat_period"]
    bm = a.get("beat_map")
    if bm and bm["beats"]:
        shift = round((a["first_beat"] - bm["grid_offset"]) / a["beat_period"])
        t = t + np.interp(k + shift, bm["beats"], bm["dev_s"])
    return t


def compare_analysis(ref: dict, new: dict) -> int:
    bad = 0
    names = sorted(set(ref) | set(new))
    for name in names:
        r, n = ref.get(name), new.get(name)
        if r is None or n is None:
            print(f"  {name[:44]:44s}  {'NEW' if r is None else 'MISSING'}")
            bad += 1
            continue
        diffs = []
        if r.get("corrections") != n.get("corrections"):
            diffs.append("corrections changed")
        if abs(r["bpm"] - n["bpm"]) > 1e-3:
            diffs.append(f"bpm {r['bpm']:.3f}→{n['bpm']:.3f}")
        nb = int(min(r["duration"], n["duration"]) / r["beat_period"]) - 1
        if nb > 0:
            # compare which beat lands closest to the same time (the downbeat may have moved)
            tr, tn = beat_times(r, nb), beat_times(n, nb)
            err = np.max(np.abs(tr - tn)) * 1000
            if err > 1.0:
                diffs.append(f"grid {err:.1f} ms")
        if r["downbeat_beat"] != n["downbeat_beat"]:
            diffs.append(f"downbeat {r['downbeat_beat']}→{n['downbeat_beat']}")
        if (r["phrase_bars"], r["phrase_offset_bars"]) != (n["phrase_bars"], n["phrase_offset_bars"]):
            diffs.append(f"phrase {r['phrase_bars']}/{r['phrase_offset_bars']}→"
                         f"{n['phrase_bars']}/{n['phrase_offset_bars']}")
        for m in sorted(set(r["markers"]) | set(n["markers"])):
            br = (r["markers"].get(m) or {}).get("bar")
            bn = (n["markers"].get(m) or {}).get("bar")
            if br != bn:
                diffs.append(f"{m} {br}→{bn}")
        kr, kn = (r.get("key") or {}).get("camelot"), (n.get("key") or {}).get("camelot")
        if kr != kn:
            diffs.append(f"key {kr}→{kn}")
        dl = abs(r["loudness"]["lufs"] - n["loudness"]["lufs"])
        if dl > 0.05:
            diffs.append(f"lufs {r['loudness']['lufs']:.2f}→{n['loudness']['lufs']:.2f}")
        if r.get("rhythm_in") != n.get("rhythm_in"):
            diffs.append(f"rhythm_in {r.get('rhythm_in')}→{n.get('rhythm_in')}")
        if diffs:
            bad += 1
            print(f"  {name[:44]:44s}  " + ", ".join(diffs))
    print(f"analysis: {len(names) - bad}/{len(names)} identical within tolerance")
    return bad


# ------------------------------------------------------------------ engine
def render_case(name: str) -> np.ndarray:
    import glob
    from autodj.director import BLOCK, Director
    from autodj.play import warm_up
    c = ENGINE_CASES[name]
    paths = [glob.glob(str(MUSIC / g))[0] for g in c["tracks"]]
    dj = Director(paths, keylock=c["keylock"], mbc=True, log=lambda m: None)
    try:
        warm_up(dj.sr)
        dj.immediate = True
        dj.start_first()
        dj.key("m")                               # mix now: the transition comes early
        n = int(ENGINE_SECONDS * dj.sr / BLOCK)
        out = np.empty((n * BLOCK, 2), np.float32)
        for i in range(n):
            dj.tick(sync=True)
            out[i * BLOCK:(i + 1) * BLOCK] = dj.mx.render(BLOCK)
        return out
    finally:
        dj.shutdown(wait=True)


def db(x):
    return 20 * np.log10(max(float(x), 1e-12))


def compare_engine(name: str, ref: np.ndarray, new: np.ndarray) -> bool:
    n = min(len(ref), len(new))
    d = ref[:n] - new[:n]
    peak = np.max(np.abs(d))
    rms_ref = np.sqrt(np.mean(ref[:n] ** 2))
    rms_d = np.sqrt(np.mean(d ** 2))
    ok = peak == 0 or db(rms_d) - db(rms_ref) < -60
    print(f"  engine {name:6s}: max diff {peak:.2e} ({db(peak):.0f} dBFS), "
          f"diff/signal {db(rms_d) - db(rms_ref):.0f} dB  {'OK' if ok else 'DIFFERS'}")
    return ok


# ------------------------------------------------------------------ main
def main():
    low_priority()
    sys.stdout.reconfigure(encoding="utf-8")
    mode = sys.argv[1] if len(sys.argv) > 1 else "compare"
    what = sys.argv[2] if len(sys.argv) > 2 else "all"
    GOLD.mkdir(parents=True, exist_ok=True)
    rc = 0
    if what in ("analysis", "all"):
        print("analysis …")
        res = run_analysis(mode)
        f = GOLD / "analysis.json"
        if mode == "save":
            f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            print(f"  saved {len(res)} tracks to {f}")
        else:
            rc |= compare_analysis(json.loads(f.read_text(encoding="utf-8")), res) > 0
    if what in ("engine", "all"):
        for name in ENGINE_CASES:
            print(f"engine {name} …")
            t0 = time.time()
            out = render_case(name)
            f = GOLD / f"engine_{name}.npy"
            if mode == "save":
                np.save(f, out)
                import soundfile as sf
                sf.write(GOLD / f"engine_{name}.flac", out, 48000, subtype="PCM_24")
                print(f"  saved {len(out) / 48000:.0f} s ({time.time() - t0:.0f} s)")
            else:
                import soundfile as sf
                sf.write(GOLD / f"engine_{name}_new.flac", out, 48000, subtype="PCM_24")
                rc |= not compare_engine(name, np.load(f), out)
    sys.exit(rc)


if __name__ == "__main__":
    main()
