"""Checks that need no music collection (for CI, and quick local runs).

    python tools/ci_check.py [--frozen dist/AutoDJ/AutoDJ.exe]

Synthesises two short four-to-the-floor tracks with a known tempo, downbeat and
bass entry (128 and 131 BPM), writes them as FLAC and as M4A (AAC, through PyAV)
and checks:
- decoding: FLAC through libsndfile, M4A through PyAV, same length
- analysis: tempo, beat phase, downbeat and where the bass comes in
- the engine: an offline mix of the two renders, with a bass swap, finite output
- with --frozen: the built app starts, analyses the M4A and closes (silent)
Everything is written to a temporary folder (AUTODJ_DATA), nothing is played.
Exit code 1 if anything fails.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="autodj-ci-"))
os.environ["AUTODJ_DATA"] = str(TMP / "data")      # before importing autodj
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

SR = 44100
FAILED = []


def check(name, ok, detail=""):
    print(("OK    " if ok else "FAIL  ") + name + (f"   ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILED.append(name)


def synth(bpm: float, bars: int, bass_from: int, bass_to: int, lead_s: float, seed: int):
    """Kick on every beat, hi-hat on the off-beats, a clap on 2 and 4, a
    bassline on the off-beat eighths from bar bass_from to bass_to. The first
    downbeat is at lead_s seconds."""
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm
    n = int((lead_s + bars * 4 * beat + 2.0) * SR)
    y = np.zeros(n)
    t = np.arange(int(0.35 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 * t + (120 - 45) * 0.03 * (1 - np.exp(-t / 0.03)))) * np.exp(-t / 0.12)
    kick[:40] *= np.linspace(0, 1, 40)
    hat = rng.standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / (0.01 * SR))
    hat = np.diff(hat, prepend=0) * 0.25
    clap = rng.standard_normal(int(0.12 * SR)) * np.exp(-np.arange(int(0.12 * SR)) / (0.03 * SR)) * 0.25
    tb = np.arange(int(beat / 2 * 0.9 * SR)) / SR
    notes = [55.0, 55.0, 65.4, 49.0]

    def add(sig, at):
        i = int(round(at * SR))
        y[i:i + len(sig)] += sig[:max(0, n - i)]

    for k in range(bars * 4):
        t0 = lead_s + k * beat
        bar = k // 4
        add(kick * 0.9, t0)
        add(hat, t0 + beat / 2)
        if k % 4 in (1, 3) and bar >= 8:
            add(clap, t0)
        if bass_from <= bar < bass_to:
            f = notes[(k // 4) % 4]
            b = (np.sin(2 * np.pi * f * tb) + 0.3 * np.sin(4 * np.pi * f * tb)) * 0.28
            add(b * np.minimum(1, tb / 0.01) * np.minimum(1, (tb[-1] - tb) / 0.01), t0 + beat / 2)
    y /= np.abs(y).max() * 1.12
    return np.stack([y, y], axis=1).astype(np.float32)


def write_m4a(path: Path, audio: np.ndarray):
    import av
    with av.open(str(path), "w") as out:
        st = out.add_stream("aac", rate=SR)
        st.codec_context.layout = "stereo"
        st.codec_context.bit_rate = 192000
        for i in range(0, len(audio), 1024):
            fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio[i:i + 1024].T), format="fltp",
                                            layout="stereo")
            fr.sample_rate = SR
            fr.pts = i                   # with timestamps the encoder delay is written to the file
            for p in st.encode(fr):
                out.mux(p)
        for p in st.encode(None):
            out.mux(p)


def main():
    from autodj.analyze import analyze_file
    from autodj.decode import decode

    tracks = {
        "a": dict(bpm=128.0, bars=96, bass_from=8, bass_to=96, lead_s=0.5, seed=1),
        "b": dict(bpm=131.0, bars=96, bass_from=8, bass_to=96, lead_s=0.25, seed=2),
    }
    files = {}
    for k, p in tracks.items():
        audio = synth(**p)
        f = TMP / f"track_{k}.flac"
        sf.write(f, audio, SR)
        files[k] = f
    write_m4a(TMP / "track_a.m4a", synth(**tracks["a"]))
    files["a_m4a"] = TMP / "track_a.m4a"

    # decoding
    d1, d2 = decode(str(files["a"]), sr=48000), decode(str(files["a_m4a"]), sr=48000)
    check("decode FLAC and M4A", abs(d1.duration - d2.duration) < 0.1,
          f"{d1.duration:.2f} s vs {d2.duration:.2f} s")

    # analysis
    for k in ("a", "b", "a_m4a"):
        p = tracks[k[0]]
        a = analyze_file(str(files[k]), png=False)
        beat = 60.0 / p["bpm"]
        phase = ((a["first_beat"] - p["lead_s"]) / beat + 0.5) % 1 - 0.5     # in beats
        down = (round((a["first_beat"] + a["downbeat_beat"] * a["beat_period"] - p["lead_s"]) / beat)) % 4
        bass_in = (a["markers"].get("bass_in") or {}).get("bar")
        check(f"{k}: tempo", abs(a["bpm"] - p["bpm"]) < 0.05, f"{a['bpm']:.3f} BPM")
        check(f"{k}: beat phase", abs(phase * beat) < 0.025, f"{phase * beat * 1000:+.0f} ms")
        check(f"{k}: downbeat", down == 0, f"off by {down} beats")
        check(f"{k}: bass in", bass_in is not None and abs(bass_in - p["bass_from"]) <= 1, f"bar {bass_in}")

    # the engine: offline mix
    from autodj.director import Director, run_offline
    log = []
    dj = Director([str(files["a"]), str(files["b"])], keylock="finer", mbc=True, log=log.append)
    out = TMP / "mix.flac"
    run_offline(dj, str(out), max_minutes=4)
    y, sr = sf.read(out)
    swap = any("bass swap" in m for m in log)
    check("offline mix renders", len(y) > sr * 60 and np.isfinite(y).all(),
          f"{len(y) / sr:.0f} s, peak {np.abs(y).max():.2f}")
    check("the mix has a bass swap", swap, next((m.strip() for m in log if "plan:" in m), "no plan"))
    dj.shutdown()

    if "--frozen" in sys.argv:
        exe = Path(sys.argv[sys.argv.index("--frozen") + 1]).resolve()
        cache = TMP / "data" / "cache"
        before = len(list(cache.glob("*.json")))
        m4a2 = TMP / "frozen.m4a"
        write_m4a(m4a2, synth(**{**tracks["a"], "seed": 7, "bars": 40}))
        p = subprocess.Popen([str(exe), "--silent", str(m4a2)])
        t0 = time.time()
        while time.time() - t0 < 180 and len(list(cache.glob("*.json"))) <= before:
            time.sleep(2)
        analysed = len(list(cache.glob("*.json"))) > before
        time.sleep(2)
        subprocess.run(["taskkill", "/PID", str(p.pid)], capture_output=True)
        try:
            p.wait(30)
            closed = True
        except subprocess.TimeoutExpired:
            p.kill()
            closed = False
        crash = (TMP / "data" / "autodj-crash.log")
        check("frozen app analyses an M4A", analysed, f"{time.time() - t0:.0f} s")
        check("frozen app closes", closed)
        check("no crash log", not crash.exists() or crash.stat().st_size == 0)

    print("\nALL OK" if not FAILED else f"\nFAILED: {', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
