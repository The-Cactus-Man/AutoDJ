"""Phase 1 test: play a hard-coded bass swap between two tracks, live or to a file.

    python -m autodj.play A.flac B.mp3                 (live via WASAPI)
    python -m autodj.play A.flac B.mp3 --out mix.flac  (offline render)

Playback starts `--lead` bars before B's start, so A is heard first.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .analyze import analyze_file
from .decode import decode
from .director import TARGET_LUFS
from .engine.core import Mixer, Track
from .engine.transition import plan_bass_swap

BLOCK = 4096        # 85 ms at 48 kHz: latency does not matter, stability does


def load_track(path: str, sr: int) -> Track:
    r = analyze_file(path, png=False)
    dec = decode(path, sr=sr, channels=2)
    gain = float(np.clip(TARGET_LUFS - r["loudness"]["lufs"], -9, 9))
    return Track(name=Path(path).name, audio=dec.audio, sr=sr, bpm=r["bpm"],
                 first_beat=r["first_beat"], beat_period=r["beat_period"],
                 downbeat_beat=r["downbeat_beat"], analysis=r, gain_db=gain)


def setup(a_path, b_path, sr, lead_bars, tail_bars, keylock="off"):
    A = load_track(a_path, sr)
    B = load_track(b_path, sr)
    mx = Mixer(sr, bpm=A.bpm, keylock=keylock)
    plan = plan_bass_swap(mx, A, B)
    start = plan.b_start_beat - 4 * lead_bars
    mx.clock.beat = start
    end = plan.a_stop_beat + 4 * tail_bars
    return A, B, mx, plan, start, end


def describe(A, B, plan):
    bpmA, bpmB = A.bpm, B.bpm
    print(f"A: {A.name}  {bpmA:.2f} BPM  gain {A.gain_db:+.1f} dB")
    print(f"B: {B.name}  {bpmB:.2f} BPM  gain {B.gain_db:+.1f} dB  "
          f"(played at {bpmA:.2f} during the overlap, {100 * (bpmA / bpmB - 1):+.1f} %)")
    print(f"Bass swap: A bar {plan.a_bar} (bass_out) = B bar {plan.b_bar}; "
          f"B starts at bar {plan.b_start_bar}, overlap {plan.overlap_bars} bars")


def render_offline(mx, start, end, path):
    warm_up(mx.sr)
    chunks = []
    t0 = time.perf_counter()
    worst = 0.0
    while mx.clock.beat < end:
        t = time.perf_counter()
        chunks.append(mx.render(BLOCK))
        worst = max(worst, time.perf_counter() - t)
    audio = np.concatenate(chunks)
    import soundfile as sf
    sf.write(path, audio, mx.sr)
    dur = len(audio) / mx.sr
    print(f"Wrote {path}: {dur:.1f} s of audio in {time.perf_counter() - t0:.1f} s; "
          f"worst block {worst * 1000:.1f} ms of {BLOCK / mx.sr * 1000:.1f} ms; "
          f"limiter lowest gain {20 * np.log10(mx.limiter.min_gain):.1f} dB")


def warm_up(sr):
    """Run the engine's DSP functions once before the audio stream starts, so the
    first callback does not pay for imports and start-up."""
    from .engine.dsp import cubic_read, _release
    src = np.zeros((64, 2), np.float32); out = np.zeros((8, 2))
    cubic_read(src, np.linspace(2, 10, 8), out)
    _release(np.ones(8), 1.0, 0.1)


AHEAD_BLOCKS = 24   # pre-rendering: about 2 s at 4096/48 kHz


def play_live(mx, start, end, plan, silent=False):
    """Play live. A separate thread renders up to AHEAD_BLOCKS blocks ahead;
    the audio callback only copies finished blocks. Playback then tolerates the
    odd heavy block (keylock "finer" takes up to ~70 ms of 85)."""
    import queue
    import sounddevice as sd
    warm_up(mx.sr)
    wasapi = [i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"]]
    device = sd.query_hostapis(wasapi[0])["default_output_device"] if wasapi else None
    done = threading.Event()
    stop = threading.Event()
    q: queue.Queue = queue.Queue(maxsize=AHEAD_BLOCKS)
    stats = {"worst": 0.0, "under": 0, "empty": 0, "err": None}
    gain = 0.0 if silent else 1.0

    def producer():
        try:
            while not stop.is_set():
                if mx.clock.beat >= end:
                    q.put(None)
                    return
                t = time.perf_counter()
                blk = (mx.render(BLOCK) * gain).astype(np.float32)
                stats["worst"] = max(stats["worst"], time.perf_counter() - t)
                while not stop.is_set():
                    try:
                        q.put(blk, timeout=0.2)
                        break
                    except queue.Full:
                        pass
        except Exception as e:  # noqa: BLE001
            stats["err"] = e
            q.put(None)

    def cb(outdata, frames, time_info, status):
        if status.output_underflow:
            stats["under"] += 1
        try:
            blk = q.get_nowait()
        except queue.Empty:
            outdata[:] = 0              # rendering did not keep up: silence, counted
            stats["empty"] += 1
            return
        if blk is None:
            outdata[:] = 0
            raise sd.CallbackStop
        outdata[:] = blk

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    while q.qsize() < AHEAD_BLOCKS and th.is_alive():   # fill the buffer first
        time.sleep(0.05)
    with sd.OutputStream(samplerate=mx.sr, blocksize=BLOCK, channels=2, dtype="float32",
                         device=device, latency="high", callback=cb,
                         finished_callback=done.set):
        try:
            while not done.wait(1.0):
                # the clock is a buffer ahead of what is heard
                b = mx.clock.beat - q.qsize() * BLOCK / mx.sr * mx.clock.bpm / 60
                rel = (b - plan.swap_beat) / 4
                print(f"\r  bar {rel:+6.1f} rel. swap  {mx.clock.bpm:7.2f} BPM  "
                      f"buffer {q.qsize():2d}/{AHEAD_BLOCKS}  "
                      f"block max {stats['worst'] * 1000:5.1f} ms  "
                      f"empty {stats['empty']}  dropouts {stats['under']}",
                      end="", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
    if stats["err"]:
        print("\nERROR in rendering:", repr(stats["err"]), file=sys.stderr)
    print(f"\nDone. Worst block {stats['worst'] * 1000:.1f} ms of "
          f"{BLOCK / mx.sr * 1000:.1f} ms, buffer empty {stats['empty']} times, "
          f"audio dropouts: {stats['under']}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description="Hard-coded bass swap between two tracks (test tool)")
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--out", help="render to a file instead of playing")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--lead", type=int, default=8, help="bars of A alone before B starts")
    ap.add_argument("--tail", type=int, default=8, help="bars of B alone after A ends")
    ap.add_argument("--keylock", choices=["off", "faster", "finer"], default="finer",
                    help="tempo change without pitch change (Rubber Band); off = resampling")
    ap.add_argument("--silent", action="store_true",
                    help="run the audio stream live but send silence (stability test)")
    args = ap.parse_args(argv)
    A, B, mx, plan, start, end = setup(args.a, args.b, args.sr, args.lead, args.tail,
                                       args.keylock)
    describe(A, B, plan)
    print(f"Tempo: {'keylock (' + args.keylock + ')' if args.keylock != 'off' else 'resampling'}")
    if args.out:
        render_offline(mx, start, end, args.out)
    else:
        play_live(mx, start, end, plan, silent=args.silent)


if __name__ == "__main__":
    main()
