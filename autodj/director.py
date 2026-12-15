"""Director: plays a queue of tracks and does the mixing itself.

    python -m autodj.director track1.flac track2.mp3 ...  (or a folder; live)
    python -m autodj.director testmusik --out queue.flac  (offline to a file)

Tracks play in list order. The analysis is pre-scanned in a separate process,
and the next track is decoded while the current one plays. The transition is
planned as soon as the next track is loaded: a bass swap at A's bass_out with
stepped levels, or a cut on a phrase if the tempos are too far apart.

Keys (live):
    m  mix now (at the next phrase)   f  extend (+16 bars)
    s  skip the next track            p  automix on/off
    c  multiband compressor on/off    q  quit
"""

from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .analyze import AUDIO_EXT, analyze_file, prime
from .decode import decode
from .engine.core import Mixer, Track
from .engine.dsp import MultibandCompressor
from .engine.transition import cancel_plan, plan_transition

TARGET_LUFS = -14.0     # 1 dB below the old −13: headroom for the limiter (2026-12-14)
BLOCK = 4096            # 85 ms at 48 kHz
AHEAD_BLOCKS = 24       # live pre-rendering: about 2 s


def expand(inputs) -> list[str]:
    """Files, folders (the audio files in the folder, sorted) and playlists (.m3u/.m3u8)."""
    from .playlist import PLAYLIST_EXT, read_m3u
    out = []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            out += sorted(str(f) for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT)
        elif p.suffix.lower() in PLAYLIST_EXT:
            out += read_m3u(str(p))[0]
        else:
            out.append(str(p))
    return out


def make_track(path: str, analysis: dict, sr: int) -> Track:
    dec = decode(path, sr=sr, channels=2)
    gain = float(np.clip(TARGET_LUFS - analysis["loudness"]["lufs"], -9, 9))
    return Track(name=Path(path).name, audio=dec.audio, sr=sr, bpm=analysis["bpm"],
                 first_beat=analysis["first_beat"], beat_period=analysis["beat_period"],
                 downbeat_beat=analysis["downbeat_beat"], analysis=analysis, gain_db=gain,
                 path=str(path))


def short(name: str, n: int = 38) -> str:
    s = Path(name).stem
    return s if len(s) <= n else s[:n - 1] + "…"


class Director:
    def __init__(self, paths, sr=48000, keylock="finer", mbc=False, log=print):
        self.paths = list(paths)
        # original order (when the track was added), to be able to restore the sorting
        self.seq = list(range(len(self.paths)))
        self._seq_next = len(self.paths)
        self.sr = sr
        self.mx = Mixer(sr, bpm=120.0, keylock=keylock)
        self.mbc = MultibandCompressor(sr)
        self.mx.mbc = self.mbc if mbc else None
        self.log = log
        self.pool = ProcessPoolExecutor(max_workers=1)
        # pre-scan of the whole queue, one track at a time
        self.futures = {p: self.pool.submit(analyze_file, p, png=False)
                        for p in dict.fromkeys(self.paths)}
        self.cur_idx = -1          # index in paths of the playing track
        self.cur_deck = None       # "A" or "B"
        self.next_idx = 0          # next track to load
        self.next_track = None     # (idx, Track) once loaded
        self.loading = None        # idx being loaded
        self.plan = None
        self.plan_busy = False     # a planning command is waiting for the render thread
        self.auto = True
        self.mode = "auto"         # "auto" or "now" for the next plan
        self.extra = 0             # extension in bars
        self.done = False
        self.lock = threading.Lock()
        self.load_errors = []
        self.immediate = False     # True offline (no render thread)
        self.gen = 0               # bumped when the next track is released (the queue changes)
        self.reanalysis = {}       # path -> future (correction set in the app)
        self.repool = None         # own process for re-analysis, so it does not queue behind the pre-scan

    # ------------------------------------------------------------ loading
    def _load(self, idx):
        path = self.paths[idx]
        try:
            a = self.futures[path].result()
            tr = make_track(path, a, self.sr)
        except Exception as e:  # noqa: BLE001
            self.log(f"! could not read {short(path)}: {e!r} – skipping")
            with self.lock:
                self.load_errors.append(path)
                if self.loading == idx:
                    self.loading = None
                    self.next_idx = idx + 1
            return
        with self.lock:
            # not skipped or moved in the meantime
            if self.loading == idx and idx < len(self.paths) and self.paths[idx] == path:
                self.next_track = (idx, tr)
                self.loading = None

    def ensure_loading(self, sync=False):
        with self.lock:
            if self.next_track or self.loading is not None or self.next_idx >= len(self.paths):
                return
            self.loading = idx = self.next_idx
        if sync:
            self._load(idx)
        else:
            threading.Thread(target=self._load, args=(idx,), daemon=True).start()

    # ------------------------------------------------------------ commands
    def _cmd(self, fn):
        """Run fn(mixer) in the render thread, between two blocks. Offline there
        is no render thread of its own: then fn runs directly (also between blocks)."""
        if self.immediate:
            fn(self.mx)
        else:
            self.mx.commands.append(fn)

    def start_first(self):
        """Put the first track on deck A (before the audio stream)."""
        while self.next_track is None:
            self.ensure_loading(sync=True)
            if self.next_idx >= len(self.paths) and self.next_track is None:
                raise SystemExit("No playable tracks.")
        idx, tr = self.next_track
        self._before_start = (self.cur_idx, self.cur_deck)
        self.next_track = None
        self.next_idx = idx + 1
        d = self.mx.decks["A"]
        d.load(tr, master_beat=0.0, track_beat=0.0)
        self.mx.clock.bpm = tr.bpm
        self.mx.clock.beat = 0.0
        self.cur_idx, self.cur_deck = idx, "A"
        self.log(f"▶ {tr.name}  ({tr.bpm:.2f} BPM)")

    def undo_start(self):
        """Playback could not start (e.g. no sound device): put the first track
        back as the next one, still loaded, as if start_first had not run."""
        d = self.mx.decks[self.cur_deck]
        tr = d.track
        if tr is None or getattr(self, "_before_start", None) is None:
            return
        idx = self.cur_idx
        self.mx.clear_deck(self.cur_deck)
        d.unload()
        self.cur_idx, self.cur_deck = self._before_start
        self._before_start = None
        self.next_track = (idx, tr)
        self.next_idx = idx

    def other(self, deck):
        return "B" if deck == "A" else "A"

    def request_plan(self):
        if self.plan or self.plan_busy or not self.next_track or not self.auto and self.mode != "now":
            return
        idx, tr = self.next_track
        mode, extra = self.mode, self.extra
        out, inn = self.cur_deck, self.other(self.cur_deck)
        self.plan_busy = True
        gen = self.gen

        def cmd(m):
            try:
                if gen != self.gen:          # the queue changed while the command waited
                    return
                dA = m.decks[out]
                now = m.clock.beat
                if dA.track is None or dA.finished(now + 4):
                    p = self._start_fresh(m, inn, tr, now)
                else:
                    p = plan_transition(m, out, inn, tr, now=now, mode=mode, extra_bars=extra)
                self.plan = (idx, p)
                self._describe(p, tr)
            except Exception as e:  # noqa: BLE001
                self.log(f"! planning failed: {e!r}")
            finally:
                self.plan_busy = False
        self._cmd(cmd)

    def _start_fresh(self, m, inn, tr, now):
        """A has gone quiet (paused or ended): start B on the next downbeat."""
        from .engine.transition import TransitionPlan
        S = math.ceil(now) + 4.0
        d = m.decks[inn]
        m.clear_deck(inn)
        d.load(tr, master_beat=S, track_beat=tr.bar_beat(0))
        d.start_master = S
        m.at(S - 1e-6, lambda mm: mm.clock.ramp_to(tr.bpm, S, 1e-6))
        return TransitionPlan("start", self.cur_deck, inn, S, S, S, 0, 0, 0, 0, 1.0, 0.0, tr.bpm)

    def _describe(self, p, tr):
        m = self.mx
        bars_left = (p.swap_beat - m.clock.beat) / 4
        if p.kind == "swap":
            extra = f", ×{p.ratio:g}" if p.ratio != 1 else ""
            self.log(f"  plan: bass swap to {short(tr.name)} in {bars_left:.0f} bars "
                     f"(A bar {p.a_bar} = B bar {p.b_bar}, overlap {p.overlap_bars} bars, "
                     f"B {p.stretch * 100:+.1f} %{extra})")
        elif p.kind == "cut":
            self.log(f"  plan: cut to {short(tr.name)} in {bars_left:.0f} bars "
                     f"(tempos {p.stretch * 100:+.0f} % apart, A bar {p.a_bar})")
        else:
            self.log(f"  plan: start {short(tr.name)}")

    def cancel(self):
        """Undo the plan if B has not started. Returns False if too late."""
        if not self.plan:
            return True
        _, p = self.plan
        ev = threading.Event()
        res = {}

        def cmd(m):
            res["ok"] = cancel_plan(m, p)
            if res["ok"]:
                self.plan = None
            ev.set()
        self._cmd(cmd)
        if not ev.wait(3.0):
            return False
        return res["ok"]

    # ------------------------------------------------------------ buttons
    def key(self, k):
        k = k.lower()
        if k == "m":
            if self.plan and not self._replan(mode="now"):
                self.log("  mix now: the transition is already running")
            else:
                self.mode = "now"
                self.log("  mix now: at the next phrase")
        elif k == "f":
            if self.plan:
                if not self._replan(extra=self.extra + 16):
                    self.log("  extend: too late, B is already playing")
                    return
            else:
                self.extra += 16
            self.log(f"  extend: swap {self.extra} bars later")
        elif k == "s":
            if not self.cancel():
                self.log("  skip: too late, B is already playing")
                return
            with self.lock:
                self.gen += 1
                skipped = self.next_track[0] if self.next_track else self.loading
                if skipped is None:
                    skipped = self.next_idx
                self.next_track = None
                self.loading = None
                self.next_idx = skipped + 1
            if skipped < len(self.paths):
                self.log(f"  skipping {short(self.paths[skipped])}")
        elif k == "p":
            self.auto = not self.auto
            if not self.auto:
                if self.cancel():
                    self.log("  automix paused (the track plays to the end)")
                else:
                    self.log("  automix paused after the current transition")
            else:
                self.log("  automix on")
        elif k == "c":
            self.mx.mbc = None if self.mx.mbc else self.mbc
            self.log(f"  multiband compressor {'on' if self.mx.mbc else 'off'}")
        elif k == "j":
            self.jump_to_mix()

    def jump_to_mix(self):
        """Test function (hidden in the app, Ctrl+J): jump ahead to one phrase
        before the next transition, so transitions can be checked without
        listening to whole tracks. The master clock moves forward; the decks, the
        automation and the plan count in master beats and follow. Skipped events run at once."""
        if not self.plan:
            self.log("  jump: no transition planned yet"
                     + ("" if self.next_track else " (next track not loaded)"))
            return
        _, p = self.plan

        def cmd(m):
            d = m.decks[p.out_deck]
            bars = d.track.analysis.get("phrase_bars", 4) if d.track is not None else 4
            target = p.b_start_beat - 4 * bars / max(d.ratio, 1e-9)
            now = m.clock.beat
            if target <= now + 4:
                self.log("  jump: the transition is less than a phrase away")
                return
            m.clock.beat = target
            self.log(f"  jump: {(target - now) / 4:.0f} bars ahead, "
                     f"{bars} bars before the transition")
        self._cmd(cmd)

    def _replan(self, mode=None, extra=None):
        if not self.cancel():
            return False
        if mode:
            self.mode = mode
        if extra is not None:
            self.extra = extra
        return True

    # ------------------------------------------------------------ queue
    def pending(self) -> bool:
        """Is the next track (paths[next_idx]) loaded, loading or planned?"""
        return bool(self.next_track or self.loading is not None or self.plan or self.plan_busy)

    def release_next(self) -> bool:
        """Release the next track (undo the plan) so the queue can change in front
        of it. False if the transition can already be heard."""
        if not self.cancel():
            return False
        with self.lock:
            self.gen += 1
            self.next_track = None
            self.loading = None
            self.plan_busy = False
        self.mode, self.extra = "auto", 0
        return True

    def _touch(self, i) -> bool:
        """Prepare a change at index i. Only tracks from next_idx onwards can be
        changed; if the change touches the next track, it is released first."""
        if i < self.next_idx:
            return False
        if i == self.next_idx and self.pending():
            return self.release_next()
        return True

    def add(self, paths, at: int | None = None) -> bool:
        paths = expand(paths)
        if not paths:
            return False
        at = len(self.paths) if at is None else max(at, self.next_idx)
        if at < len(self.paths) and not self._touch(at):
            return False
        with self.lock:
            self.paths[at:at] = paths
            self.seq[at:at] = range(self._seq_next, self._seq_next + len(paths))
            self._seq_next += len(paths)
        for p in paths:
            if p not in self.futures:
                self.futures[p] = self.pool.submit(analyze_file, p, png=False)
        self.done = False
        return True

    def requeue(self, i: int, next_up: bool = False) -> bool:
        """Reset the play status of track i (played, skipped or error): lift it
        out of the history and queue it again, next up or last. The indices of
        the playing track, the next track and the plan move along."""
        if not (0 <= i < self.next_idx) or i == self.cur_idx or self.plan_busy:
            return False
        if next_up and self.next_idx < len(self.paths) and not self._touch(self.next_idx):
            return False
        with self.lock:
            self.gen += 1                       # waiting planning commands no longer apply
            path, seq = self.paths.pop(i), self.seq.pop(i)
            if i < self.cur_idx:
                self.cur_idx -= 1
            self.next_idx -= 1
            if self.loading is not None:        # the load is dropped and redone
                self.loading = None
            if self.next_track:
                self.next_track = (self.next_track[0] - 1, self.next_track[1])
            if self.plan:
                self.plan = (self.plan[0] - 1, self.plan[1])
            at = self.next_idx if next_up else len(self.paths)
            self.paths.insert(at, path)
            self.seq.insert(at, seq)
            if path in self.load_errors:
                self.load_errors.remove(path)
        self.done = False
        return True

    def mark_played(self, i: int) -> bool:
        """Move upcoming track i into the history, just before the playing track,
        so it is not played (the opposite of requeue)."""
        if not (self.next_idx <= i < len(self.paths)) or self.plan_busy or not self._touch(i):
            return False
        with self.lock:
            self.gen += 1                       # waiting planning commands no longer apply
            path, seq = self.paths.pop(i), self.seq.pop(i)
            at = self.cur_idx if self.cur_idx >= 0 else self.next_idx
            self.paths.insert(at, path)
            self.seq.insert(at, seq)
            if self.cur_idx >= 0:
                self.cur_idx += 1
            self.next_idx += 1
            if self.loading is not None:        # the load is dropped and redone
                self.loading = None
            if self.next_track:
                self.next_track = (self.next_track[0] + 1, self.next_track[1])
            if self.plan:
                self.plan = (self.plan[0] + 1, self.plan[1])
        return True

    def remove(self, i: int) -> bool:
        if not (0 <= i < len(self.paths)) or not self._touch(i):
            return False
        with self.lock:
            del self.paths[i]
            del self.seq[i]
        return True

    def move(self, i: int, j: int) -> bool:
        """Move track i to position j (index in the list after the move)."""
        n = len(self.paths)
        if not (0 <= i < n and 0 <= j < n) or i == j:
            return False
        if not self._touch(min(i, j)):
            return False
        with self.lock:
            self.paths.insert(j, self.paths.pop(i))
            self.seq.insert(j, self.seq.pop(i))
        return True

    def sort(self, key: str | None, reverse: bool = False) -> bool:
        """Sort the tracks not yet played (from the next track; if it cannot be
        released because the transition is audible, from the one after). key:
        "name", "bpm", "key", "duration", "smart" (fit by tempo, key and style;
        autodj/order.py) or None = original order."""
        start = self.next_idx
        if self.pending() and not self.release_next():
            start += 1
        if start >= len(self.paths):
            return False

        def camelot(c):
            try:
                return (int(c[:-1]), c[-1])
            except (TypeError, ValueError):
                return (99, "")

        def k(item):
            path, seq = item
            if key is None:
                return (0, seq)
            if key == "name":
                return (0, Path(path).stem.lower())
            _, a = self.analysis_state(path)
            if a is None:                    # not analysed yet: last
                return (1, seq)
            if key == "bpm":
                return (0, a["bpm"])
            if key == "key":
                return (0, camelot((a.get("key") or {}).get("camelot")))
            if key == "duration":
                return (0, a["duration"])
            return (0, seq)
        if key == "smart":
            return self._smart_sort(start)
        with self.lock:
            items = sorted(zip(self.paths[start:], self.seq[start:]), key=k,
                           reverse=reverse and key is not None)
            if reverse and key is not None:      # unanalysed still last
                items = [x for x in items if k(x)[0] == 0] + [x for x in items if k(x)[0] == 1]
            self.paths[start:] = [p for p, _ in items]
            self.seq[start:] = [q for _, q in items]
        return True

    def _smart_sort(self, start: int) -> bool:
        from . import order
        items = list(zip(self.paths[start:], self.seq[start:]))
        done, todo = [], []
        for it in items:
            _, a = self.analysis_state(it[0])
            (done if a is not None else todo).append((it, a))
        prev = self.analysis_state(self.paths[start - 1])[1] if start > 0 else None
        idx = order.best_order([a for _, a in done], start=prev)
        new = [done[i] for i in idx] + todo
        with self.lock:
            if self.paths[start:] != [p for p, _ in items]:
                return False                     # the queue changed in the meantime
            self.paths[start:] = [p for (p, _), _ in new]
            self.seq[start:] = [q for (_, q), _ in new]
        chain = ([prev] if prev else []) + [a for _, a in new if a is not None]
        cuts = sum(1 for x, y in zip(chain, chain[1:]) if order.tempo_pct(x["bpm"], y["bpm"]) > order.CUT_PCT)
        clash = sum(1 for x, y in zip(chain, chain[1:])
                    if order.key_cost((x.get("key") or {}).get("camelot"),
                                      (y.get("key") or {}).get("camelot")) >= 4)
        self.log(f"  smart order: {len(done)} tracks, {cuts} cuts, {clash} key clashes"
                 + (f", {len(todo)} not yet analysed at the end" if todo else ""))
        return True

    def shutdown(self, wait=False):
        for pool in (self.pool, self.repool):
            if pool is not None:
                pool.shutdown(wait=wait, cancel_futures=True)

    # ------------------------------------------------------------ corrections
    def _repool(self):
        if self.repool is None:
            self.repool = ProcessPoolExecutor(max_workers=1)
        return self.repool

    def prepare(self, path):
        """The editor opened a track: let the re-analysis process read it now, so the
        first correction is quick too (the result is not used)."""
        self._repool().submit(prime, path)

    def reanalyze(self, path, force: bool = False):
        """Re-analyse a track after a correction (in the analysis process).
        force: analyse again even if the cache is up to date (the Re-analyse menu)."""
        # keep: the re-analysis process remembers the track, so a correction only
        # redoes what it affects (Re-analyse, force, starts from the file)
        f = self._repool().submit(analyze_file, path, force=force, png=False, keep=not force)
        self.futures[path] = f
        self.reanalysis[path] = f

    def _apply_reanalysis(self):
        for path, f in list(self.reanalysis.items()):
            if not f.done():
                continue
            del self.reanalysis[path]
            try:
                a = f.result()
            except Exception as e:  # noqa: BLE001
                self.log(f"! re-analysis failed for {short(path)}: {e!r}")
                continue
            name = short(path)
            # next track, loaded or on its way: load it again if it is not audible
            nxt = self.next_track[1].path if self.next_track else (
                self.paths[self.loading] if self.loading is not None and self.loading < len(self.paths) else None)
            if nxt == path:
                if self.release_next():
                    self.log(f"  {name}: new analysis, reloading")
                else:
                    self.log(f"  {name}: new analysis applies next time (the transition is already audible)")
                continue
            # playing: the markers at once, the grid only the next time it plays
            on_deck = False
            for d in self.mx.decks.values():
                tr = d.track
                if tr is None or tr.path != path:
                    continue
                on_deck = True
                old = tr.analysis
                same_grid = (abs(a["first_beat"] - old["first_beat"]) < 1e-6
                             and abs(a["beat_period"] - old["beat_period"]) < 1e-9
                             and a["downbeat_beat"] == old["downbeat_beat"]
                             and a.get("beat_map") == old.get("beat_map"))
                if same_grid:
                    tr.analysis = a
                    replan = self.plan is not None and self.plan[1].out_deck == d.name
                    if replan and self.release_next():
                        self.log(f"  {name}: new markers, replanning the transition")
                    else:
                        self.log(f"  {name}: new markers")
                else:
                    self.log(f"  {name}: downbeat/beat grid change applies next time the track plays")
            if not on_deck:
                self.log(f"  {name}: new analysis ready")

    @staticmethod
    def warnings(a: dict) -> list[str]:
        """What the analysis is unsure about (and is not already corrected)."""
        corr = a.get("corrections") or {}
        w = []
        if a.get("downbeat_confidence", 1) < 0.3 and "downbeat" not in corr:
            w.append("downbeat uncertain")
        if a.get("phase_source") == "onset" and "beat_at" not in corr:
            w.append("beat grid without kicks (breakbeat?)")
        if a.get("phrase_confidence", 1) < 0.1 and "phrase_offset_bars" not in corr \
                and "phrase_starts" not in corr:
            w.append("phrases uncertain")
        if not (a.get("markers") or {}).get("bass_in"):
            w.append("no main start")
        return w

    def analysis_state(self, path):
        f = self.futures.get(path)
        if f is None:
            return "–", None
        if f.cancelled():                 # the pool was shut down (quitting, new queue)
            return "–", None
        if f.done():
            if f.exception() is not None:
                return "error", None
            return "done", f.result()
        return ("analysing" if f.running() else "queued"), None

    def queue_info(self):
        """One line per track in the queue, for the GUI."""
        rows = []
        plan_idx = self.plan[0] if self.plan else None
        for i, p in enumerate(list(self.paths)):
            st, a = self.analysis_state(p)
            if i < self.cur_idx:
                role = "error" if p in self.load_errors else "played"
            elif i == self.cur_idx:
                role = "playing"
            elif i < self.next_idx:
                role = "error" if p in self.load_errors else "skipped"
            elif i == plan_idx:
                role = "mixing in"
            elif i == self.next_idx:
                role = "next"
            else:
                role = ""
            rows.append({"path": p, "name": Path(p).stem, "role": role, "analysis": st,
                         "seq": self.seq[i] if i < len(self.seq) else i,
                         "warn": self.warnings(a) if a else [],
                         "corrected": bool(a and any(k != "note" for k in (a.get("corrections") or {}))),
                         "bpm": a["bpm"] if a else None,
                         "key": (a.get("key") or {}).get("camelot") if a else None,
                         "duration": a["duration"] if a else None})
        return rows

    # ------------------------------------------------------------ tick
    def tick(self, sync=False):
        """Called regularly (main thread live, after each block offline)."""
        m = self.mx
        now = m.clock.beat
        if self.plan:
            idx, p = self.plan
            if now >= p.a_stop_beat:
                out = p.out_deck

                def cmd(mm, out=out):
                    mm.clear_deck(out)
                    mm.decks[out].unload()
                self._cmd(cmd)
                self.cur_idx, self.cur_deck = idx, p.in_deck
                self.plan = None
                self.mode, self.extra = "auto", 0
                with self.lock:
                    self.next_track = None
                    self.next_idx = max(self.next_idx, idx + 1)
                tr = m.decks[p.in_deck].track
                self.log(f"▶ {tr.name}  ({tr.bpm:.2f} BPM)")
        if self.reanalysis:
            self._apply_reanalysis()
        self.ensure_loading(sync=sync)
        if self.auto or self.mode == "now":
            self.request_plan()
        # end of the queue?
        d = m.decks[self.cur_deck]
        if (not self.plan and not self.plan_busy and self.next_track is None
                and self.loading is None and self.next_idx >= len(self.paths)
                and d.finished(now)):
            self.done = True

    def status(self, heard_beat):
        m = self.mx
        d = m.decks[self.cur_deck]
        tr = d.track
        parts = []
        if tr is not None:
            bar = (float(d.track_beat_at(heard_beat)) - tr.downbeat_beat) / 4
            parts.append(f"{short(tr.name, 28)} bar {bar:5.1f}")
        parts.append(f"{m.clock.bpm:6.2f} BPM")
        if self.plan:
            _, p = self.plan
            n = (p.swap_beat - heard_beat) / 4
            parts.append(f"{'swap' if p.kind == 'swap' else 'cut'} in {n:5.1f} bars" if n > 0
                         else "transition running")
        elif self.next_track:
            parts.append("next loaded" + ("" if self.auto else " (paused)"))
        elif self.loading is not None:
            parts.append("loading next")
        if self.mx.mbc is not None:
            parts.append("MBC " + "/".join(f"{g:.0f}" for g in self.mbc.gr_db))
        return "  ".join(parts)


# ------------------------------------------------------------------ running
def run_offline(dj: Director, path: str, max_minutes: float | None = None):
    import soundfile as sf
    from .play import warm_up
    warm_up(dj.sr)
    dj.immediate = True
    dj.start_first()
    t0 = time.perf_counter()
    worst = 0.0
    n = 0
    with sf.SoundFile(path, "w", samplerate=dj.sr, channels=2, format="FLAC") as f:
        while not dj.done:
            dj.tick(sync=True)
            t = time.perf_counter()
            f.write(dj.mx.render(BLOCK))
            worst = max(worst, time.perf_counter() - t)
            n += 1
            if max_minutes and n * BLOCK / dj.sr > max_minutes * 60:
                break
    dur = n * BLOCK / dj.sr
    dj.log(f"Wrote {path}: {dur / 60:.1f} min of audio in {(time.perf_counter() - t0) / 60:.1f} min; "
           f"worst block {worst * 1000:.0f} ms; limiter lowest gain "
           f"{20 * np.log10(dj.mx.limiter.min_gain):.1f} dB")


def run_live(dj: Director, silent=False, max_minutes: float | None = None):
    from .live import LivePlayer
    dj.start_first()
    pl = LivePlayer(dj, silent=silent)
    pl.start()
    try:
        import msvcrt
    except ImportError:
        msvcrt = None
    print(__doc__.split("Tangenter (live):")[1].rstrip())
    try:
        t_start = time.perf_counter()
        while not pl.finished.wait(0.2):
            if max_minutes and time.perf_counter() - t_start > max_minutes * 60:
                break
            dj.tick()
            while msvcrt and msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch.lower() == "q":
                    raise KeyboardInterrupt
                dj.key(ch)
            print(f"\r{dj.status(pl.heard_beat())}  buf {pl.buffered():2d}  empty {pl.stats['empty']}"
                  f"  dropouts {pl.stats['under']}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        pl.stop()
    st = pl.stats
    if st["err"]:
        print("\nFEL i renderingen:", repr(st["err"]), file=sys.stderr)
    print(f"\nDone. Worst block {st['worst'] * 1000:.0f} ms of "
          f"{BLOCK / dj.sr * 1000:.0f} ms, buffer empty {st['empty']} times, "
          f"audio dropouts {st['under']}.")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description="AutoDJ: play a queue and mix it automatically")
    ap.add_argument("inputs", nargs="+", help="audio files, folders or playlists, in play order")
    ap.add_argument("--out", help="render to FLAC instead of playing")
    ap.add_argument("--minutes", type=float, help="stop after this many minutes")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--keylock", choices=["off", "faster", "finer"], default="finer")
    ap.add_argument("--mbc", action="store_true", help="multiband compressor on from the start")
    ap.add_argument("--silent", action="store_true", help="live but silent (stability test)")
    ap.add_argument("--smart", action="store_true",
                    help="smart play order (tempo, key, style); waits for the analysis first")
    args = ap.parse_args(argv)
    paths = expand(args.inputs)
    if not paths:
        raise SystemExit("No audio files.")

    def log(msg):
        if args.out:
            print(msg, flush=True)
        else:                           # overwrite the status line
            print("\r" + " " * 110 + "\r" + msg, flush=True)

    dj = Director(paths, sr=args.sr, keylock=args.keylock, mbc=args.mbc, log=log)
    if args.smart:
        print("Analysing the queue for smart order …", flush=True)
        for f in list(dj.futures.values()):
            try:
                f.result()
            except Exception:  # noqa: BLE001
                pass
        dj.sort("smart")
        for i, p in enumerate(dj.paths):
            print(f"  {i + 1:2d}. {short(p, 60)}")
    print(f"Queue: {len(paths)} tracks, keylock {args.keylock}, "
          f"multiband compressor {'on' if args.mbc else 'off'}")
    try:
        if args.out:
            run_offline(dj, args.out, args.minutes)
        else:
            run_live(dj, silent=args.silent, max_minutes=args.minutes)
    finally:
        dj.shutdown(wait=True)


if __name__ == "__main__":
    main()
