"""Beat clock, decks, automation and the mixer that ties them together.

Time model:
- The master clock counts beats (float64) and has a tempo (BPM) that can glide.
- Each deck has an anchor: track_beat = track_anchor + (master_beat - master_anchor).
  The track's beat k is at first_beat + k * beat_period seconds in the file.
  A deck's sample position is therefore recomputed from the clock every block,
  and the sync cannot drift; only the playback rate (resampling) follows the
  ratio between the master tempo and the track's tempo.
- All automation (EQ, gain) is given in master beats, so transitions stay on
  the beat whatever the tempo.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .dsp import Limiter, ThreeBandEQ, cubic_read, db_to_gain

BANDS = ("low", "mid", "high")
PARAMS = BANDS + ("fader",)
KNOTS = 16          # automation points per block (about 5 ms at 4096 samples/48 kHz)


class MasterClock:
    def __init__(self, bpm: float, beat: float = 0.0):
        self.bpm = float(bpm)
        self.beat = float(beat)
        self._ramp = None          # (start_beat, end_beat, start_bpm, end_bpm)

    def ramp_to(self, bpm: float, start_beat: float, over_beats: float):
        self._ramp = (start_beat, start_beat + over_beats, None, float(bpm))

    def advance(self, n: int, sr: int):
        """Advance n samples. Returns (beat at the block start, at the end)."""
        b0 = self.beat
        if self._ramp is not None:
            s, e, s_bpm, e_bpm = self._ramp
            if b0 >= s:
                if s_bpm is None:
                    s_bpm = self.bpm
                    self._ramp = (s, e, s_bpm, e_bpm)
                frac = min(1.0, (b0 - s) / (e - s))
                self.bpm = s_bpm + (e_bpm - s_bpm) * frac
                if frac >= 1.0:
                    self._ramp = None
        self.beat = b0 + self.bpm / 60.0 * n / sr
        return b0, self.beat


@dataclass
class Track:
    """Decoded track + analysis (from the cache)."""
    name: str
    audio: np.ndarray          # (n, 2) float32 at the engine's sample rate
    sr: int
    bpm: float
    first_beat: float          # s
    beat_period: float         # s
    downbeat_beat: int         # bar 0 starts on beat downbeat_beat
    analysis: dict
    gain_db: float = 0.0
    path: str = ""

    def bar_beat(self, bar: int) -> float:
        """The track's beat number at the start of bar `bar`."""
        return self.downbeat_beat + 4 * bar

    def beat_to_sample(self, beat):
        """Sample position (float) of a track beat. Straight line plus the beat
        map's local deviation (interpolated, constant outside the map)."""
        beat = np.asarray(beat, dtype=float)
        t = self.first_beat + beat * self.beat_period
        bm = self.analysis.get("beat_map") if self.analysis else None
        if bm and bm["beats"]:
            # the map's beat numbers count from grid_offset; first_beat can be
            # a whole number of beats away from it
            shift = round((self.first_beat - bm["grid_offset"]) / self.beat_period)
            t = t + np.interp(beat + shift, bm["beats"], bm["dev_s"])
        return t * self.sr

    @property
    def n_beats(self) -> float:
        return (len(self.audio) / self.sr - self.first_beat) / self.beat_period


class Deck:
    def __init__(self, name: str, sr: int, keylock: str = "off"):
        self.name = name
        self.sr = sr
        self.keylock = keylock         # "off" (resampling), "faster" or "finer"
        self.reader = None
        self.track: Track | None = None
        self.master_anchor = 0.0
        self.track_anchor = 0.0
        self.ratio = 1.0
        self.start_master = -np.inf    # silent before this master beat
        self.stop_master = np.inf      # silent after this master beat
        self.eq = ThreeBandEQ(sr)
        self.eq_db = {b: 0.0 for b in BANDS}
        self.fader_db = 0.0
        # Manual control (GUI): param -> dB, or None = automation. eq_db and
        # fader_db are the automation's state; out_db is what is actually heard.
        self.manual = {p: None for p in PARAMS}
        self.out_db = {p: 0.0 for p in PARAMS}
        self.curves = None             # dB per param at KNOTS+1 points (from the Mixer)
        self._buf = None

    def load(self, track: Track, master_beat: float, track_beat: float, ratio: float = 1.0):
        """Place the track so that track_beat plays when the clock is at master_beat.
        ratio = track beats per master beat (1; 2 = the track at double tempo
        against the clock, 0.5 = half). Resets start/stop, EQ and fader."""
        self.track = track
        self.master_anchor = float(master_beat)
        self.track_anchor = float(track_beat)
        self.ratio = float(ratio)
        self.start_master = -np.inf
        self.stop_master = np.inf
        self.eq_db = {b: 0.0 for b in BANDS}
        self.fader_db = 0.0
        self.manual = {p: None for p in PARAMS}
        self.out_db = {p: 0.0 for p in PARAMS}
        self.eq.reset()
        if self.keylock != "off":
            from .stretch import KeylockReader
            self.reader = KeylockReader(track.audio, self.sr, self.keylock)

    def track_beat_at(self, master_beat):
        return self.track_anchor + (np.asarray(master_beat) - self.master_anchor) * self.ratio

    def master_beat_of(self, track_beat):
        return self.master_anchor + (np.asarray(track_beat) - self.track_anchor) / self.ratio

    def unload(self):
        self.track = None
        self.reader = None
        self.start_master, self.stop_master = -np.inf, np.inf
        self.eq.reset()

    def finished(self, master_beat: float) -> bool:
        if self.track is None:
            return True
        return master_beat >= self.stop_master or self.track_beat_at(master_beat) > self.track.n_beats

    def render(self, b0: float, b1: float, n: int) -> np.ndarray:
        if self._buf is None or self._buf.shape[0] != n:
            self._buf = np.zeros((n, 2), np.float64)
        out = self._buf
        tr = self.track
        if tr is None or b1 <= self.start_master or b0 >= self.stop_master:
            # silent deck: no EQ at all (filters fed with zeros produce
            # denormal numbers and slow blocks); reset the filters
            self.eq.reset()
            if self.reader is not None:
                self.reader.pos = None     # start over (seek) when the deck becomes active
            out[:] = 0.0
            return out
        p0 = float(tr.beat_to_sample(self.track_beat_at(b0)))
        p1 = float(tr.beat_to_sample(self.track_beat_at(b1)))
        if self.reader is not None:
            out[:] = self.reader.read(n, p1, (p1 - p0) / n)
        else:
            pos = p0 + (p1 - p0) * (np.arange(n) / n)
            cubic_read(tr.audio, pos, out)
        # silence outside start/stop (sample accurate)
        if b0 < self.start_master or b1 > self.stop_master:
            beats = b0 + (b1 - b0) * (np.arange(n) / n)
            out[(beats < self.start_master) | (beats >= self.stop_master)] = 0.0
        y = self.eq.process(out, self._gain_curves(BANDS))
        g = self._gain_curves(("fader",))[0] * 10 ** (tr.gain_db / 20)
        if np.all(g == g[0]):
            return y * g[0]
        return y * np.interp(np.arange(n), np.linspace(0, n, len(g)), g)[:, None]

    def _gain_curves(self, params):
        if self.curves is None:
            vals = [[self.eq_db[p] if p != "fader" else self.fader_db] * 2 for p in params]
        else:
            vals = [self.curves[p] for p in params]
        return np.array([[db_to_gain(v) for v in row] for row in vals])


@dataclass
class Ramp:
    """Automation: param goes from v0 to v1 (dB) between master beats b0 and b1."""
    deck: str
    param: str                 # "low", "mid", "high" or "fader"
    b0: float
    b1: float
    v0: float
    v1: float
    curve: str = "db"          # "db": linear in dB; "amp": linear in amplitude (crossfade)

    def value(self, beat: float):
        if beat < self.b0:
            return None
        if beat >= self.b1:
            return self.v1
        f = (beat - self.b0) / (self.b1 - self.b0)
        if self.curve == "amp":
            g = db_to_gain(self.v0) + (db_to_gain(self.v1) - db_to_gain(self.v0)) * f
            return -60.0 if g <= 1e-3 else 20 * np.log10(g)
        return self.v0 + (self.v1 - self.v0) * f


class Mixer:
    """Two (or more) decks → sum → limiter. render(n) is used both by the sound
    card's callback and for offline rendering."""

    def __init__(self, sr: int, bpm: float, master_gain_db: float = 0.0, keylock: str = "off"):
        self.sr = sr
        self.clock = MasterClock(bpm)
        self.decks = {"A": Deck("A", sr, keylock), "B": Deck("B", sr, keylock)}
        self.limiter = Limiter(sr)
        self.mbc = None                  # MultibandCompressor or None (off)
        self.master_gain = 10 ** (master_gain_db / 20)
        self.ramps: list[Ramp] = []
        self.events: list[tuple[float, callable]] = []   # (master_beat, function)
        self.commands: deque = deque()                    # from the main thread
        self.lock = threading.Lock()
        self.stats = {"blocks": 0, "max_render_ms": 0.0, "underflows": 0}

    def ramp(self, deck, param, b0, b1, v0, v1, curve="db"):
        """Add automation. Ramps started later win over earlier ones."""
        self.ramps.append(Ramp(deck, param, b0, b1, v0, v1, curve))
        self.ramps.sort(key=lambda r: r.b0)

    def clear_deck(self, deck: str):
        """Remove all automation for a deck (before it gets a new track)."""
        self.ramps = [r for r in self.ramps if r.deck != deck]

    def at(self, beat: float, fn):
        self.events.append((beat, fn))
        self.events.sort(key=lambda e: e[0])

    def _apply_automation(self, b0: float, b1: float):
        """Compute every parameter at KNOTS+1 points over the block, so that a
        ramp starting mid-block starts at the right place (about 5 ms accuracy)."""
        beats = np.linspace(b0, b1, KNOTS + 1)
        for d in self.decks.values():
            d.curves = {}
            for p in PARAMS:
                base = d.fader_db if p == "fader" else d.eq_db[p]
                d.curves[p] = np.full(KNOTS + 1, base, dtype=float)
        for r in self.ramps:              # sorted by start: later wins
            curve = self.decks[r.deck].curves[r.param]
            for k, bk in enumerate(beats):
                v = r.value(bk)
                if v is not None:
                    curve[k] = v
        w = np.linspace(0.0, 1.0, KNOTS + 1)
        for d in self.decks.values():
            d.fader_db = float(d.curves["fader"][-1])
            for p in BANDS:
                d.eq_db[p] = float(d.curves[p][-1])
            # manual control replaces the automation; changes glide over one block
            for p in PARAMS:
                prev = d.out_db[p]
                if d.manual[p] is not None:
                    d.curves[p] = prev + (d.manual[p] - prev) * w
                elif abs(d.curves[p][0] - prev) > 0.01:
                    d.curves[p] = prev * (1 - w) + d.curves[p] * w
                d.out_db[p] = float(d.curves[p][-1])
        self.ramps = [r for r in self.ramps if b1 < r.b1 + 1]

    def render(self, n: int) -> np.ndarray:
        while self.commands:
            self.commands.popleft()(self)
        b0, b1 = self.clock.advance(n, self.sr)
        while self.events and self.events[0][0] <= b1:
            _, fn = self.events.pop(0)
            fn(self)
        self._apply_automation(b0, b1)
        mix = np.zeros((n, 2))
        for d in self.decks.values():
            if d.track is not None:
                mix += d.render(b0, b1, n)
        mix = mix * self.master_gain
        if self.mbc is not None:
            mix = self.mbc.process(mix)
        out = self.limiter.process(mix)
        self.stats["blocks"] += 1
        return out.astype(np.float32)
