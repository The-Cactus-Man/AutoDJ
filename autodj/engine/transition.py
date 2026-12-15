"""Transitions between two decks.

plan_transition() puts the next track on the free deck and schedules the
automation in master beats. It can be called mid-playback (by the Director)
and then takes into account where the clock is. plan_bass_swap() is the
original hard-coded variant (track A from the start on deck A).

Two kinds:
- "swap" (default): the tracks run together, B's bass swaps in at A's bass_out.
  The swap sits on B's bass in (on its phrase start when the bass in is on or
  next to one) and on a phrase start in A (at or before bass_out), so the
  phrases run in step.
  Levels change in steps on phrase boundaries, as when a DJ moves a fader on the one.
- "cut" (fallback when the tempos are too far apart, even at half/double
  tempo): A fades out during the last beat before a phrase boundary and B
  starts on the one at its own tempo.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from .core import Mixer, Track

KILL = -60.0

# Steps for B's mid/high before the swap, one per 8 bars, the last step 0 dB.
B_STEPS_DB = [-9.0, -6.0, -3.0, 0.0]
# Steps for A's mid/high from the swap: (B bars after the swap, level). The first
# step lands with the swap, so the two tracks do not get muddy at full level.
A_STEPS = [(0, -3.0), (8, -6.0), (12, -10.0), (16, KILL)]
STEP_BARS = 8
# A needs this many bars after the swap to step out. If its bass runs (almost) to
# the end of the file, the swap moves to an earlier phrase; if A still ends
# before A_STEPS is through, the steps are squeezed to end with the file, so
# A is never cut off while it is still loud.
MIN_TAIL_BARS = 8
# bass out up to this many bars before a phrase start still swaps on it (Cactus's
# corrected bass outs: 11 of 48 one bar before the phrase start)
BASS_OUT_SLACK = 1
# B's swap is on its bass in: that is where the swap has its effect (Cactus). A
# bass in this many bars after a phrase start swaps on that phrase start (a bar
# without bass), one bar before a phrase start on that phrase start (the bass
# leads into it); in the middle of a phrase, on the bass in itself (the drop
# matters more than the phrase).
BASS_IN_SLACK = 1
MAX_STRETCH = 0.16          # larger tempo distance (after ×2/×½) → cut (16 %, by ear)
# Overlap before the swap: all of B's intro, at most this many bars (long
# intros, e.g. deep house, should be mixed in for a long time). At least min_overlap.
MAX_OVERLAP_BARS = 64
# If B's bass comes early (before min_overlap) and the drums are going there,
# the swap happens on B's bass_in with a shorter overlap, instead of keeping
# B's bass closed until bar min_overlap. Needs at least this many bars before
# the swap.
EARLY_SWAP_MIN_BARS = 4
TEMPO_RAMP_BEATS = 64       # the clock glides to B's tempo after the swap: at least this long,
TEMPO_RATE = 0.0025         # and at most 0.25 % per bar (10 % over 16 bars was audible)


def tempo_ramp_beats(from_bpm: float, to_bpm: float, room_beats: float | None = None) -> float:
    """Length (master beats) of the tempo glide after the swap. If it cannot
    finish within half of room_beats (until B's bass out) it is shortened, but
    never below TEMPO_RAMP_BEATS."""
    bars = abs(to_bpm / from_bpm - 1.0) / TEMPO_RATE
    beats = max(TEMPO_RAMP_BEATS, 4.0 * bars)
    if room_beats is not None and room_beats > 0:
        beats = max(TEMPO_RAMP_BEATS, min(beats, room_beats / 2))
    return beats

_ids = itertools.count(1)


@dataclass
class TransitionPlan:
    kind: str                  # "swap" or "cut"
    out_deck: str
    in_deck: str
    swap_beat: float           # master beat of the bass swap / the cut
    b_start_beat: float        # master beat where B starts to be heard
    a_stop_beat: float         # master beat where A goes silent
    a_bar: int                 # A's bar at the swap
    b_bar: int                 # B's bar at the swap
    b_start_bar: int
    overlap_bars: int          # B bars before the swap
    ratio: float               # B's beats per master beat
    stretch: float             # B's tempo change during the overlap (0.03 = +3 %)
    target_bpm: float          # the clock's tempo after the swap
    id: int = 0


SwapPlan = TransitionPlan       # the original name


def choose_ratio(master_bpm: float, b_bpm: float) -> tuple[float, float]:
    """Beat ratio (1, 2 or ½) that gives B the smallest tempo change, and the change."""
    best = min((1.0, 2.0, 0.5), key=lambda r: abs(math.log(master_bpm * r / b_bpm)))
    return best, master_bpm * best / b_bpm - 1.0


def phrase_starts(track: Track) -> list[int]:
    """The track's phrase starts (bars). The grid may re-phase (phrase_starts in
    the analysis); before the first and after the last start it continues with
    the phrase length. Older analyses: offset + k * length."""
    a = track.analysis or {}
    L = int(a.get("phrase_bars") or 8)
    st = a.get("phrase_starts")
    if not st:
        o = int(a.get("phrase_offset_bars") or 0)
        st = [o]
    return [int(b) for b in st], L


def phrase_test(track: Track):
    """A function bar -> True if a phrase starts there (for drawing)."""
    st, L = phrase_starts(track)
    first, last, inside = st[0], st[-1], set(st)

    def test(bar: int) -> bool:
        if bar < first:
            return (first - bar) % L == 0
        if bar > last:
            return (bar - last) % L == 0
        return bar in inside
    return test


def next_phrase_bar(track: Track, bar: float) -> int:
    """First phrase start at or after bar `bar`."""
    st, L = phrase_starts(track)
    for b in st:
        if b >= bar - 1e-9:
            return b
    last = st[-1]
    return last + math.ceil((bar - last) / L - 1e-9) * L


def prev_phrase_bar(track: Track, bar: float) -> int:
    """Last phrase start at or before bar `bar`; the first one in the track if
    there is none before it."""
    st, L = phrase_starts(track)
    if bar < st[0] - 1e-9:
        b = st[0] - math.ceil((st[0] - bar) / L - 1e-9) * L
        return b if b >= 0 else st[0]
    k = max(i for i, b in enumerate(st) if b <= bar + 1e-9)
    if k == len(st) - 1:
        return st[-1] + math.floor((bar - st[-1]) / L + 1e-9) * L
    return st[k]


def bass_in_swap_bar(bass_in: int, prev_start: int, next_start: int) -> int:
    """Where B's bass swap goes for a bass in between two phrase starts."""
    if bass_in - prev_start <= BASS_IN_SLACK:
        return prev_start
    if next_start - bass_in <= 1:
        return next_start
    return bass_in


def _marker_bar(track: Track, *names, default=None):
    m = (track.analysis or {}).get("markers", {})
    for n in names:
        v = m.get(n)
        if v and v.get("bar") is not None:
            return int(v["bar"])
    return default


def _n_bars(track: Track) -> int:
    return int((track.n_beats - track.downbeat_beat) // 4)


def plan_transition(mx: Mixer, out: str, inn: str, B: Track, now: float | None = None,
                    mode: str = "auto", extra_bars: int = 0, overlap_bars: int = MAX_OVERLAP_BARS,
                    min_overlap: int = 16, now_min_overlap: int = 8,
                    margin_beats: float = 4.0) -> TransitionPlan:
    """Plan the transition from deck `out` (playing) to track B on deck `inn`.

    now: the clock's beat when the plan is made (None = not taken into account).
    mode: "auto" = the swap at A's bass_out (+ extra_bars), "now" = at the next
    phrase that gives at least now_min_overlap bars of overlap.
    Changes the mixer directly; called in the render thread (via mx.commands)
    while playing.
    """
    dA, dB = mx.decks[out], mx.decks[inn]
    A = dA.track
    master_bpm = A.bpm / dA.ratio           # the clock's tempo when A plays at its own tempo
    ratio, stretch = choose_ratio(master_bpm, B.bpm)
    a_end_bar = _n_bars(A)
    lim = -math.inf if now is None else now + margin_beats

    def master_of_a_bar(bar):
        return float(dA.master_beat_of(A.bar_beat(bar)))

    def a_bar_at(master):
        return (float(dA.track_beat_at(master)) - A.downbeat_beat) / 4

    if abs(stretch) > MAX_STRETCH:
        return _plan_cut(mx, out, inn, B, now, mode, extra_bars, lim, master_of_a_bar, a_bar_at)

    b_in = _marker_bar(B, "bass_in")
    if b_in is None:                         # no clear bass: swap after 16 bars
        b_in = next_phrase_bar(B, (_marker_bar(B, "mix_in", default=0) or 0) + 16)
    else:
        # the swap is on B's bass in (on a phrase start in A): the phrase start
        # it is on or next to, else the bass in itself (bass_in_swap_bar)
        b_in = bass_in_swap_bar(b_in, prev_phrase_bar(B, b_in), next_phrase_bar(B, b_in))
    if b_in > _n_bars(B) - 16:
        b_in = prev_phrase_bar(B, _n_bars(B) - 16)
    # B starts no earlier than its "in" (where the steady tempo starts)
    b_mix_in = _marker_bar(B, "mix_in", default=0) or 0
    b_start = max(0, b_in - overlap_bars, min(b_mix_in, b_in))
    b_rhythm = B.analysis.get("rhythm_in", b_mix_in) if B.analysis else b_mix_in
    if b_in - b_start >= min_overlap:
        b_bar = b_in                         # the intro is long enough: on the bass in
    elif b_in >= EARLY_SWAP_MIN_BARS and b_rhythm <= b_in:
        b_bar = b_in                         # early bass with drums: swap there
    else:
        b_bar = next_phrase_bar(B, max(b_in, b_start + min_overlap))
    want = b_bar - b_start                   # wanted overlap in B bars
    mb_per_bbar = 4 / ratio                  # master beats per B bar

    if mode == "now":
        a_bar = next_phrase_bar(A, a_bar_at(lim + now_min_overlap * mb_per_bbar))
    else:
        # A's swap: the phrase start at or before its bass out (A's bass is still
        # there). A bass out one bar before a phrase start (the bass drops out
        # for a bar, a fill, or its last bar) swaps on that phrase start.
        a_out = _marker_bar(A, "bass_out", "mix_out", default=a_end_bar - 16) or 0
        a_bar = prev_phrase_bar(A, a_out + BASS_OUT_SLACK) + extra_bars
        if extra_bars == 0 and a_end_bar - a_bar < MIN_TAIL_BARS:
            a_bar = max(0, prev_phrase_bar(A, a_end_bar - MIN_TAIL_BARS))
    a_bar = min(a_bar, a_end_bar)
    S = master_of_a_bar(a_bar)
    room = (S - lim) / mb_per_bbar           # B bars that fit before the swap
    floor_ov = now_min_overlap if mode == "now" else min_overlap
    if room < min(want, floor_ov):
        # too late for bass_out: take the next phrase that gives the minimum overlap
        a_bar = next_phrase_bar(A, a_bar_at(lim + floor_ov * mb_per_bbar))
        if a_bar > a_end_bar:                # A ends before that: cut
            return _plan_cut(mx, out, inn, B, now, "now", 0, lim, master_of_a_bar, a_bar_at)
        S = master_of_a_bar(a_bar)
        room = (S - lim) / mb_per_bbar
    overlap = int(min(want, room))
    if overlap < want:
        # shorter overlap: B starts later in its intro, the swap stays at b_bar
        overlap = max(1, overlap // 4 * 4)
        b_start = b_bar - overlap

    mx.clear_deck(inn)
    mx.clear_deck(out)
    dB.load(B, master_beat=S, track_beat=B.bar_beat(b_bar), ratio=ratio)

    def m_of_b(bar):
        return float(dB.master_beat_of(B.bar_beat(bar)))

    b_start_m = m_of_b(b_start)
    dB.start_master = b_start_m
    # A's steps, squeezed if A's file ends before they are through
    tail = A_STEPS[-1][0]
    left = int((master_of_a_bar(a_end_bar) - S) / mb_per_bbar + 1e-6)   # B bars until A ends
    if left < tail:
        k = max(left, 1) / tail
        a_steps, last = [], -1
        for bars, level in A_STEPS:
            b = max(round(bars * k), last + 1 if bars else 0)
            a_steps.append((b, level))
            last = b
    else:
        a_steps = A_STEPS
    a_stop = m_of_b(b_bar + a_steps[-1][0])
    dA.stop_master = a_stop
    pid = next(_ids)

    # B's steps are counted back from the swap, so they sit on B's phrase boundaries
    n_steps = max(1, -(-overlap // STEP_BARS))
    steps = B_STEPS_DB[-n_steps:]
    for band in ("low", "mid", "high"):
        dA.eq_db[band] = 0.0
    dB.eq_db["low"] = KILL
    dB.eq_db["mid"] = dB.eq_db["high"] = steps[0]
    for i in range(1, len(steps)):
        at = m_of_b(b_bar - STEP_BARS * (len(steps) - i))
        for band in ("mid", "high"):
            mx.ramp(inn, band, at - 1, at, steps[i - 1], steps[i])
    # the bass swap on the one
    mx.ramp(out, "low", S, S + 1, 0.0, KILL, curve="amp")
    mx.ramp(inn, "low", S, S + 1, KILL, 0.0, curve="amp")
    # A's steps out
    prev = 0.0
    for bars, level in a_steps:
        at = m_of_b(b_bar + bars)
        for band in ("mid", "high"):
            mx.ramp(out, band, at - 1, at, prev, level)
        prev = level
    target = B.bpm / ratio
    bo = (B.analysis.get("markers") or {}).get("bass_out")
    room = (bo["bar"] - b_bar) * 4 / ratio if bo else None
    ev = lambda m: m.clock.ramp_to(target, S, tempo_ramp_beats(m.clock.bpm, target, room))  # noqa: E731
    ev.plan_id = pid
    mx.at(S, ev)
    return TransitionPlan("swap", out, inn, S, b_start_m, a_stop, a_bar, b_bar, b_start,
                          overlap, ratio, stretch, target, pid)


def _plan_cut(mx, out, inn, B, now, mode, extra_bars, lim, master_of_a_bar, a_bar_at):
    dA, dB = mx.decks[out], mx.decks[inn]
    A = dA.track
    a_end_bar = _n_bars(A)
    if mode == "now":
        a_bar = next_phrase_bar(A, a_bar_at(lim))
    else:
        a_bar = prev_phrase_bar(A, _marker_bar(A, "mix_out", "bass_out", default=a_end_bar)
                                or 0) + extra_bars
        if master_of_a_bar(a_bar) < lim:
            a_bar = next_phrase_bar(A, a_bar_at(lim))
    a_bar = min(a_bar, a_end_bar)
    S = master_of_a_bar(a_bar)
    b_bar = 0
    mx.clear_deck(inn)
    mx.clear_deck(out)
    dB.load(B, master_beat=S, track_beat=B.bar_beat(b_bar), ratio=1.0)
    dB.start_master = S
    dA.stop_master = S
    pid = next(_ids)
    for band in ("low", "mid", "high"):
        dA.eq_db[band] = 0.0
        dB.eq_db[band] = 0.0
        mx.ramp(out, band, S - 1, S, 0.0, KILL)
    # the clock jumps to B's tempo on the one
    ev = lambda m: m.clock.ramp_to(B.bpm, S, 1e-6)  # noqa: E731
    ev.plan_id = pid
    mx.at(S - 1e-6, ev)
    return TransitionPlan("cut", out, inn, S, S, S, a_bar, b_bar, b_bar, 0, 1.0,
                          dA.track.bpm / dA.ratio / B.bpm - 1.0, B.bpm, pid)


def cancel_plan(mx: Mixer, plan: TransitionPlan) -> bool:
    """Undo a plan before B has started to be heard. False if it is too late."""
    if mx.clock.beat >= plan.b_start_beat:
        return False
    mx.clear_deck(plan.in_deck)
    mx.clear_deck(plan.out_deck)
    mx.decks[plan.in_deck].unload()
    dA = mx.decks[plan.out_deck]
    dA.stop_master = math.inf
    for band in ("low", "mid", "high"):
        dA.eq_db[band] = 0.0
    mx.events = [e for e in mx.events if getattr(e[1], "plan_id", None) != plan.id]
    return True


def plan_bass_swap(mx: Mixer, A: Track, B: Track, **kw) -> TransitionPlan:
    """Original test setup: A from the start on deck A, B on deck B."""
    mx.decks["A"].load(A, master_beat=0.0, track_beat=0.0)
    return plan_transition(mx, "A", "B", B, now=None, **kw)
