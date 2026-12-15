"""Structure: features per beat, bass curve, downbeats, phrases, mix points."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .beatgrid import BeatGrid
from .spectral import fft_frequencies, mel_filters, power_chunks, power_to_db

N_FFT = 4096           # 5.4 Hz per bin at 22050 Hz
HOP = 256              # 11.6 ms
BASS_LO, BASS_HI = 40.0, 150.0
TAIL = (0.40, 0.95)    # part of the beat counted as "after the kick"

MIN_BASS_RUN = 8       # bars
MIN_BREAKDOWN = 4      # bars
BASS_FULL = -4.0       # dB rel. the track's bass peak (95th percentile)
NOVELTY_DB = 10.0      # weight of timbre novelty in the downbeat choice (dB equivalent)
START_KICK_DB = 40.0   # support for a kick right at the start being a downbeat
PHRASE_KEEP = 0.85     # share of the changes required for 8-bar phrases
PHRASE_MIN_EVENTS = 6  # at least this many changes on 4-bar boundaries
QUIET_BAR_DB = 15.0    # a bar this far below the track's median level counts as silence
FULL_BAR_DB = 6.0      # the first bar within this of the median is where the music is in
BASS_IN_TOL = 2.0      # dB below the bass section's own level that counts as its entry
BASS_KEEP = -9.0       # dB, hysteresis: the section continues while the bass stays above
BASS_OUT_DROP = 5.0   # dB below the bass section's level (75th percentile): the bass has gone (kick outro)
MIN_BASS_TAIL = 4     # bars in a row to count
BASS_RUN_MEDIAN = -4.0  # dB: the bass section's median to count as real bass (not intro)
# MAIN (bass_in): the first phrase start where the tonal bass (between the kicks)
# is within MAIN_TOL dB of its full level (90th percentile) over MAIN_BARS bars.
# Measured against Cactus's 42 corrected tracks: the swap lands right in 15
# (the bass-level rule before: 8), the same with the setting chosen without the track.
MAIN_TOL, MAIN_BARS = 2.0, 4
# OUTRO (bass_out): where the content ends and only DJ beats, a fade-out or the
# end follow. The phrase start (or OUT) where the mid band (melody, lead) of the
# OUTRO_BEFORE bars before lies furthest above every OUTRO_WIN-bar stretch after
# it, up to OUT. At OUT itself the level after counts as at least OUTRO_TAIL dB
# (rel. the 90th percentile). 47 corrected tracks: swap right in 24 (before: 10).
OUTRO_BEFORE, OUTRO_WIN, OUTRO_TAIL = 16, 8, -4.0
# MAIN and OUTRO move at most this many bars from where the bass rules put them
# (Cactus's corrections: never more than 32). Further is a track the rules do not
# fit (breakbeat, minimal: the tonal bass or the mid band never settles); the
# bass rules' marker stays.
MARKER_MAX_MOVE = 32


@dataclass
class BeatFeatures:
    times: np.ndarray        # beat times (s), beat k = grid.offset + k*P, k >= 0
    bass_tail_db: np.ndarray # low band energy after the kick, per beat
    bass_harm_db: np.ndarray # harmonic low band energy (HPSS), per beat
    bass_db: np.ndarray      # combined bass curve, per beat
    rms_db: np.ndarray       # overall level per beat
    kick: np.ndarray         # the kick's onset strength on the beat (low band)
    onset: np.ndarray        # onset strength on the beat (all bands)
    mel: np.ndarray          # (n_beats, n_mels) log-mel per beat


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def beat_features(y: np.ndarray, sr: int, grid: BeatGrid, onset_env: np.ndarray,
                  low_env: np.ndarray, onset_fps: float, warp=None) -> BeatFeatures:
    """warp: function straight grid -> real beat times (the beat map), so that
    the bars follow the music even when the tempo changes."""
    duration = len(y) / sr
    times = grid.beat_times(duration)
    if warp is not None:
        times = warp(times)
    times = times[times + grid.period <= duration + 1e-6]
    P = grid.period

    freqs = fft_frequencies(sr, N_FFT)
    fps = sr / HOP
    band = (freqs >= BASS_LO) & (freqs <= BASS_HI)
    top = int(np.searchsorted(freqs, 320))
    mel_fb = mel_filters(sr, N_FFT, 40, fmax=11000)
    low_parts, slow_parts, tot_parts, mel_parts = [], [], [], []
    for _, S in power_chunks(y, N_FFT, HOP):
        low_parts.append(S[band].sum(axis=0))
        slow_parts.append(S[:top])
        tot_parts.append(S.sum(axis=0))
        mel_parts.append(mel_fb @ S)
    low = np.concatenate(low_parts)
    Slow = np.concatenate(slow_parts, axis=1)
    total = np.concatenate(tot_parts)
    mel = power_to_db(np.concatenate(mel_parts, axis=1))

    # HPSS in the low band: harmonic part = notes that sustain (bass), not the
    # kick's short attack. Only up to ~320 Hz, for speed.
    harm = median_filter(Slow, size=(1, 31), mode="nearest")
    perc = median_filter(Slow, size=(9, 1), mode="nearest")
    mask = harm ** 2 / (harm ** 2 + perc ** 2 + 1e-20)
    low_h = (Slow * mask)[band[:top]].sum(axis=0)
    del Slow, harm, perc, mask

    n = len(times)
    tail = np.zeros(n); harmb = np.zeros(n); rms = np.zeros(n)
    kick = np.zeros(n); onset = np.zeros(n); melb = np.zeros((n, mel.shape[0]))
    for i, t in enumerate(times):
        # the first beat can be just before 0 s: negative indices give empty
        # slices and NaN, which would then spoil the percentiles for the whole track
        a = max(0, int(t * fps)); b = max(a + 1, int((t + P) * fps))
        ta = max(0, int((t + TAIL[0] * P) * fps)); tb = max(ta + 1, int((t + TAIL[1] * P) * fps))
        tail[i] = np.median(low[ta:tb]) if tb <= len(low) else 0
        harmb[i] = low_h[a:b].mean() if b <= len(low_h) else 0
        rms[i] = total[a:b].mean() if b <= len(total) else 0
        melb[i] = mel[:, a:b].mean(axis=1) if b <= mel.shape[1] else mel[:, -1]
        # strongest onset within ±1/16 beat
        oa = max(0, int((t - P / 16) * onset_fps)); ob = int((t + P / 16) * onset_fps) + 1
        kick[i] = low_env[oa:ob].max(initial=0)
        onset[i] = onset_env[oa:ob].max(initial=0)

    tail_db, harm_db = _db(tail), _db(harmb)
    bass_db = _db(0.5 * (tail + harmb))
    return BeatFeatures(times=times, bass_tail_db=tail_db, bass_harm_db=harm_db,
                        bass_db=bass_db, rms_db=_db(rms), kick=kick, onset=onset, mel=melb)


def novelty(feat: np.ndarray, half: int) -> np.ndarray:
    """Difference between the mean of `half` beats before and after each beat."""
    n = len(feat)
    c = np.cumsum(np.vstack([np.zeros(feat.shape[1]), feat]), axis=0)
    out = np.zeros(n)
    for b in range(half, n - half + 1):
        before = (c[b] - c[b - half]) / half
        after = (c[b + half] - c[b]) / half
        out[b] = np.linalg.norm(after - before)
    return out


def _feature_matrix(bf: BeatFeatures) -> np.ndarray:
    m = bf.mel - bf.mel.mean(axis=0)
    m = m / (m.std() + 1e-9)
    bass = (bf.bass_db - bf.bass_db.mean()) / (bf.bass_db.std() + 1e-9)
    return np.hstack([m, 3 * bass[:, None]])


def sustained_change(bf: BeatFeatures, half: int = 2) -> np.ndarray:
    """Change per beat: bass and level difference (dB) between `half` beats after
    and `half` beats before the beat. Short windows give the right beat even when
    the bass rings on into the next beat; the floor in downbeat_and_phrase removes fills."""
    b, r = bf.bass_db, bf.rms_db
    n = len(b)
    cb = np.concatenate([[0], np.cumsum(b)]); cr = np.concatenate([[0], np.cumsum(r)])
    ch = np.zeros(n)
    for i in range(half, n - half + 1):
        ch[i] = (abs((cb[i + half] - cb[i]) - (cb[i] - cb[i - half]))
                 + 0.5 * abs((cr[i + half] - cr[i]) - (cr[i] - cr[i - half]))) / half
    return ch


def _local_peaks(x: np.ndarray, floor: float = 0.0) -> np.ndarray:
    p = np.zeros_like(x)
    for i in range(1, len(x) - 1):
        if x[i] >= x[i - 1] and x[i] >= x[i + 1] and x[i] > floor:
            p[i] = x[i]
    return p


def entries(x: np.ndarray, floor: float = 6.0, min_run_beats: int = 16) -> np.ndarray:
    """Structural entries per beat (dB) in a per-beat level curve: where the level
    rises and then stays for at least `min_run_beats` beats.

    Sections are found with the same hysteresis as the bass (BASS_FULL/BASS_KEEP
    rel. the curve's 95th percentile). The entry is placed on the first beat (±3
    around the section start) that reaches the section's level. Shorter figures
    within the bar do not count. The track's first 8 beats do not count (start
    from silence)."""
    n = len(x)
    rel = x - np.percentile(x, 95)
    sm = median_filter(rel, size=3, mode="nearest")
    keep = sm > BASS_KEEP
    out = np.zeros(n)
    for s0, s1 in _runs(keep):
        if s1 - s0 < min_run_beats or sm[s0:s1].max() < BASS_FULL:
            continue
        level = np.median(x[s0 + 2:min(s1, s0 + 10)]) if s1 - s0 > 4 else x[s0]
        for i in range(max(4, s0 - 3), min(n, s0 + 4)):
            if x[i] >= level - 3:
                rise = level - np.median(x[i - 4:i])
                if i >= 8 and rise >= floor:
                    out[i] = rise
                break
    return out


def bass_rises(bf: BeatFeatures) -> np.ndarray:
    return entries(bf.bass_db)


# mel bands (40 bands up to 11 kHz) grouped into instrument registers
BAND_GROUPS = {"lowmid": (6, 16), "mid": (16, 28), "treble": (28, 40)}


def all_entries(bf: BeatFeatures) -> dict[str, np.ndarray]:
    out = {"bass": bass_rises(bf)}
    for name, (a, b) in BAND_GROUPS.items():
        out[name] = entries(bf.mel[:, a:b].mean(axis=1))
    return out


def downbeat_and_phrase(bf: BeatFeatures, force_downbeat: int | None = None,
                        start_beat: int | None = None):
    """Choose which of the 4 beats is the downbeat, and which bar starts a phrase.

    Main signal: sharp bass entries. They nearly always land on a downbeat,
    sometimes a beat early (pickup, bass slide), which counts at half weight. The
    bass's exits ring out and are too blurred. Timbre novelty (mel) decides when
    there are no entries, e.g. when the bass fades in slowly.
    """
    E = all_entries(bf)
    R = E["bass"] * 2 + sum(v for k, v in E.items() if k != "bass")
    F = _feature_matrix(bf)
    nov = _local_peaks(novelty(F, 4) + novelty(F, 16))

    # Score in dB units: entries on the beat, half weight for the beat before
    # (pickup), timbre novelty at low weight, and strong support if the track
    # starts straight on a kick on a beat (that kick is nearly always a downbeat).
    r4 = np.array([R[k::4].sum() for k in range(4)])
    n4 = np.array([nov[k::4].sum() for k in range(4)])
    n4 = n4 / (n4.sum() + 1e-9)
    db_scores = np.array([r4[k] + 0.5 * r4[(k - 1) % 4] for k in range(4)]) + NOVELTY_DB * n4
    if start_beat is not None:
        db_scores[start_beat % 4] += START_KICK_DB
    db_scores[0] += 1.0       # for a completely even case
    d = int(np.argmax(db_scores)) if force_downbeat is None else force_downbeat % 4

    # Phrase phase in bars (from the first downbeat): entries on the downbeat or
    # the beat before, plus timbre novelty at low weight.
    nbar = (len(R) - d) // 4
    def at_bar(x, i, lo=-1, hi=1):
        return x[max(0, d + 4 * i + lo):d + 4 * i + hi].max(initial=0)
    nov_n = nov / (nov.max() + 1e-9) * (R.max() if R.max() > 0 else 1.0)
    bar_w = np.array([at_bar(R, i) + 0.3 * at_bar(nov_n, i, 0, 1) for i in range(nbar)])
    # Near-silent bars (the fade into silence at the end, gaps) start nothing:
    # the change into silence is an exit, and must not set the phrase phase
    if nbar:
        p = 10 ** (np.asarray(bf.rms_db, float) / 10)
        bar_db = 10 * np.log10(np.array([p[d + 4 * i:d + 4 * i + 4].mean() for i in range(nbar)]) + 1e-12)
        med = np.median(bar_db)
        bar_w[bar_db < med - QUIET_BAR_DB] = 0.0
        # where the music reaches full level (from silence or a quiet intro)
        # nearly always starts a phrase: as strong as the strongest change
        full = np.nonzero(bar_db >= med - FULL_BAR_DB)[0]
        if len(full) and bar_w.max() > 0:
            bar_w[full[0]] += bar_w.max()
    # Phrase length and phase. First the best phase in a 4-bar grid. The phrase
    # becomes 8 bars only if there are enough changes and nearly all of them are
    # on the same half; otherwise 4 (safest, and tracks often change their mind).
    ph_scores = np.array([bar_w[k::4].sum() for k in range(4)])
    ph_scores[0] *= 1.10
    o = int(np.argmax(ph_scores))
    L = 4
    aligned = bar_w[o::4]
    n_events = int((aligned > 0.25 * (aligned.max() + 1e-9)).sum())
    halves = [bar_w[o + k * 4::8].sum() for k in (0, 1)]
    if n_events >= PHRASE_MIN_EVENTS and max(halves) >= PHRASE_KEEP * aligned.sum():
        o = o + 4 * int(np.argmax(halves))
        L = 8
    o = o % L
    phrase_bars = L

    def conf(x):
        sx = np.sort(x)
        return float((sx[-1] - sx[-2]) / (sx[-1] + 1e-9))

    # bar_w: how strongly each bar (from downbeat d) starts something new; the
    # editor shows it and scores the phrase alternatives with it
    return d, o, phrase_bars, conf(db_scores), conf(ph_scores), bar_w


# ---------------------------------------------------------------- markers

def _runs(flags: np.ndarray):
    """[(start, end_excl)] for contiguous True."""
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i)); start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def _otsu(x: np.ndarray) -> float:
    x = np.sort(x)
    best, thr = -1, x[len(x) // 2]
    for i in range(1, len(x)):
        w0, w1 = i / len(x), 1 - i / len(x)
        v = w0 * w1 * (x[:i].mean() - x[i:].mean()) ** 2
        if v > best:
            best, thr = v, 0.5 * (x[i - 1] + x[i])
    return float(thr)


def bars_from_beats(bf: BeatFeatures, downbeat: int):
    """Mean per bar (power, then dB). Bar k starts on beat downbeat + 4k."""
    nb = (len(bf.times) - downbeat) // 4
    idx = downbeat + 4 * np.arange(nb)

    def pw(db):
        p = 10 ** (db / 10)
        return 10 * np.log10(np.array([p[i:i + 4].mean() for i in idx]) + 1e-12)

    return {
        "beat_index": idx,
        "start": bf.times[idx],
        "bass_db": pw(bf.bass_db),
        "rms_db": pw(bf.rms_db),
        "kick": np.array([bf.kick[i:i + 4].mean() for i in idx]),
        "onset": np.array([bf.onset[i:i + 4].mean() for i in idx]),
        # for MAIN and OUTRO: plain means of the dB values
        "harm_db": np.array([bf.bass_harm_db[i:i + 4].mean() for i in idx]),
        "mid_db": np.array([bf.mel[i:i + 4, n // 6:2 * n // 3].mean() for i in idx])
        if (n := bf.mel.shape[1]) else np.zeros(nb),
    }




STEADY_MIN = 2.0       # 16th-note onsets / in-between: steady tempo from
STEADY_WIN, STEADY_NEED = 8, 6   # at least 6 of 8 bars ahead


def bar_sync(env: np.ndarray, fps: float, beat_times: np.ndarray, beat_index) -> np.ndarray:
    """Per bar: how well the onsets follow the grid. Mean of the onset curve's
    peak (±17 ms) on the bar's 16 sixteenths divided by the same measure midway
    between them. A steady tempo gives clearly over 1; a drum intro in a loose
    tempo (Goodmen) or a beatless sound is around 1."""
    env = np.maximum(env, 0.0)
    bt = np.asarray(beat_times, float)
    w = int(round(0.017 * fps))
    out = []
    for b0 in beat_index:
        on, off = [], []
        for q in range(16):
            for lst, o in ((on, 0.0), (off, 0.5)):
                x = b0 + (q + o) / 4
                k = int(np.floor(x))
                if k + 1 >= len(bt):
                    continue
                t = bt[k] + (x - k) * (bt[k + 1] - bt[k])
                i = int(round(t * fps))
                if i - w >= 0 and i + w + 1 <= len(env):
                    lst.append(env[i - w:i + w + 1].max())
        out.append(np.mean(on) / (np.mean(off) + 1e-9) if on and off else 0.0)
    return np.array(out)


PHRASE_BARS = 8        # phrase length unless corrected (Cactus's corrections: never 4)
PHRASE_RESET = 2.0     # cost of re-phasing the phrase grid, in units of a strong change
PHRASE_OFF = 0.15      # cost of a change off the phrase grid (per unit of change)
PHRASE_FLOOR = 0.2     # a strong change is at least this share of the track's strongest
PHRASE_WEAK = 0.2      # changes below this (in units of a strong change) count for nothing
PHRASE_JUMP = 0.6      # the grid re-phases only on a bar with at least this much change


def phrase_grid(change, L: int = PHRASE_BARS, anchors=(), reset: float = PHRASE_RESET,
                floor: float = PHRASE_FLOOR, thresh: float = PHRASE_WEAK,
                jump_min: float = PHRASE_JUMP, settle: bool = True, start: int = 0) -> list[int]:
    """Phrase starts (bars) for a track whose phrases may re-phase.

    Tracks often start with an odd intro, and a section in the middle may have
    an odd length, so that the main phrase moves to another place in the grid.
    The phase counts up one per bar (Viterbi): a bar with a strong change scores
    on a phrase start (less on the half and quarter phrase), off the grid it
    costs a little, and jumping to a new phrase start costs `reset` (in units of
    the track's strong changes, the 90th percentile), and happens only on a bar
    that changes (where the new section starts). anchors: bars that are
    phrase starts (corrections). change: per bar, as bar_w / bars["change"].
    start: the bar where the music starts (no grid of its own before it).
    After a re-phasing the new phase must last a whole phrase before the next
    (Body Rock: strong changes on bars 7 and 16 are not two odd sections).
    Measured against Cactus's corrections (tools/phrase_eval.py, 91 tracks): bass
    in on a phrase start 24 -> 31 of 43, bass out 14 -> 27 of 48 (28 -> 37 within
    a bar), his phrase starts 9 -> 16 of 20, about one re-phasing per track."""
    w = np.asarray(change, float)
    nb = len(w)
    if nb == 0:
        return [0]
    pos = w[w > 0]
    # a strong change: the 90th percentile, but at least `floor` of the strongest
    # (a track with few changes: its small ones are noise)
    w = w / (max(np.percentile(pos, 90), floor * w.max()) if len(pos) else 1.0)
    # weak changes count for nothing: many of them (a repeating pattern) would
    # otherwise outweigh the one change where the track really starts
    w = np.maximum(w - thresh, 0.0)
    # before the music starts (mix in / rhythm) the grid means nothing: changes
    # there count for nothing and it does not re-phase there; it runs back
    # from the phrases after it (Channel X: the strongest change is in the intro)
    w[:max(0, int(start))] = 0.0
    gain = np.full(L, -PHRASE_OFF)
    gain[0] = 1.0
    gain[4:L:4] = 0.2
    if L >= 8:
        gain[L // 2] = 0.5
    forced = {int(b) for b in anchors if 0 <= b < nb}
    neg = -1e18
    # state = (settled, phase): after a re-phase the new phrase must run a whole
    # phrase before the grid may re-phase again (two strong changes 9 bars apart
    # are not two odd sections); a hand-set start may always re-phase
    ph = np.arange(L)
    score = np.full((2, L), neg)
    score[0 if settle else 1] = gain * w[0]          # any starting phase (odd intros)
    if 0 in forced:
        score[:, 1:] = neg
    back = np.zeros((nb, 2, L, 2), np.int32)         # previous (settled, phase)
    prev_p = (ph - 1) % L
    for b in range(1, nb):
        new = np.full((2, L), neg)
        bk = np.zeros((2, L, 2), np.int32)
        # phase p-1 -> p; reaching phase 0 completes a phrase: settled
        new[1] = score[1, prev_p]
        bk[1, :, 0], bk[1, :, 1] = 1, prev_p
        new[0] = score[0, prev_p]
        bk[0, :, 0], bk[0, :, 1] = 0, prev_p
        if score[0, L - 1] > new[1, 0]:
            new[1, 0] = score[0, L - 1]
            bk[1, 0] = (0, L - 1)
        new[0, 0] = neg
        # re-phase: a new phrase starts here (fresh)
        if w[b] >= jump_min or b in forced:
            src = score if b in forced else score[1:2]
            k = int(np.argmax(src))
            si, pi = divmod(k, L)
            si = si if b in forced else 1
            cand = src.flat[k] - reset
            if cand > max(new[0, 0], new[1, 0]):
                new[0, 0] = cand
                bk[0, 0] = (si, pi)
        score = new + gain * w[b]
        back[b] = bk
        if b in forced:
            score[:, 1:] = neg
    si, p = divmod(int(np.argmax(score)), L)
    phases = np.zeros(nb, int)
    for b in range(nb - 1, -1, -1):
        phases[b] = p
        si, p = back[b, si, p]
    out = [b for b in range(nb) if phases[b] == 0]
    if (phases[-1] + 1) % L == 0:
        out.append(nb)                           # the track ends on a phrase boundary
    return out


def legacy_phrase_anchor(change, offset: int, m: int) -> int | None:
    """The older phrase correction (phrase_offset_bars, mod the phrase length m then)
    as one phrase start: the main phrase starts on a bar ≡ offset (mod m); take
    the strongest change in the first half of the track there."""
    o = int(offset) % m
    cand = [b for b in range(o, max(o + 1, len(change) // 2), m) if b < len(change)]
    return max(cand, key=lambda b: (change[b], -b)) if cand else None


def main_start(harm_db, phrase_start, mix_in, fallback):
    """MAIN: where the track takes over (see MAIN_TOL)."""
    h = np.asarray(harm_db, float)
    h = h - np.percentile(h, 90)
    nb = len(h)
    for c in range(int(mix_in), nb - MAIN_BARS + 1):
        if phrase_start[c] and h[c:c + MAIN_BARS].mean() >= -MAIN_TOL:
            return c if fallback is None or c <= fallback + MARKER_MAX_MOVE else fallback
    return fallback


def outro_start(mid_db, phrase_start, mix_in, mix_out, fallback):
    """OUTRO: where the content ends (see OUTRO_BEFORE)."""
    f = np.asarray(mid_db, float)
    f = f - np.percentile(f, 90)
    nb = len(f)
    mo = int(min(mix_out, nb))
    cands = [c for c in range(int(mix_in) + OUTRO_BEFORE, mo) if phrase_start[c]] + [mo]
    if mo < 1:
        return fallback
    best, pick = None, fallback
    for c in cands:
        if c < mo:
            w = min(OUTRO_WIN, mo - c)
            cs = np.concatenate([[0.0], np.cumsum(f[c:mo])])
            after = float(((cs[w:] - cs[:-w]) / w).max())
        else:               # no outro of its own: what follows OUT
            after = max(float(f[c:].mean()) if c < nb else OUTRO_TAIL, OUTRO_TAIL)
        score = float(f[max(0, c - OUTRO_BEFORE):c].mean()) - after
        if best is None or score > best:
            best, pick = score, c
    if fallback is not None and pick < fallback - MARKER_MAX_MOVE:
        return fallback
    return pick


def find_markers(bars: dict, phrase_starts, phrase_bars: int, bar_seconds: float,
                 duration: float, no_fade: bool = False, force_fade: int | None = None):
    """phrase_starts: the bars where a phrase starts (phrase_grid).
    no_fade: a correction says the track has no fade-out. force_fade: a
    correction puts the fade-out start on this bar (mix out and bass out follow it)."""
    nb = len(bars["start"])
    bass = bars["bass_db"] - np.percentile(bars["bass_db"], 95)
    rms = bars["rms_db"] - np.percentile(bars["rms_db"], 95)
    # Hysteresis: a bass section must at some point reach BASS_FULL (near the
    # track's bass peak) and extends backwards/forwards as long as the level is
    # above BASS_KEEP. Drum breaks without bass (−7…−10 dB) and quiet intros do
    # not count, and a bass that fades in starts where it has become fairly strong.
    thr = BASS_KEEP
    keep = (bass > BASS_KEEP) & (rms > -20)
    keep = median_filter(keep.astype(int), size=3, mode="nearest").astype(bool)
    on = np.zeros(nb, bool)
    for a_, b_ in _runs(keep):
        if bass[a_:b_].max() >= BASS_FULL:
            on[a_:b_] = True

    starts = set(int(b) for b in phrase_starts)
    phrase_start = [i in starts for i in range(nb)]

    def marker(bar):
        if bar is None:
            return None
        bar = int(max(0, min(nb, bar)))
        t = bars["start"][bar] if bar < nb else bars["start"][-1] + bar_seconds
        return {"bar": bar, "time": round(max(0.0, float(t)), 3),
                "phrase_start": bar in starts}

    # rhythm: a clear kick, or clear onsets on the beats, compared with the track's normal level.
    # Locally (±16 bars) and globally: a track with a weaker kick in the normal
    # parts than in the climax (Love is Everywhere) still has rhythm there, but
    # breaks and quiet intros (low globally too) do not count.
    from scipy.ndimage import percentile_filter

    def rel(x, gthr, lthr):
        g = x / (np.percentile(x, 90) + 1e-9)
        loc = x / (percentile_filter(x, 75, size=33, mode="nearest") + 1e-9)
        return (g > gthr) & (loc > lthr)
    kick_rel = bars["kick"] / (np.percentile(bars["kick"], 90) + 1e-9)
    onset_rel = bars["onset"] / (np.percentile(bars["onset"], 90) + 1e-9)
    # the local rule only adds rhythm, it never removes it
    rhythm = ((kick_rel > 0.35) | (onset_rel > 0.5)
              | rel(bars["kick"], 0.15, 0.5) | rel(bars["onset"], 0.25, 0.6)) & (rms > -24)
    rhythm = median_filter(rhythm.astype(int), size=3, mode="nearest").astype(bool)
    rruns = [r for r in _runs(rhythm) if r[1] - r[0] >= 4]
    rhythm_in = rruns[0][0] if rruns else 0
    mix_in = rhythm_in
    # "in": where the track's steady tempo starts, even without drums
    # (Jaydee, Coldcut, Eva Simons: 0). A drum intro in a loose tempo does not
    # count (Goodmen). Falls back to the first rhythm.
    if "sync" in bars:
        ok = (np.asarray(bars["sync"]) >= STEADY_MIN) & (rms > -30)
        for b in range(0, max(0, nb - STEADY_WIN) + 1):
            if ok[b] and ok[b:b + STEADY_WIN].sum() >= STEADY_NEED:
                mix_in = b
                break
        # in sits on a phrase start: move forward to the next one (Natural Born
        # Chillers: bar 6 -> 8, where the beat starts). The track's start (bar 0)
        # stays: you can always start there.
        for k in range(mix_in, min(nb, mix_in + phrase_bars) if mix_in > 0 else 0):
            if phrase_start[k]:
                mix_in = k
                break
    last_rhythm = rruns[-1][1] if rruns else nb

    # Bass sections that count for the bass swap: at least MIN_BASS_RUN bars with
    # bass AND rhythm. A beatless bass intro (pads + bass) belongs to the intro.
    groove = on & rhythm
    runs = [r for r in _runs(groove) if r[1] - r[0] >= MIN_BASS_RUN]
    bass_in = bass_out = None
    if runs:
        bass_out = runs[-1][1]
        # Outro with only a kick (Guyver): the bass drops 5–9 dB but stays above
        # BASS_KEEP. The bass swap should happen where the bass leaves its own level.
        # The level is taken over the whole bass section (on), not just the groove:
        # the local rhythm rule can cut the groove where the outro's kick gets stronger.
        a_ = bass_out - 1
        while a_ > 0 and on[a_ - 1]:
            a_ -= 1
        level = np.percentile(bass[a_:bass_out], 75)
        low = median_filter(bass[a_:bass_out], size=3, mode="nearest") < level - BASS_OUT_DROP
        k = bass_out - a_
        while k > 0 and low[k - 1]:
            k -= 1
        if bass_out - (a_ + k) >= MIN_BASS_TAIL and k >= MIN_BASS_RUN:
            bass_out = a_ + k
    # bass_in: where the bass reaches its own level (75th percentile of the
    # section's first 32 bars, minus BASS_IN_TOL), not where a weaker pre-bass
    # starts (George F, Rez, Technohead, Biochip). Exception: if the bass emerges
    # from silence, the emergence counts even if the level grows afterwards (Starlight).
    keep_runs = _runs(median_filter(((bass > BASS_KEEP) & (rms > -20)).astype(int),
                                    size=3, mode="nearest").astype(bool))
    full_runs = [(a_, b_) for a_, b_ in keep_runs
                 if b_ - a_ >= MIN_BASS_RUN and bass[a_:b_].max() >= BASS_FULL]
    # A weaker bass intro (Deep Dish: −5 dB for 55 bars, break, then −1 dB)
    # does not count as bass in if a later section is clearly stronger.
    strong = [r for r in full_runs if np.median(bass[r[0]:r[1]]) >= BASS_RUN_MEDIAN]
    if strong:
        full_runs = [r for r in full_runs if r[0] >= strong[0][0]]
    for a_, b_ in full_runs:
        level = np.percentile(bass[a_:min(b_, a_ + 32)], 75)
        cands = []
        if a_ >= 2 and bass[a_ - 2:a_].max() < -15 and bass[a_] >= -7:
            cands.append(a_)
        for i in range(a_, b_ - MIN_BASS_RUN + 1):
            if bass[i] >= level - BASS_IN_TOL:
                cands.append(i)
                break
        for i in sorted(cands):
            if rhythm[i:i + MIN_BASS_RUN].mean() >= 0.75:
                bass_in = i
                break
        if bass_in is not None:
            break

    # in is never after bass in (the phrase shift could otherwise pass it)
    if bass_in is not None and mix_in > bass_in:
        mix_in = bass_in

    # fade-out: walk back from the end while the level falls steadily (small
    # bumps, up to 6 dB, are allowed when the level is already below normal). The fade
    # starts on the bar before the decline (often a phrase start with a cymbal). A
    # track that ends in the middle of the fade also counts, if the level has fallen
    # at least 6 dB. (Also catches quiet outros that end abruptly; mix_out then lands before them.)
    fade_start = None
    level = np.percentile(rms, 50)
    k = nb - 1
    while k > 0 and (rms[k - 1] > rms[k] + 0.2
                     or (rms[k - 1] > rms[k] - 6 and rms[k - 1] < level - 2)):
        k -= 1
    # start at the last bar with a normal level (otherwise the walk follows a
    # calmer outro backwards, e.g. Natural Born Chillers)
    normal = np.nonzero(rms[k:] >= level - 1.5)[0]
    k = k + int(normal[-1]) if len(normal) else k
    mid_bars = np.sum((rms[k + 1:] < level - 2) & (rms[k + 1:] > level - 20))
    # mid_bars: a fade has bars at a middle level; an abrupt end does not
    # no_fade: a correction says the track has no fade-out
    if not no_fade and nb - k >= 5 and rms[k] - rms[-1] >= 6 and rms[-1] < level - 6 and mid_bars >= 3:
        fade_start = k
        # the fade usually starts on a phrase start: move at most one bar back to it
        if not phrase_start[k] and k > 0 and phrase_start[k - 1]:
            fade_start = k - 1
    if force_fade is not None:
        fade_start = int(min(max(force_fade, 0), nb - 1))
    mix_out = min(last_rhythm, fade_start) if fade_start is not None else last_rhythm
    if bass_out is not None:
        mix_out = max(mix_out, min(bass_out, nb)) if fade_start is None else mix_out
        bass_out = min(bass_out, mix_out)   # the bass is not counted into a fade-out

    if "harm_db" in bars and nb:
        bass_in = main_start(bars["harm_db"], phrase_start, mix_in, bass_in)
        bass_out = outro_start(bars["mid_db"], phrase_start, mix_in, mix_out, bass_out)

    breakdowns = []
    if bass_in is not None and bass_out is not None:
        for a, b in _runs(~on):
            if a > bass_in and b < bass_out and b - a >= MIN_BREAKDOWN:
                breakdowns.append({"start": marker(a), "end": marker(b),
                                   "bars": int(b - a)})

    markers = {
        "mix_in": marker(mix_in),
        "bass_in": marker(bass_in),
        "bass_out": marker(bass_out),
        "mix_out": marker(mix_out),
        "fade_start": marker(fade_start),
    }
    if force_fade is not None:
        markers["fade_start"]["manual"] = True
    return {
        "rhythm_in": int(rhythm_in),
        "markers": markers,
        "breakdowns": breakdowns,
        "bass_threshold_db": thr,
        "bass_on": on,
        "bass_rel_db": bass,
        "rms_rel_db": rms,
        "phrase_start": phrase_start,
        "kick_rel": kick_rel,
        "onset_rel": onset_rel,
    }
