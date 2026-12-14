"""Beat grid with a fixed tempo: exact BPM + offset, fitted to the onsets of the whole track.

Method:
1. Onset strength curve with fine time resolution.
2. Coarse BPM from autocorrelation, within a dance music range.
3. Fine search: for each candidate period the onset curve is folded modulo the
   period. The right period gives a sharp peak in the fold (all beats land in
   the same phase). The peak's position gives the phase (offset).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spectral import autocorrelate, mel_filters, power_chunks

HOP = 128              # 5.8 ms at 22050 Hz
BPM_MIN, BPM_MAX = 80.0, 185.0
PREFERRED_BPM = 135.0
N_PHASE_BINS = 256


@dataclass
class BeatGrid:
    bpm: float
    offset: float          # time (s) of beat 0; beat k is at offset + k*period
    confidence: float      # sharpness of the fold peak, 0–1
    candidates: list       # [(bpm, score)] for debugging

    @property
    def period(self) -> float:
        return 60.0 / self.bpm

    def beat_times(self, duration: float, tol: float = 0.03) -> np.ndarray:
        """Every beat in the track. A beat up to `tol` s before zero is included
        (tracks that start straight on a kick); otherwise the first downbeat is lost."""
        first = self.offset - np.floor((self.offset + tol) / self.period) * self.period
        return np.arange(first, duration, self.period)


def onset_envelopes(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Onset curves: (combined low + full band, low band/kick only)."""
    mel_fb = mel_filters(sr, 1024, 64, fmax=11000)
    parts = []
    for _, P in power_chunks(y, 1024, HOP):
        parts.append(mel_fb @ P)
    mel = np.concatenate(parts, axis=1)
    logm = 10 * np.log10(np.maximum(mel, 1e-10))
    logm = np.maximum(logm, logm.max() - 80)
    flux = np.maximum(0.0, np.diff(logm, axis=1, prepend=logm[:, :1]))
    full = flux.mean(axis=0)
    low = flux[:8].mean(axis=0)          # roughly < 200 Hz

    def detrend(e):
        trend = np.convolve(e, np.ones(64) / 64, mode="same")
        return np.maximum(0.0, e - trend)

    env = full / (full.std() + 1e-9) + low / (low.std() + 1e-9)
    return detrend(env), detrend(low)


def _fold_score(env: np.ndarray, fps: float, period: float, t0: float = 0.0):
    """Fold the curve modulo period. Returns (sharpness, phase in seconds, histogram)."""
    t = np.arange(len(env)) / fps - t0
    phase = (t / period) % 1.0
    bins = (phase * N_PHASE_BINS).astype(int) % N_PHASE_BINS
    hist = np.bincount(bins, weights=env, minlength=N_PHASE_BINS)
    hist = hist / (hist.sum() + 1e-12)
    # smooth a little, circularly, so the peak does not depend on a single bin
    k = np.array([1, 2, 3, 2, 1], float)
    k /= k.sum()
    hs = np.convolve(np.concatenate([hist[-2:], hist, hist[:2]]), k, mode="valid")
    i = int(np.argmax(hs))
    # parabolic interpolation of the peak
    a, b, c = hs[i - 1], hs[i], hs[(i + 1) % N_PHASE_BINS]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    peak_phase = ((i + d + 0.5) / N_PHASE_BINS) % 1.0
    score = hs.max() * N_PHASE_BINS          # 1 = flat, higher = sharper
    return score, peak_phase * period, hs


def _coarse_bpms(env: np.ndarray, fps: float) -> list[float]:
    """Candidate BPMs from the autocorrelation of the onset curve."""
    max_lag = int(fps * 60 / 60)  # down to 60 BPM
    ac = autocorrelate(env, max_lag + 1)
    ac /= ac[0]
    lags = np.arange(len(ac))
    cands = []
    for lag in range(int(fps * 60 / BPM_MAX) - 2, max_lag):
        if 1 <= lag < len(ac) - 1 and ac[lag] > ac[lag - 1] and ac[lag] >= ac[lag + 1]:
            cands.append((ac[lag], 60 * fps / lag))
    cands.sort(reverse=True)
    out = []
    for _, bpm in cands[:8]:
        while bpm < BPM_MIN:
            bpm *= 2
        while bpm > BPM_MAX:
            bpm /= 2
        if all(abs(bpm - o) / o > 0.02 for o in out):
            out.append(bpm)
    return out[:5]


def _refine(env, fps, bpm0, span=0.02, steps=81):
    best = None
    for bpm in np.linspace(bpm0 * (1 - span), bpm0 * (1 + span), steps):
        s, ph, _ = _fold_score(env, fps, 60.0 / bpm)
        if best is None or s > best[0]:
            best = (s, bpm, ph)
    return best


def fit_grid(env: np.ndarray, low_env: np.ndarray, sr: int,
             bpm_hint: float | None = None) -> BeatGrid:
    """bpm_hint: approximate tempo from a correction. Then only ±3 % around it
    is searched, and the choice of tempo family and octave is skipped."""
    fps = sr / HOP
    if bpm_hint:
        cands = [float(bpm_hint)]
    else:
        cands = _coarse_bpms(env, fps)
    if not cands:
        # no clear peak: take the autocorrelation's largest value in the range
        ac = autocorrelate(env, int(fps * 60 / BPM_MIN) + 2)
        lo = int(fps * 60 / BPM_MAX)
        cands = [60 * fps / (lo + int(np.argmax(ac[lo:])))]

    # coarse refinement of every candidate, fine refinement of the best three only
    coarse = [_refine(env, fps, c, span=0.03 if bpm_hint else 0.015, steps=61 if bpm_hint else 31)
              for c in cands]
    coarse.sort(reverse=True)
    results = []
    for s, bpm, ph in coarse[:3]:
        for span in (0.001, 0.0001, 0.00001):
            s, bpm, ph = _refine(env, fps, bpm, span=span, steps=21)
        results.append((s, bpm, ph))
    results += coarse[3:]

    # The fold is almost octave-blind (85 and 170 BPM give the same sharpness).
    # The score therefore picks the tempo family (e.g. 137 vs 91 = 3:2), and
    # within the family the octave closest to PREFERRED_BPM is chosen.
    results.sort(reverse=True)
    best = results[0]
    if bpm_hint:
        bpm = best[1]
    else:
        fam = [best[1] * f for f in (0.25, 0.5, 1, 2, 4)]
        fam = [b for b in fam if BPM_MIN <= b <= BPM_MAX] or [best[1]]
        bpm = min(fam, key=lambda b: abs(np.log(b / PREFERRED_BPM)))
    s, ph, hist = _fold_score(env, fps, 60.0 / bpm)

    # Confidence: the phase should be where the kick hits, not on the offbeat (hi-hat).
    P = 60.0 / bpm
    _, _, lh = _fold_score(low_env, fps, P)
    i0 = int(ph / P * N_PHASE_BINS) % N_PHASE_BINS
    if lh[(i0 + N_PHASE_BINS // 2) % N_PHASE_BINS] > lh[i0]:
        ph = (ph + P / 2) % P
    conf = float((hist.max() - np.median(hist)) / (hist.max() + 1e-12))
    return BeatGrid(bpm=float(bpm), offset=float(ph), confidence=conf,
                    candidates=[(round(float(b), 3), round(float(sc), 3)) for sc, b, _ in results])


def drift(y_env: np.ndarray, fps: float, grid: BeatGrid, window_beats: int = 64):
    """Phase deviation (ms) from the global grid per window of window_beats beats.

    Returns a list [(start time, deviation_ms, sharpness)]. Large or growing
    deviations mean an uneven tempo (e.g. vinyl) or a wrong BPM.
    """
    P = grid.period
    n = len(y_env)
    win = int(window_beats * P * fps)
    out = []
    for a in range(0, max(1, n - win // 2), win):
        seg = y_env[a:a + win]
        if len(seg) < win // 2 or seg.sum() <= 0:
            continue
        t0 = a / fps
        s, ph, _ = _fold_score(seg, fps, P, t0=-t0 if False else 0.0)
        # ph is the phase counted from the segment start; compare with the grid
        expected = (grid.offset - t0) % P
        dev = ((ph - expected + P / 2) % P) - P / 2
        out.append((round(t0, 2), round(dev * 1000, 1), round(float(s), 2)))
    return out


def beat_map(env: np.ndarray, low_env: np.ndarray, fps: float, grid: BeatGrid,
             duration: float, window_beats: int = 32, step_beats: int = 8,
             max_dev: float = 0.125, min_score: float = 3.0):
    """Local phase adjustment of the grid: (beat, deviation in s) every `step_beats` beats.

    For each window of `window_beats` beats the onset curve (full band + kick)
    is folded with the global period. The peak's position relative to the grid
    gives the local deviation. Windows with a weak peak (breakdowns) or a
    deviation larger than `max_dev` beats (offbeat-dominated parts, jumping half
    a beat) are not counted; they are interpolated from their neighbours. The
    result is median filtered.
    """
    P = grid.period
    combo = env / (env.std() + 1e-9) + low_env / (low_env.std() + 1e-9)
    n_beats = int((duration - grid.offset) / P)
    beats, devs = [], []
    for b in range(0, max(1, n_beats - window_beats // 2), step_beats):
        t0 = grid.offset + b * P
        a = int(t0 * fps); e = int((t0 + window_beats * P) * fps)
        seg = combo[max(0, a):min(len(combo), e)]
        if len(seg) < window_beats * P * fps * 0.5:
            continue
        s, ph, _ = _fold_score(seg, fps, P)
        start = max(0, a) / fps
        expected = (grid.offset - start) % P
        dev = ((ph - expected + P / 2) % P) - P / 2
        if s >= min_score and abs(dev) <= max_dev * P:
            beats.append(b + window_beats / 2)
            devs.append(dev)
    if len(devs) < 3:
        return [], []
    devs = np.array(devs)
    # median filter of 5 against single bad measurements
    k = 2
    sm = np.array([np.median(devs[max(0, i - k):i + k + 1]) for i in range(len(devs))])
    return [float(x) for x in beats], [round(float(x), 5) for x in sm]


# ------------------------------------------------------------ kick anchoring

def kick_attacks(y: np.ndarray, sr: int) -> np.ndarray:
    """Times (s) of the kick attacks: where the low band (< 120 Hz) envelope
    reaches half its peak. Zero-phase filters, so the measurement adds no delay
    of its own. Two kicks that should be in time are compared at the same
    point of the attack."""
    from scipy.signal import butter, find_peaks, sosfiltfilt
    lo = sosfiltfilt(butter(4, 120, "low", fs=sr, output="sos"), y)
    hop = max(1, sr // 2000)
    fs = sr / hop
    e = np.abs(lo[:len(lo) // hop * hop]).reshape(-1, hop).max(axis=1)
    e = sosfiltfilt(butter(2, 150, "low", fs=fs, output="sos"), e)
    # Global threshold: anchor on the track's main kicks. (A local threshold
    # finds weak intro kicks but also pads and bass notes that give a wrong phase.)
    pk, _ = find_peaks(e, height=np.percentile(e, 90) * 0.5, distance=int(0.2 * fs))
    att = []
    look = int(0.04 * fs)
    for p in pk:
        a = max(0, p - look)
        seg = e[a:p + 1]
        base = seg.min()
        half = base + 0.5 * (e[p] - base)
        i = int(np.nonzero(seg >= half)[0][0])
        # linear interpolation between samples for better than 0.5 ms resolution
        if i > 0 and seg[i] != seg[i - 1]:
            frac = (half - seg[i - 1]) / (seg[i] - seg[i - 1])
            att.append((a + i - 1 + frac) / fs)
        else:
            att.append((a + i) / fs)
    return np.array(att)


# On average the fold's phase lies this far before the kick attacks (measured
# on the test tracks: 20–90 ms, median 44). Used when there are too few kicks.
ONSET_TO_ATTACK = 0.040


def kick_anchor(att: np.ndarray, grid: BeatGrid, duration: float,
                max_shift: float = 0.25, window_beats: int = 16, step_beats: int = 8,
                cluster_ms: float = 25.0, min_kicks: int = 32, min_per_window: int = 6,
                max_slope: float = 0.03):
    """Anchor the beat grid on the kicks and follow them through the track.

    Returns (phase shift in s, beat map (beat, deviation s), number of kicks
    used) or None if there are too few kicks.

    The phase shift: the densest cluster of kicks from −20 ms to +min(110 ms,
    max_shift beats) from the fold's phase (the kick's bass rise comes after the
    click; clusters before the phase are other kicks in a breakbeat, e.g. The
    Prodigy). A deliberate half-beat shift (a correction) is therefore kept.

    The beat map follows the kicks window by window (16 beats, step 8), forwards
    and backwards from the window that fits best. Each window looks for kicks
    within ±cluster_ms of a prediction (the previous deviation plus the trend),
    so the deviation can grow without limit when the tempo changes mid-track
    (Guyver – Man On The Moon). Windows without kicks (breaks) are interpolated.
    """
    P = grid.period
    k = (att - grid.offset) / P
    off = (k - np.round(k)) * P
    lo, hi = -0.020, min(0.110, max_shift * P)
    cand = off[(off >= lo) & (off <= hi)]
    if len(cand) < min_kicks:
        return None
    edges = np.arange(lo, hi + 0.002, 0.002)
    h, _ = np.histogram(cand, edges)
    h = np.convolve(h, np.ones(5) / 5, mode="same")
    c0 = 0.5 * (edges[np.argmax(h)] + edges[np.argmax(h) + 1])
    gate = cluster_ms / 1000
    n_beats = int((duration - grid.offset) / P)
    starts = list(range(0, max(1, n_beats - window_beats // 2), step_beats))

    def fit(b0, pred):
        """Kicks in the window near the prediction: (deviation, the kicks' beats) or None."""
        kk = np.round((att - grid.offset - c0 - pred) / P)
        r = att - (grid.offset + c0 + pred + kk * P)
        s = (kk >= b0) & (kk < b0 + window_beats) & (np.abs(r) <= gate)
        if s.sum() < min_per_window:
            return None
        return pred + float(np.median(r[s])), kk[s]

    # start window: most kicks near the global phase
    counts = [0 if (f := fit(b0, 0.0)) is None else len(f[1]) for b0 in starts]
    if max(counts) == 0:
        return None
    i0 = int(np.argmax(counts))
    found = {}

    def walk(order):
        pts = []                      # (centre beat, deviation) in walking order
        pred = found[starts[i0]][0] if starts[i0] in found else 0.0
        for i in order:
            b0 = starts[i]
            mid = b0 + window_beats / 2
            if len(pts) >= 4:
                # Trend (s per beat) only when the last four points move clearly
                # and evenly in one direction (a tempo change), extended at most
                # 32 beats: otherwise the trend drifts away over long breaks.
                xs = np.array([p[0] for p in pts[-4:]]); ys = np.array([p[1] for p in pts[-4:]])
                slope = 0.0
                if np.ptp(ys) >= 0.008 and np.ptp(xs) > 0:
                    c = np.corrcoef(xs, ys)[0, 1]
                    if abs(c) > 0.9:
                        slope = float(np.clip(np.polyfit(xs, ys, 1)[0], -max_slope * P, max_slope * P))
                pred = pts[-1][1] + slope * min(abs(mid - pts[-1][0]), 32)
            f = fit(b0, pred)
            if f is not None:
                found[b0] = f
                pts.append((mid, f[0]))
                pred = f[0]

    walk(range(i0, len(starts)))
    walk(range(i0, -1, -1))
    if not found:
        return None
    used = np.unique(np.concatenate([f[1] for f in found.values()]))
    n_beats_total = max(1.0, (duration - grid.offset) / P)
    # Kicks on the beats in at least every sixth beat. Breakbeats with kicks
    # spread over the bar (e.g. Biochip C) have no such phase.
    if len(used) < min_kicks or len(used) / n_beats_total < 0.18:
        return None
    order = sorted(found)
    beats = [b0 + window_beats / 2 for b0 in order]
    devs = np.array([found[b0][0] for b0 in order])
    if len(devs) >= 3:
        devs = np.array([np.median(devs[max(0, i - 1):i + 2]) for i in range(len(devs))])
    # the phase shift = the deviation where the kicks fit best; the map relative to it
    shift = float(c0 + found[starts[i0]][0])
    devs = devs - found[starts[i0]][0]
    return shift, beats, [float(d) for d in devs], int(len(used))


def transient_phase(y: np.ndarray, sr: int, grid: BeatGrid, bm_beats, bm_dev,
                    early: float | None = None, late: float = 0.010, min_peak: float = 1.3,
                    band=(500.0, 10000.0), extended_only: bool = False):
    """Fine-tune the phase against the transients (click, hi-hat, clap) the ear locks on to.

    The onset curve in 0.5–10 kHz (zero-phase, 1 ms resolution) is folded over
    the beats, using the beat map, and the peak is searched within ±search s of
    the current phase. Returns (shift in s, peak strength relative to the mean)
    or None. extended_only: only the hard-house check below (a second look with
    the final beat map), no ordinary fine-tuning.
    """
    from scipy.signal import butter, sosfiltfilt
    x = sosfiltfilt(butter(4, band, "band", fs=sr, output="sos"), y)
    hop = max(1, sr // 1000)
    fs = sr / hop
    e = np.sqrt((x[:len(x) // hop * hop].astype(np.float64) ** 2).reshape(-1, hop).mean(axis=1))
    e = np.log1p(1000 * e / (e.max() + 1e-12))
    d = np.maximum(0.0, np.diff(e, prepend=e[0]))
    P = grid.period
    n = int((len(d) / fs - grid.offset) / P)
    if early is None:
        # kicks with a long rise time have the click up to ~90 ms before the
        # bass's 50 % point; but not all the way to the previous 16th (hi-hat)
        early = min(0.110, 0.85 * grid.period / 4)
    Le, Ll = int(early * fs), int(late * fs)
    L = max(Le, Ll)
    ks = np.arange(1, n - 1)
    t = grid.offset + ks * P
    if len(bm_beats):
        t = t + np.interp(ks, bm_beats, bm_dev)
    idx = np.round(t * fs).astype(int)
    idx = idx[(idx > L) & (idx < len(d) - L - 1)]
    if len(idx) < 64:
        return None
    # fold over the whole beat for the strength reference, search only in the window
    H = int(P * fs / 2)
    idx = idx[(idx > H) & (idx < len(d) - H - 1)]
    fold = np.array([d[idx + j].sum() for j in range(-H, H + 1)])
    fold = np.convolve(fold, np.ones(3) / 3, mode="same")
    # Hard house kicks (Acid Girl, Anne Savage – Four Leaf Clover): the bass
    # builds up so slowly that its 50 % point comes ~90 ms after the click,
    # about a 16th, just outside the window. Look a little further back, but
    # take a peak there only if it clearly beats everything in the normal
    # window AND has an offbeat partner half a beat later (the offbeat hi-hat):
    # a plain 16th hi-hat gives evenly spaced peaks and no such pair.
    ext = int(min(0.4 * P, 0.170) * fs)        # up to 0.4 beat back (Anne Savage: 0.36)
    if ext > Le + 2:
        full = fold[H - ext:H + Ll + 1]
        j = int(np.argmax(full))
        c = j - ext                               # samples relative to the current phase
        if 2 <= j and c < -Le + 2:
            v = full[j]
            # the rest of the normal window, without the candidate's own flank
            near = np.abs(np.arange(-Le + 3, Ll + 1) - c) <= int(0.015 * fs)
            rest = fold[H - Le + 3:H + Ll + 1][~near]
            inner = rest.max() if len(rest) else 0.0
            o = H + c + int(round(P * fs / 2))
            partner = fold[max(0, o - 8):o + 9].max() if 0 <= o < len(fold) else 0.0
            strength = float(v / (fold.mean() + 1e-12))
            # and it must be the strongest transient of the whole beat (Raze, Plastikman:
            # the real beat was 14–22 ms late, just outside the window, and a weaker
            # 16th before it would otherwise have won)
            if (v >= 0.999 * fold.max() and v >= 1.4 * inner and partner >= 0.4 * v
                    and strength >= max(min_peak, 1.8)):
                return c / fs, strength
    if extended_only:
        return None
    win = fold[H - Le:H + Ll + 1]
    j = int(np.argmax(win))
    strength = float(win[j] / (fold.mean() + 1e-12))
    if j <= 1 or j >= len(win) - 2 or strength < min_peak:   # no clear peak
        return None
    return (j - Le) / fs, strength


def _hi_flux(y: np.ndarray, sr: int, band=(500.0, 10000.0)):
    """Zero-phase onset curve, 1 ms resolution: (curve, fps). band = (lo, hi) Hz;
    lo = 0 gives a low-pass."""
    from scipy.signal import butter, sosfiltfilt
    sos = (butter(4, band[1], "low", fs=sr, output="sos") if band[0] <= 0
           else butter(4, band, "band", fs=sr, output="sos"))
    x = sosfiltfilt(sos, y)
    hop = max(1, sr // 1000)
    fs = sr / hop
    e = np.sqrt((x[:len(x) // hop * hop].astype(np.float64) ** 2).reshape(-1, hop).mean(axis=1))
    e = np.log1p(1000 * e / (e.max() + 1e-12))
    return np.maximum(0.0, np.diff(e, prepend=e[0])), fs


def transient_track(y: np.ndarray, sr: int, grid: BeatGrid, window_beats: int = 16,
                    step_beats: int = 8, span: float = 0.6, res: float = 0.002,
                    lam: float = 0.5, mu: float = 0.1, kicks=None, kick_w: float = 1.5):
    """Beat map that follows the beats through the track (vinyl rips drift, tempo changes).

    A global search (dynamic programming) instead of window by window:
    - Each window (16 beats, step 8) folds the treble onset curve over a whole
      beat. The score for deviation θ is the peakiness there (value/mean − 1),
      so weak windows weigh little, plus half the low band's peakiness at
      θ + the track's click->kick delay. The kick tells the beat apart from
      16th-note hi-hats (Guyver) and from offbeat hi-hats in the intro (Deep
      Dish); the delay keeps offbeat basslines from giving support. Jumps cost
      a lot through the smoothness term.
    - The path through all windows maximises the score minus lam·(step/10 ms)²
      and minus mu·|θ|/100 ms. Small even steps (drift) are cheap; jumping to
      another transient, or wandering from the grid without support, is expensive.
    - θ spans ±span s (more than a beat), so the drift can grow past half a beat
      without the path jumping (equal scores at θ and θ±P; the path picks the
      one that connects).
    - The kick attacks (kicks, s) weigh most where they exist: they are clear
      and one per beat, while the treble can have several equally strong lines
      (Guyver: the hi-hat lines took over although the kicks stayed put).
    Returns (beat, deviation s) relative to the grid, or ([], []).
    """
    d, fs = _hi_flux(y, sr)
    dl, _ = _hi_flux(y, sr, band=(0.0, 150.0))
    n = min(len(d), len(dl))
    d, dl = d[:n], dl[:n]
    P = grid.period
    Pn = int(round(P * fs))
    A1 = 0
    # The track's own delay click -> kick rise (the low band's peak in the
    # global fold, 0–120 ms after the grid). The low band is then counted only
    # at θ + that delay, so offbeat basslines give no support.
    allb = np.round((grid.offset + np.arange(1, int((n / fs - grid.offset) / P) - 1) * P)
                    * fs).astype(int)
    allb = allb[(allb >= 0) & (allb + Pn < n)]
    gl = dl[allb[:, None] + np.arange(int(0.12 * fs))[None, :]].sum(axis=0)
    delta = int(np.argmax(gl)) if len(allb) else 0
    # The kick attacks as a pulse train (Gaussian, 8 ms: the drift blurs them within the window), shifted by
    # their global phase against the grid so that θ = 0 means "the kicks where they usually are".
    kt = np.zeros(n)
    dk = 0
    if kicks is not None and len(kicks):
        ki = np.round(np.asarray(kicks) * fs).astype(int)
        ki = ki[(ki >= 0) & (ki < n)]
        kt[ki] = 1.0
        g = np.exp(-0.5 * (np.arange(-int(0.03 * fs), int(0.03 * fs) + 1) / (0.008 * fs)) ** 2)
        kt = np.convolve(kt, g, mode="same")
        gk = kt[allb[:, None] + np.arange(Pn)[None, :]].sum(axis=0)
        dk = int(np.argmax(gk)) if len(allb) else 0
    n_beats = int((n / fs - grid.offset) / P)
    starts = list(range(0, max(1, n_beats - window_beats // 2), step_beats))
    if len(starts) < 3:
        return [], []
    theta = np.arange(-span, span + res / 2, res)
    pidx = np.round(theta * fs).astype(int) % Pn
    ph = np.arange(Pn)
    em = np.zeros((len(starts), len(theta)))
    for w, b0 in enumerate(starts):
        ks = np.arange(b0, b0 + window_beats)
        base = np.round((grid.offset + ks * P) * fs).astype(int)
        base = base[(base >= 0) & (base + Pn + A1 < n)]
        if len(base) < window_beats // 2:
            continue
        hi = d[base[:, None] + ph[None, :]].sum(axis=0)
        hi = (np.roll(hi, 1) + hi + np.roll(hi, -1)) / 3
        # peakiness: weak windows (intros, breaks) weigh little, and the path
        # follows the smoothness and the pull towards the grid there
        lo = dl[base[:, None] + ph[None, :]].sum(axis=0)
        lo = np.roll(lo, -delta)                   # lo[p] = the low band at p + the delay
        em[w] = (hi / (hi.mean() + 1e-12) - 1.0 + 0.5 * (lo / (lo.mean() + 1e-12) - 1.0))[pidx]
        kf = kt[base[:, None] + ph[None, :]].sum(axis=0)
        if kf.max() > 0:
            kf = np.roll(kf, -dk)
            nk = min(1.0, kf.max() / len(base))       # share of beats with a kick at the peak
            # purity: share of the window's kicks near the peak. Four-to-the-floor ~1,
            # breakbeat (kicks at different places in the beat, Rob Base) lower.
            j = int(np.argmax(kf)); r = int(0.02 * fs)
            near = np.take(kf, np.arange(j - r, j + r + 1), mode="wrap").sum()
            pure = near / (kf.sum() + 1e-12)
            pw = max(0.0, (pure - 0.5) / 0.4)
            em[w] += kick_w * nk * min(1.0, pw) * (kf / kf.max())[pidx]
    prior = -mu * np.abs(theta) / 0.1
    trans = -lam * ((theta[:, None] - theta[None, :]) / 0.010) ** 2   # [from, to]
    score = em[0] + prior
    back = np.zeros((len(starts), len(theta)), dtype=np.int32)
    for w in range(1, len(starts)):
        tot = score[:, None] + trans
        back[w] = np.argmax(tot, axis=0)
        score = tot[back[w], np.arange(len(theta))] + em[w] + prior
    path = np.zeros(len(starts), dtype=int)
    path[-1] = int(np.argmax(score))
    for w in range(len(starts) - 1, 0, -1):
        path[w - 1] = back[w][path[w]]
    beats = [b0 + window_beats / 2 for b0 in starts]
    # The phase is already chosen (transient_phase); the map only describes the
    # drift around it. The median is zeroed so the path does not move the whole track.
    th = theta[path]
    th = th - np.median(th)
    return beats, [float(round(x, 4)) for x in th]
