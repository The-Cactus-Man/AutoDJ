"""DSP building blocks for the audio engine. Everything here runs in the render
path and must be fast: vectorised numpy and scipy filters with saved state."""

from __future__ import annotations

import numpy as np
from scipy import signal


# ------------------------------------------------------------ resampling

def cubic_read(src, pos, out):
    """Read src (n, 2) at fractional positions pos (m,) with cubic Hermite
    (Catmull-Rom). Positions outside the source give silence."""
    n = src.shape[0]
    if n < 4:
        out[:] = 0.0
        return
    k = np.floor(pos).astype(np.int64)
    ok = (k >= 1) & (k + 2 < n)
    k = np.where(ok, k, 1)
    f = (pos - k)[:, None]
    f2 = f * f
    f3 = f2 * f
    y = ((-0.5 * f3 + f2 - 0.5 * f) * src[k - 1]
         + (1.5 * f3 - 2.5 * f2 + 1.0) * src[k]
         + (-1.5 * f3 + 2.0 * f2 + 0.5 * f) * src[k + 1]
         + (0.5 * f3 - 0.5 * f2) * src[k + 2])
    y[~ok] = 0.0
    out[:] = y


# ------------------------------------------------------------ 3-band EQ

def _lr4(fc, sr, btype):
    """4th-order Linkwitz-Riley = two 2nd-order Butterworths in series."""
    sos = signal.butter(2, fc, btype=btype, fs=sr, output="sos")
    return np.vstack([sos, sos])


class ThreeBandEQ:
    """Low/mid/high with LR4 crossovers at lo_hz and hi_hz.

    The low band also goes through an all-pass at hi_hz (LP+HP at hi_hz), so the
    three bands have the same phase and sum flat when all are at 0 dB.
    The gain glides linearly from the previous block's value to the new one, so
    changes do not click. Gain 0 = kill.
    """

    def __init__(self, sr: int, lo_hz: float = 200.0, hi_hz: float = 2500.0):
        self.f = {
            "lp_lo": _lr4(lo_hz, sr, "lowpass"), "hp_lo": _lr4(lo_hz, sr, "highpass"),
            "lp_hi": _lr4(hi_hz, sr, "lowpass"), "hp_hi": _lr4(hi_hz, sr, "highpass"),
            "ap_lp": _lr4(hi_hz, sr, "lowpass"), "ap_hp": _lr4(hi_hz, sr, "highpass"),
        }
        self.z = {k: np.zeros((v.shape[0], 2, 2)) for k, v in self.f.items()}
        self.gains = np.ones(3)          # last used (linear) gains

    def _run(self, name, x):
        y, z = signal.sosfilt(self.f[name], x, axis=0, zi=self.z[name])
        # Round tiny states to zero: denormal floats when the filter rings out
        # towards silence make the computation many times slower.
        z[np.abs(z) < 1e-25] = 0.0
        self.z[name] = z
        return y

    def reset(self):
        for k in self.z:
            self.z[k][:] = 0.0

    def process(self, x: np.ndarray, curves: np.ndarray) -> np.ndarray:
        """x: (n, 2). curves: (3, K+1) linear gains [low, mid, high] at K+1
        evenly spaced points over the block (first = the block start)."""
        low = self._run("lp_lo", x)
        rest = self._run("hp_lo", x)
        low = self._run("ap_lp", low) + self._run("ap_hp", low)
        mid = self._run("lp_hi", rest)
        high = self._run("hp_hi", rest)
        n = x.shape[0]
        out = np.zeros_like(x)
        knots = np.linspace(0, n, curves.shape[1])
        idx = None
        for band, c in zip((low, mid, high), curves):
            if np.all(c == c[0]):
                if c[0] != 0.0:
                    out += band * c[0]
            else:
                if idx is None:
                    idx = np.arange(n)
                out += band * np.interp(idx, knots, c)[:, None]
        return out


# ------------------------------------------------------------ limiter

def _release(gmin, g_prev, rel):
    """Gain that follows gmin straight down and releases exponentially upwards:
    g[i] = min(gmin[i], g[i-1] + (gmin[i] - g[i-1]) * rel).

    Each step is a function g -> min(c, a*g + b), and two of those in a row are a
    function of the same form. The whole block is therefore computed exactly as a
    prefix scan in log2(n) vectorised steps instead of a loop per sample."""
    n = gmin.shape[0]
    c = np.array(gmin, np.float64)
    b = rel * c
    a = np.full(n, 1.0 - rel)
    d = 1
    while d < n:
        cl, al, bl = c[d:], a[d:], b[d:]
        c2 = np.minimum(cl, al * c[:-d] + bl)
        b2 = al * b[:-d] + bl
        a2 = al * a[:-d]
        c[d:], b[d:], a[d:] = c2, b2, a2
        d *= 2
    g = np.minimum(c, a * g_prev + b)
    return g, float(g[-1])


class Limiter:
    """Peak limiter with lookahead: the output is delayed `lookahead` seconds so
    the gain can be lowered smoothly before a peak."""

    def __init__(self, sr: int, ceiling_db: float = -0.5, lookahead: float = 0.003,
                 release: float = 0.15):
        self.ceiling = 10 ** (ceiling_db / 20)
        self.L = max(1, int(lookahead * sr))
        self.rel = 1.0 - np.exp(-1.0 / (release * sr))
        self.buf = np.zeros((self.L, 2), np.float64)     # delayed signal
        self.req = np.ones(2 * self.L)                   # requirement from the previous block
        self.g = 1.0
        self.min_gain = 1.0                              # for statistics

    def process(self, x: np.ndarray) -> np.ndarray:
        """Output sample i = input sample i-L. Its gain is the mean over the
        latest L values of "the smallest requirement in the window [s, s+L]",
        so the ramp down starts L samples before the peak and is below the
        requirement when the peak arrives. Release is exponential."""
        n = x.shape[0]
        L = self.L
        peak = np.abs(x).max(axis=1)
        req = np.minimum(1.0, self.ceiling / np.maximum(peak, 1e-12))
        allreq = np.concatenate([self.req, req])          # index j = sample j - 2L
        fm = np.lib.stride_tricks.sliding_window_view(allreq, L + 1).min(axis=1)
        c = np.concatenate([[0.0], np.cumsum(fm)])
        i = np.arange(n)
        gsm = (c[i + L + 1] - c[i + 1]) / L                # mean of fm[i+1 .. i+L]
        g, self.g = _release(gsm, self.g, self.rel)
        delayed = np.concatenate([self.buf, x])
        out = delayed[:n] * g[:, None]
        self.buf = delayed[n:]
        self.req = allreq[-2 * L:]
        self.min_gain = min(self.min_gain, float(g.min()))
        return out


def db_to_gain(db: float) -> float:
    return 0.0 if db <= -60.0 else 10 ** (db / 20)


COMP_STEP = 32     # the detector's control interval in samples (0.67 ms at 48 kHz)


def _comp_gain(level, env, att, rel, thr, ratio, knee):
    """Level detector (dB, attack/release) and soft-knee curve. Returns the
    gain in dB per sample and the detector's final state.

    The detector updates every COMP_STEP samples (with matching coefficients)
    and the gain is interpolated linearly in between. The level is already
    RMS-smoothed over 10 ms, so the difference from computing every sample is
    below 0.03 dB."""
    n = level.shape[0]
    att_s = 1.0 - (1.0 - att) ** COMP_STEP
    rel_s = 1.0 - (1.0 - rel) ** COMP_STEP
    ends = np.minimum(np.arange(1, -(-n // COMP_STEP) + 1) * COMP_STEP, n)
    envs = [env]
    for x in level[ends - 1].tolist():
        env += (att_s if x > env else rel_s) * (x - env)
        envs.append(env)
    over = np.array(envs) - thr
    slope = 1.0 - 1.0 / ratio
    t = np.clip(over + knee / 2, 0.0, knee)
    gk = np.where(over >= knee / 2, -slope * over, -slope * t * t / (2 * knee))
    knots = np.concatenate([[0], ends]).astype(np.float64)
    g = np.interp(np.arange(1, n + 1), knots, gk)
    return g, float(env)


class MultibandCompressor:
    """Three-band compressor on the sum (optional), firmest on the low band.

    Same split as the decks' EQ (LR4 at 200 Hz and 2.5 kHz, all-pass on the low
    band so the bands sum flat). Each band has its own level detector on an
    RMS-like level (dB) and a slow release, so tracks with different
    mastering sound more alike. The low band is held harder (4:1, up to 10 dB)
    so the bass level jumps less at the swap; measured on 20 transitions
    (2026-12-14) the 90th percentile jump went from 5.1 to 2.9 dB. Mid and
    high stay gentle (2:1). The thresholds are set for the mix's target level
    (director.TARGET_LUFS, −14 LUFS).
    """

    BANDS = ("low", "mid", "high")

    def __init__(self, sr: int, lo_hz: float = 200.0, hi_hz: float = 2500.0,
                 thresholds_db=(-21.0, -20.0, -26.0), ratio=(4.0, 2.0, 2.0),
                 knee_db: float = 6.0, attack: float = 0.030, release: float = 0.400,
                 max_cut_db=(10.0, 6.0, 6.0)):
        # ratio and max_cut_db: one value for all bands or one per band
        self.split = ThreeBandEQ(sr, lo_hz, hi_hz)
        self.thr = np.array(thresholds_db, float)
        self.ratio = np.broadcast_to(np.asarray(ratio, float), (3,)).copy()
        self.knee = knee_db
        self.att = 1.0 - np.exp(-1.0 / (attack * sr))
        self.rel = 1.0 - np.exp(-1.0 / (release * sr))
        self.max_cut = np.broadcast_to(np.asarray(max_cut_db, float), (3,)).copy()
        self.env = np.full(3, -90.0)
        self.gr_db = np.zeros(3)          # largest reduction in the latest block (status)
        # RMS smoothing before the detector (10 ms)
        self.rms_a = 1.0 - np.exp(-1.0 / (0.010 * sr))
        self.ms = np.zeros(3)

    def bands(self, x):
        s = self.split
        low = s._run("lp_lo", x)
        rest = s._run("hp_lo", x)
        low = s._run("ap_lp", low) + s._run("ap_hp", low)
        return low, s._run("lp_hi", rest), s._run("hp_hi", rest)

    def process(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        for k, band in enumerate(self.bands(x)):
            p = (band * band).mean(axis=1)
            ms = signal.lfilter([self.rms_a], [1, self.rms_a - 1], p,
                                zi=[self.ms[k] * (1 - self.rms_a)])
            msv, zf = ms
            self.ms[k] = msv[-1]
            level = 10 * np.log10(np.maximum(msv, 1e-12))
            g, self.env[k] = _comp_gain(level, self.env[k], self.att, self.rel,
                                        self.thr[k], self.ratio[k], self.knee)
            g = np.maximum(g, -self.max_cut[k])
            self.gr_db[k] = float(g.min())
            out += band * (10 ** (g / 20))[:, None]
        return out
