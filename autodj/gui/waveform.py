"""Waveform data in three bands (low/mid/high) and fast drawing to an image.

The bands are split like the decks' EQ (200 Hz / 2.5 kHz). The envelope is
computed once per track in a separate process (about 150 columns per second)
and then drawn with numpy straight into an RGBA image, so 30 frames per second
is easy.
"""

from __future__ import annotations

from math import gcd

import numpy as np

RATE = 150.0                  # columns per second
WORK_SR = 12000

# Palettes (RGB): low, mid, high. Low is drawn innermost.
PALETTES = {
    "ember": {"name": "Ember — rust, brass, bone",
              "low": (196, 84, 60), "mid": (214, 160, 92), "high": (238, 230, 212)},
    "steel": {"name": "Steel — slate blue, ice",
              "low": (64, 104, 168), "mid": (122, 168, 204), "high": (226, 236, 242)},
    "club": {"name": "Club — blue lows, orange mids, white highs",
             "low": (38, 98, 226), "mid": (236, 146, 44), "high": (244, 244, 244)},
    "sage": {"name": "Sage — moss, sage, chalk",
             "low": (76, 118, 98), "mid": (134, 184, 166), "high": (232, 236, 224)},
    "mono": {"name": "Mono — greys, colour only on the markers",
             "low": (104, 100, 96), "mid": (160, 155, 148), "high": (236, 231, 223)},
}
DEFAULT_PALETTE = "ember"
COLORS = {k: PALETTES[DEFAULT_PALETTE][k] for k in ("low", "mid", "high")}
PALETTE = DEFAULT_PALETTE
PALETTE_GEN = 0                # bumped on every change: part of the views' image cache keys
BG = (14, 13, 16)              # theme.WAVE_BG


def set_palette(name: str) -> bool:
    """Switch the waveform colours. False if the palette does not exist."""
    global PALETTE, PALETTE_GEN
    if name not in PALETTES:
        return False
    COLORS.update({k: PALETTES[name][k] for k in ("low", "mid", "high")})
    PALETTE = name
    PALETTE_GEN += 1
    return True


class Wave:
    """A track's envelope: three arrays with values 0..1, RATE per second."""

    def __init__(self, low, mid, high, rate=RATE):
        self.low, self.mid, self.high = low, mid, high
        self.rate = rate
        self.n = len(low)

    @classmethod
    def from_file(cls, path: str) -> "Wave":
        """Decode and compute in a separate process (see wave_job): scipy holds
        the GIL for seconds, and that must not stall the audio render thread."""
        from ..decode import decode
        dec = decode(path, sr=WORK_SR, channels=1)
        return cls.compute(dec.audio, WORK_SR)

    @classmethod
    def compute(cls, audio: np.ndarray, sr: int) -> "Wave":
        from scipy.signal import butter, resample_poly, sosfilt
        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        mono = mono.astype(np.float32)
        if sr == WORK_SR:
            y = mono
        else:
            g = gcd(WORK_SR, sr)
            y = resample_poly(mono, WORK_SR // g, sr // g)
        lo = sosfilt(butter(4, 200, "low", fs=WORK_SR, output="sos"), y)
        hi = sosfilt(butter(4, 2500, "high", fs=WORK_SR, output="sos"), y)
        mid = y - lo - hi
        hop = int(WORK_SR / RATE)
        n = len(y) // hop

        def env(x, boost):
            e = np.abs(x[:n * hop]).reshape(n, hop).max(axis=1)
            return e * boost

        el, em, eh = env(lo, 1.0), env(mid, 1.0), env(hi, 1.2)
        ref = np.percentile(np.maximum(np.maximum(el, em), eh), 99.5) + 1e-9
        f = lambda e: np.clip(e / ref, 0, 1) ** 0.8
        return cls(f(el).astype(np.float32), f(em).astype(np.float32), f(eh).astype(np.float32))

    def columns(self, sample_pos: np.ndarray, sr: int):
        """Max per pixel. sample_pos: W+1 ascending sample positions (edges)."""
        raw = (np.asarray(sample_pos) / sr * self.rate).astype(int)
        c = np.clip(raw, 0, self.n)
        out = []
        for arr in (self.low, self.mid, self.high):
            a = np.append(arr, 0.0)
            # reduceat takes the max over [c[i], c[i+1]); the last index counts
            # all the way to the array's end, so it gets the edge c[-1] and is
            # dropped. (Without that, the last column of each chunk got the peak
            # of the whole rest of the track.) Empty intervals give a[c[i]].
            v = np.maximum.reduceat(a, c)[:-1]
            v[(raw[:-1] >= self.n) | (raw[:-1] < 0)] = 0.0
            out.append(v)
        return out


def render(low, mid, high, h: int, dim_from: int | None = None, dim_to: int | None = None):
    """RGBA image (h, w, 4) uint8 with the waveform symmetric around the middle.
    Columns in [dim_from, dim_to) are dimmed (e.g. what has already played)."""
    w = len(low)
    img = np.empty((h, w, 4), np.uint8)
    img[..., :3] = BG
    img[..., 3] = 255
    yy = np.abs(np.arange(h) - (h - 1) / 2)[:, None] / (h / 2)
    # Each pixel gets the colour of the smallest band that reaches it: the bands
    # lie as rings from the inside out, so all three show whatever their sizes.
    vals = np.stack([np.asarray(v, np.float32) for v in (low, mid, high)])   # (3, w)
    cover = (yy[None, :, :] <= vals[:, None, :]) & (vals[:, None, :] > 0.004)                             # (3, h, w)
    v = np.where(cover, vals[:, None, :], np.inf)
    band = np.argmin(v, axis=0)
    hit = cover.any(axis=0)
    pal = np.array([COLORS["low"], COLORS["mid"], COLORS["high"]], np.uint8)
    # a little depth: each band brighter towards its edge than towards the middle
    shade = 0.72 + 0.28 * np.clip(yy / np.maximum(np.min(v, axis=0), 1e-3), 0, 1)
    img[hit, :3] = (pal[band[hit]] * shade[hit][:, None]).astype(np.uint8)
    if dim_from is not None:
        a, b = max(0, dim_from), min(w, dim_to if dim_to is not None else w)
        if b > a:
            img[:, a:b, :3] = (img[:, a:b, :3] * 0.45).astype(np.uint8)
    return img


def wave_job(path: str):
    """Runs in a process pool; returns the arrays (small to send back)."""
    w = Wave.from_file(path)
    return w.low, w.mid, w.high
