"""Key (Camelot) and loudness (LUFS)."""

from __future__ import annotations

import numpy as np
import pyloudnorm
import scipy.fft
import soxr

from .spectral import frames, hann, power_chunks

NOTES = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Kessler profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def camelot(pc: int, minor: bool) -> str:
    if minor:
        n = (8 + 7 * (pc - 9)) % 12
    else:
        n = (8 + 7 * pc) % 12
    return f"{n or 12}{'A' if minor else 'B'}"

C1_HZ = 440.0 * 2 ** (-45 / 12)    # 32.70 Hz
CQT_BPO = 36                       # three bins per semitone
CQT_OCTAVES = 7
CQT_HOP = 2048


def estimate_tuning(y: np.ndarray, sr: int, bpo: int = CQT_BPO) -> float:
    """Tuning in fractions of a CQT bin, from peaks in an ordinary
    spectrogram (150–4000 Hz) with parabolic interpolation."""
    n_fft = 2048
    S = np.sqrt(np.concatenate([P for _, P in power_chunks(y, n_fft, n_fft // 4)], axis=1))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = np.flatnonzero((freqs >= 150) & (freqs < min(4000, sr / 2)))
    band = band[(band > 0) & (band < len(freqs) - 1)]
    c, up, dn = S[band], S[band + 1], S[band - 1]
    peak = (c > dn) & (c >= up) & (c > 0.1 * S.max(axis=0))
    k, j = np.nonzero(peak)
    if len(k) == 0:
        return 0.0
    c, up, dn = c[k, j], up[k, j], dn[k, j]
    a = up + dn - 2.0 * c
    b = 0.5 * (up - dn)
    shift = np.divide(-b, a, out=np.zeros_like(b), where=np.abs(b) < np.abs(a))
    pitch = (band[k] + shift) * sr / n_fft
    mag = c + 0.5 * b * shift
    pitch = pitch[mag >= np.median(mag)]
    res = np.mod(bpo * np.log2(pitch / (440.0 / 16)), 1.0)
    res[res >= 0.5] -= 1.0
    counts, edges = np.histogram(res, np.linspace(-0.5, 0.5, 101))
    return float(edges[np.argmax(counts)])


def cqt_magnitude(y: np.ndarray, sr: int, tuning: float = 0.0) -> np.ndarray:
    """Constant-Q spectrum (|C|, CQT_OCTAVES*CQT_BPO bins from C1, hop CQT_HOP).

    One octave at a time, from the top: each octave uses the same filters on a
    signal whose sample rate has been halved. Hann-windowed filters with
    Q = 1/(2^(1/bpo)-1); a bin responds ∝ amplitude·sqrt(filter length)."""
    bpo = CQT_BPO
    fmin = C1_HZ * 2 ** (tuning / bpo)
    n_bins = CQT_OCTAVES * bpo
    Q = 1.0 / (2 ** (1.0 / bpo) - 1)
    n_frames = 1 + len(y) // CQT_HOP
    out = np.zeros((n_bins, n_frames), np.float32)
    # filters for the top octave, at the full sample rate
    top = fmin * 2 ** ((n_bins - bpo + np.arange(bpo)) / bpo)
    lengths = Q * sr / top
    n_fft = int(2 ** np.ceil(np.log2(lengths.max())))
    basis = np.zeros((bpo, n_fft), complex)
    for i, (f, L) in enumerate(zip(top, lengths)):
        n = int(np.ceil(L))
        t = np.arange(-(n // 2), n - n // 2)
        k = hann(n) * np.exp(2j * np.pi * f * t / sr)
        k /= np.abs(k).sum()
        s = n_fft // 2 - n // 2
        basis[i, s:s + n] = k
    fbasis = np.conj(scipy.fft.fft(basis, axis=1))[:, :n_fft // 2 + 1]
    x, cur_sr, hop = y.astype(np.float64), float(sr), CQT_HOP
    for octave in range(CQT_OCTAVES):
        hi = n_bins - octave * bpo
        pad = n_fft // 2
        xp = np.pad(x, (pad, pad + n_fft))
        fr = frames(xp, n_fft, hop)[:, :n_frames]
        D = scipy.fft.rfft(fr, axis=0)
        # rfft gives positive frequencies only; the filters all lie there
        C = np.abs(fbasis @ D)
        # the same frequency has twice the length on the original scale per octave
        C *= np.sqrt(lengths * 2 ** octave)[:, None]
        out[hi - bpo:hi, :C.shape[1]] = C
        if octave < CQT_OCTAVES - 1:
            x = soxr.resample(x, cur_sr, cur_sr / 2, quality="HQ")
            cur_sr /= 2
            hop //= 2
    return out


def chroma_cqt(y: np.ndarray, sr: int) -> np.ndarray:
    """Chromagram (12, frames), each frame normalised to max 1. Three CQT bins per
    semitone (the centre bin and its neighbours) are merged, over all octaves."""
    C = cqt_magnitude(y, sr, estimate_tuning(y, sr))
    bpo = CQT_BPO
    m = bpo // 12
    # bin b belongs to semitone round(b/m) (mod 12); C1 is pitch class 0 (C)
    pc = (np.round(np.arange(C.shape[0]) / m).astype(int)) % 12
    chroma = np.zeros((12, C.shape[1]), np.float64)
    np.add.at(chroma, pc, C)
    return chroma / np.maximum(chroma.max(axis=0, keepdims=True), 1e-30)


def estimate_key(y: np.ndarray, sr: int) -> dict:
    """Key from a chromagram over the whole track.

    The low band (bass) is included; frames are weighted by how tonal they are,
    which keeps the drums' noise down (a CQT chromagram is fairly insensitive to hi-hats).
    """
    chroma = chroma_cqt(y, sr)
    # weight frames by how tonal they are (contrast between max and mean)
    w = chroma.max(axis=0) - chroma.mean(axis=0)
    prof = (chroma * w).sum(axis=1)
    prof = prof / (prof.sum() + 1e-12)

    scores = []
    for pc in range(12):
        for minor, tmpl in ((False, MAJOR), (True, MINOR)):
            r = np.corrcoef(prof, np.roll(tmpl, pc))[0, 1]
            scores.append((r, pc, minor))
    scores.sort(reverse=True)
    r, pc, minor = scores[0]
    return {
        "key": NOTES[pc] + ("m" if minor else ""),
        "camelot": camelot(pc, minor),
        "confidence": round(float(r - scores[1][0]), 3),
        "correlation": round(float(r), 3),
        "runner_up": NOTES[scores[1][1]] + ("m" if scores[1][2] else ""),
    }


def loudness(audio: np.ndarray, sr: int) -> dict:
    meter = pyloudnorm.Meter(sr)
    lufs = float(meter.integrated_loudness(audio.astype(np.float64)))
    peak = float(np.abs(audio).max())
    return {"lufs": round(lufs, 2), "peak_dbfs": round(20 * np.log10(max(peak, 1e-9)), 2)}
