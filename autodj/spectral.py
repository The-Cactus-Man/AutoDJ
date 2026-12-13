"""Spectral helpers: chunked STFT, mel filters, autocorrelation, dB.

Small numpy/scipy versions of the few librosa functions the analysis used.
The mel filter bank follows the Slaney formula (the same as librosa's default),
so results match the old analysis.
"""

from __future__ import annotations

import numpy as np
import scipy.fft
import scipy.signal


def hann(n: int) -> np.ndarray:
    """Periodic Hann window (for FFT frames)."""
    return scipy.signal.get_window("hann", n, fftbins=True)


def frames(x: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    """View of x as overlapping frames, shape (frame_length, n_frames)."""
    v = np.lib.stride_tricks.sliding_window_view(x, frame_length)[::hop]
    return v.T


def fft_frequencies(sr: float, n_fft: int) -> np.ndarray:
    return np.fft.rfftfreq(n_fft, 1.0 / sr)


def power_chunks(y: np.ndarray, n_fft: int, hop: int, frames_per_chunk: int = 4096):
    """Yield (first_frame, power spectrogram) in chunks. Frames are centred:
    frame k covers y[k*hop - n_fft/2 : k*hop + n_fft/2]."""
    pad = n_fft // 2
    yp = np.pad(y, (pad, pad), mode="constant")
    n_frames = 1 + len(y) // hop
    win = hann(n_fft).astype(np.float32)
    for f0 in range(0, n_frames, frames_per_chunk):
        f1 = min(n_frames, f0 + frames_per_chunk)
        seg = yp[f0 * hop:(f1 - 1) * hop + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        fr = frames(seg, n_fft, hop)[:, :f1 - f0]
        spec = scipy.fft.rfft(fr * win[:, None], axis=0)
        yield f0, (spec.real ** 2 + spec.imag ** 2).astype(np.float32)


# Slaney mel scale: linear below 1 kHz, logarithmic above.
_F_SP = 200.0 / 3
_MIN_LOG_HZ = 1000.0
_MIN_LOG_MEL = _MIN_LOG_HZ / _F_SP
_LOGSTEP = np.log(6.4) / 27.0


def hz_to_mel(f):
    f = np.asarray(f, dtype=float)
    lin = f / _F_SP
    log = _MIN_LOG_MEL + np.log(np.maximum(f, 1e-12) / _MIN_LOG_HZ) / _LOGSTEP
    return np.where(f >= _MIN_LOG_HZ, log, lin)


def mel_to_hz(m):
    m = np.asarray(m, dtype=float)
    lin = _F_SP * m
    log = _MIN_LOG_HZ * np.exp(_LOGSTEP * (m - _MIN_LOG_MEL))
    return np.where(m >= _MIN_LOG_MEL, log, lin)


def mel_filters(sr: float, n_fft: int, n_mels: int, fmin: float = 0.0,
                fmax: float | None = None) -> np.ndarray:
    """Triangular mel filter bank, area-normalised (Slaney), shape (n_mels, 1+n_fft/2)."""
    if fmax is None:
        fmax = sr / 2
    fftfreqs = fft_frequencies(sr, n_fft)
    mel_f = mel_to_hz(np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    lower = -ramps[:n_mels] / fdiff[:n_mels, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_f[2:] - mel_f[:n_mels]))[:, None]
    return weights.astype(np.float32)


def autocorrelate(x: np.ndarray, max_size: int) -> np.ndarray:
    """Autocorrelation for lags 0 .. max_size-1 (via FFT)."""
    n = scipy.fft.next_fast_len(2 * len(x) - 1, real=True)
    p = scipy.fft.rfft(x, n=n)
    ac = scipy.fft.irfft(p.real ** 2 + p.imag ** 2, n=n)
    return ac[:max_size]


def power_to_db(S: np.ndarray, amin: float = 1e-10, top_db: float = 80.0) -> np.ndarray:
    d = 10.0 * np.log10(np.maximum(amin, S))
    return np.maximum(d, d.max() - top_db)
