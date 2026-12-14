"""Decoding to float32 in RAM.

soundfile (libsndfile) reads WAV, FLAC, AIFF, Ogg and MP3. Everything else
(m4a/aac, wma, opus etc.), and files libsndfile cannot handle, is decoded with
FFmpeg's libraries through PyAV. No external program is needed."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr



@dataclass
class Decoded:
    audio: np.ndarray          # (n, channels) float32
    sr: int
    source_sr: int
    source_duration: float     # the container's figure where there is one
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr


SF_EXT = {".wav", ".flac", ".aif", ".aiff", ".ogg", ".oga", ".mp3"}
SF_BLOCK = 1 << 18                  # frames per read
RS_BLOCK = 1 << 15                  # frames per resampling chunk (~5 ms GIL)


def decode(path: str, sr: int | None = None, channels: int = 2) -> Decoded:
    """Decode the whole file. sr=None keeps the file's sample rate."""
    if Path(path).suffix.lower() in SF_EXT:
        try:
            return _decode_sf(path, sr, channels)
        except (sf.LibsndfileError, RuntimeError, ValueError):
            pass                    # e.g. MP3 with broken frames: try FFmpeg (PyAV)
    return _decode_av(path, sr, channels)


def _decode_sf(path: str, sr: int | None, channels: int) -> Decoded:
    with sf.SoundFile(path) as f:
        src_sr, src_ch, frames = f.samplerate, f.channels, f.frames
        if src_ch > 2 and channels != src_ch:
            raise ValueError("multichannel downmix is left to FFmpeg")
        out_sr = sr or src_sr
        raw = np.empty((frames, src_ch), np.float32)
        n = 0
        # in chunks: libsndfile releases the GIL during each read
        while n < frames:
            k = f.read(min(SF_BLOCK, frames - n), dtype="float32", always_2d=True,
                       out=raw[n:n + SF_BLOCK])
            if len(k) == 0:
                break
            n += len(k)
    raw = raw[:n]
    if src_ch != channels:
        raw = (np.repeat(raw, channels, axis=1) if src_ch == 1
               else raw.mean(axis=1, keepdims=True, dtype=np.float32))
    if out_sr != src_sr:
        raw = _resample(raw, src_sr, out_sr)
    return Decoded(audio=raw, sr=out_sr, source_sr=src_sr, source_duration=n / src_sr)


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """soxr in streaming mode, in chunks, so the GIL is released often."""
    rs = soxr.ResampleStream(sr_in, sr_out, x.shape[1], dtype="float32", quality="VHQ")
    est = int(np.ceil(len(x) * sr_out / sr_in))
    out = np.empty((est + 64, x.shape[1]), np.float32)
    m = 0
    for i in range(0, len(x), RS_BLOCK):
        last = i + RS_BLOCK >= len(x)
        y = rs.resample_chunk(np.ascontiguousarray(x[i:i + RS_BLOCK]), last=last)
        if m + len(y) > len(out):
            out = np.concatenate([out[:m], np.empty((len(y) + 1024, x.shape[1]), np.float32)])
        out[m:m + len(y)] = y
        m += len(y)
    return out[:m]


def _decode_av(path: str, sr: int | None = None, channels: int = 2) -> Decoded:
    """Everything libsndfile cannot read (m4a/aac, wma, damaged MP3s): FFmpeg's
    decoders via PyAV, in-process. Damaged packets are skipped with a warning,
    as the ffmpeg program does."""
    try:
        import av
    except ImportError:
        raise RuntimeError(f"cannot read this file (PyAV is not installed): {path}") from None
    warnings: list[str] = []
    try:
        container = av.open(path)
    except av.FFmpegError as e:
        raise RuntimeError(f"cannot read {path}: {e}") from None
    with container:
        streams = container.streams.audio
        if not streams:
            raise RuntimeError(f"no audio in {path}")
        st = streams[0]
        src_sr = st.codec_context.sample_rate or st.rate
        layout = "mono" if channels == 1 else "stereo"
        conv = av.AudioResampler(format="flt", layout=layout, rate=src_sr)
        dur = (float(st.duration * st.time_base) if st.duration and st.time_base
               else (container.duration or 0) / 1e6)
        buf = np.empty((int((dur + 1.0) * src_sr) + SF_BLOCK, channels), np.float32)
        n = 0

        def put(frames):
            nonlocal buf, n
            for fr in frames:
                a = fr.to_ndarray().reshape(-1, channels)     # packed float32
                if n + len(a) > len(buf):
                    buf = np.concatenate([buf[:n], np.empty((len(buf) // 2 + len(a), channels),
                                                            np.float32)])
                buf[n:n + len(a)] = a
                n += len(a)

        for packet in container.demux(st):
            try:
                frames = packet.decode()
            except (av.InvalidDataError, av.FFmpegError) as e:
                if len(warnings) < 20:
                    warnings.append(f"skipped a damaged packet: {e}")
                continue
            for fr in frames:
                put(conv.resample(fr))
        put(conv.resample(None))                               # flush
    if n == 0:
        raise RuntimeError(f"no audio could be decoded from {path}")
    raw = buf[:n]
    out_sr = sr or src_sr
    if out_sr != src_sr:
        raw = _resample(raw, src_sr, out_sr)
    return Decoded(audio=raw, sr=out_sr, source_sr=src_sr,
                   source_duration=dur or n / src_sr, warnings=warnings)
