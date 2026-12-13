"""Decoding to float32 in RAM.

soundfile (libsndfile) reads WAV, FLAC, AIFF, Ogg and MP3 directly, with no
external process. Everything else (m4a/aac etc.), and files libsndfile cannot
handle, is decoded with ffmpeg if it is on PATH."""

from __future__ import annotations

import json
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
# No console window per call when the app runs without a console (pythonw/GUI).
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class Decoded:
    audio: np.ndarray          # (n, channels) float32
    sr: int
    source_sr: int
    source_duration: float     # per ffprobe (the container's figure)
    warnings: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr


def probe(path: str) -> dict:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels,duration:format=duration",
         "-of", "json", path],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    ).stdout
    info = json.loads(out)
    st = info["streams"][0]
    dur = st.get("duration") or info.get("format", {}).get("duration") or 0
    return {"sample_rate": int(st["sample_rate"]), "channels": int(st["channels"]),
            "duration": float(dur)}


SF_EXT = {".wav", ".flac", ".aif", ".aiff", ".ogg", ".oga", ".mp3"}
SF_BLOCK = 1 << 18                  # frames per read
RS_BLOCK = 1 << 15                  # frames per resampling chunk (~5 ms GIL)


def decode(path: str, sr: int | None = None, channels: int = 2) -> Decoded:
    """Decode the whole file. sr=None keeps the file's sample rate."""
    if Path(path).suffix.lower() in SF_EXT:
        try:
            return _decode_sf(path, sr, channels)
        except (sf.LibsndfileError, RuntimeError, ValueError):
            pass                    # e.g. MP3 with broken frames: try ffmpeg
    return _decode_ffmpeg(path, sr, channels)


def _decode_sf(path: str, sr: int | None, channels: int) -> Decoded:
    with sf.SoundFile(path) as f:
        src_sr, src_ch, frames = f.samplerate, f.channels, f.frames
        if src_ch > 2 and channels != src_ch:
            raise ValueError("multichannel downmix is left to ffmpeg")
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


def _decode_ffmpeg(path: str, sr: int | None = None, channels: int = 2) -> Decoded:
    try:
        info = probe(path)
    except FileNotFoundError:
        raise RuntimeError(f"ffmpeg is needed for this file but was not found on PATH: {path}") from None
    out_sr = sr or info["sample_rate"]
    cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "warning",
           "-i", path, "-map", "0:a:0", "-vn",
           "-ac", str(channels), "-ar", str(out_sr),
           "-af", "aresample=resampler=soxr:precision=28" if sr else "anull",
           "-f", "f32le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, creationflags=NO_WINDOW)
    err = []
    t = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    t.start()
    est = int((info["duration"] + 1.0) * out_sr) * channels * 4
    buf, n = _read_all(proc.stdout, est)
    proc.wait()
    t.join()
    stderr = (err[0] if err else b"").decode("utf-8", "replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {path}:\n" + stderr)
    frame = 4 * channels
    audio = buf[: n - n % frame].view(np.float32).reshape(-1, channels)
    warnings = [ln.strip() for ln in stderr.splitlines() if ln.strip()]
    return Decoded(audio=audio, sr=out_sr, source_sr=info["sample_rate"],
                   source_duration=info["duration"], warnings=warnings)


CHUNK = 1 << 20


def _copy_chunked(dst: np.ndarray, src: np.ndarray, n: int):
    for i in range(0, n, 8 * CHUNK):
        j = min(n, i + 8 * CHUNK)
        dst[i:j] = src[i:j]


def _read_all(stream, est_bytes: int) -> tuple[np.ndarray, int]:
    """Read the stream to the end into a preallocated buffer, one chunk at a time.

    Each read releases the GIL while it waits, and no copy of the whole track
    is made in one go (subprocess.run joins everything into one bytes object of
    ~180 MB with the GIL held, which made the sound card's callback late and
    caused a glitch in the playing track while the next one was loading)."""
    buf = np.empty(max(est_bytes, CHUNK), np.uint8)
    n = 0
    while True:
        if n + CHUNK > buf.size:
            bigger = np.empty(buf.size + buf.size // 2 + CHUNK, np.uint8)
            _copy_chunked(bigger, buf, n)
            buf = bigger
        k = stream.readinto(memoryview(buf)[n:n + CHUNK])
        if not k:
            break
        n += k
    if n < buf.size * 0.9:                  # the length was greatly overestimated
        small = np.empty(n, np.uint8)
        _copy_chunked(small, buf, n)
        buf = small
    return buf, n
