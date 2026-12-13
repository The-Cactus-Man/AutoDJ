"""Keylock: tempo without changing the pitch, with Rubber Band in real-time mode.

The resampling deck can read any sample position in each block. A stretcher
must instead be fed the audio in sequence. KeylockReader therefore keeps track
of which source position is playing right now and steers the time ratio
slightly (at most MAX_CORR) so it follows the target position from the clock
and the beat map. The sync cannot drift, but small errors are corrected
smoothly instead of with a jump.
"""

from __future__ import annotations

import numpy as np
import pylibrb

MAX_CORR = 0.03          # largest speed deviation for correcting the position
CORR_GAIN = 0.15         # share of the position error corrected per block
RESEEK = 0.25            # s: errors larger than this -> jump (seek) instead
CALIB_BLOCKS = 12        # blocks after a seek that measure the buffer's normal level
TRACK_TAU = 2.0          # s: time constant for following the real consumption


class KeylockReader:
    def __init__(self, audio: np.ndarray, sr: int, engine: str = "finer"):
        self.audio = audio                  # (n, 2) float32
        self.sr = sr
        opts = (pylibrb.Option.PROCESS_REALTIME
                | (pylibrb.Option.ENGINE_FINER if engine == "finer" else pylibrb.Option.ENGINE_FASTER)
                | pylibrb.Option.CHANNELS_TOGETHER
                | pylibrb.Option.WINDOW_STANDARD)
        self.rb = pylibrb.RubberBandStretcher(sample_rate=sr, channels=2, options=opts,
                                              initial_time_ratio=1.0)
        self.rb.set_max_process_size(8192)
        self.read_ptr = 0.0                 # next source sample to feed in
        self.pos = None                     # source position of the next output sample
        self.rate = 1.0
        # Rubber Band does not follow the time ratio exactly. The difference
        # read_ptr - pos (fed but not yet played) is constant on average if pos is
        # right; its trend reveals drift. The normal level is measured after each seek.
        self._lag_samples = []
        self._lag0 = None

    def _feed(self, n: int):
        a = int(round(self.read_ptr))
        b = a + n
        src = self.audio
        chunk = np.zeros((n, 2), np.float32)
        lo, hi = max(a, 0), min(b, len(src))
        if hi > lo:
            chunk[lo - a:hi - a] = src[lo:hi]
        self.rb.process(np.ascontiguousarray(chunk.T))
        self.read_ptr = b

    def seek(self, pos: float, rate: float):
        """Start over at source position pos (samples, may be negative)."""
        self.rb.reset()
        self.rate = rate
        self.rb.time_ratio = 1.0 / rate
        pad = self.rb.get_preferred_start_pad()
        delay = self.rb.get_start_delay()
        # feed "pad" samples before pos, so that the output after start_delay
        # corresponds to pos
        self.read_ptr = pos - pad
        need = delay
        while need > 0:
            while self.rb.available() < min(need, 4096):
                self._feed(max(self.rb.get_samples_required(), 256))
            k = min(need, self.rb.available())
            self.rb.retrieve(k)
            need -= k
        self.pos = float(pos)
        self._lag_samples = []
        self._lag0 = None

    def read(self, n: int, target_end: float, nominal_rate: float) -> np.ndarray:
        """n output samples. target_end = source position where the block should end
        according to the clock; nominal_rate = source samples per output sample per the tempo."""
        if self.pos is None or abs((self.pos + n * nominal_rate) - target_end) > RESEEK * self.sr:
            self.seek(target_end - n * nominal_rate, nominal_rate)
        err = target_end - (self.pos + n * nominal_rate)          # samples
        corr = np.clip(CORR_GAIN * err / max(n, 1), -MAX_CORR * nominal_rate,
                       MAX_CORR * nominal_rate)
        rate = nominal_rate + corr
        self.rb.time_ratio = 1.0 / rate
        self.rate = rate
        while self.rb.available() < n:
            self._feed(max(self.rb.get_samples_required(), 256))
        out = self.rb.retrieve(n).T
        self.pos += n * rate
        lag = self.read_ptr - self.pos
        if self._lag0 is None:
            self._lag_samples.append(lag)
            if len(self._lag_samples) >= CALIB_BLOCKS:
                self._lag0 = float(np.mean(self._lag_samples))
        else:
            # pull the estimate towards the real consumption (read_ptr - normal level)
            alpha = min(1.0, n / (TRACK_TAU * self.sr))
            self.pos += alpha * ((self.read_ptr - self._lag0) - self.pos)
        return out
