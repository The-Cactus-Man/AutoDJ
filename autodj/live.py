"""Live playback of a Director: pre-render thread + WASAPI stream.

Used by both the command line (director.py) and the GUI. Keeps track of which
master beat is heard right now, so the waveforms can follow the sound.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

BLOCK = 4096            # 85 ms at 48 kHz
SMOOTH_S = 0.5          # smoothing of the playhead in the display
AHEAD_BLOCKS = 24       # pre-rendering: about 2 s


class LivePlayer:
    def __init__(self, dj, silent: bool = False, ahead: int = AHEAD_BLOCKS):
        self.dj = dj
        self.mx = dj.mx
        self.sr = dj.sr
        self.gain = 0.0 if silent else 1.0
        self.ahead = ahead
        self.q: queue.Queue = queue.Queue(maxsize=ahead)
        self.stop_ev = threading.Event()
        self.finished = threading.Event()
        self.stats = {"worst": 0.0, "under": 0, "empty": 0, "err": None}
        self.stream = None
        self.thread = None
        # what is playing now: (beat at the block start, beat at the end, time
        # the sound card took the block, DAC time of the block's first sample)
        self._now = None
        self._sm = None          # (smoothed beat, perf_counter) for heard_beat
        self._latency = 0.0
        self.stop_when_done = True

    # ------------------------------------------------------------ threads
    def _producer(self):
        mx = self.mx
        try:
            while not self.stop_ev.is_set():
                if self.dj.done and self.stop_when_done:
                    self.q.put(None)
                    return
                b0 = mx.clock.beat
                t = time.perf_counter()
                blk = (mx.render(BLOCK) * self.gain).astype(np.float32)
                b1 = mx.clock.beat
                self.stats["worst"] = max(self.stats["worst"], time.perf_counter() - t)
                while not self.stop_ev.is_set():
                    try:
                        self.q.put((blk, b0, b1), timeout=0.2)
                        break
                    except queue.Full:
                        pass
        except Exception as e:  # noqa: BLE001
            self.stats["err"] = e
            self.q.put(None)

    def _callback(self, outdata, frames, time_info, status):
        import sounddevice as sd
        if status.output_underflow:
            self.stats["under"] += 1
        try:
            item = self.q.get_nowait()
        except queue.Empty:
            outdata[:] = 0
            self.stats["empty"] += 1
            return
        if item is None:
            outdata[:] = 0
            raise sd.CallbackStop
        blk, b0, b1 = item
        outdata[:] = blk
        # outputBufferDacTime: when the first sample is heard (the stream's clock)
        lat = max(0.0, time_info.outputBufferDacTime - time_info.currentTime)
        self._now = (b0, b1, time.perf_counter() + lat)

    # ------------------------------------------------------------ control
    def start(self, tick=None):
        """Start pre-rendering, wait until the buffer is full, open the stream."""
        import sounddevice as sd
        from .play import warm_up
        warm_up(self.sr)
        self.thread = threading.Thread(target=self._producer, daemon=True)
        self.thread.start()
        while self.q.qsize() < self.ahead and self.thread.is_alive():
            (tick or self.dj.tick)()
            time.sleep(0.05)
        wasapi = [i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"]]
        device = sd.query_hostapis(wasapi[0])["default_output_device"] if wasapi else None
        self.stream = sd.OutputStream(samplerate=self.sr, blocksize=BLOCK, channels=2,
                                      dtype="float32", device=device, latency="high",
                                      callback=self._callback,
                                      finished_callback=self.finished.set)
        self.stream.start()

    def stop(self):
        self.stop_ev.set()
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.finished.set()

    def heard_beat_raw(self) -> float:
        """The master beat heard right now, straight from the latest block. Jumps
        a few ms at each block (the sound card's timestamps jitter)."""
        now = self._now
        if now is None:
            return self.mx.clock.beat - self.q.qsize() * BLOCK / self.sr * self.mx.clock.bpm / 60
        b0, b1, t_dac = now
        f = (time.perf_counter() - t_dac) / (BLOCK / self.sr)
        return b0 + (b1 - b0) * min(max(f, 0.0), 1.5)

    def heard_beat(self) -> float:
        """Like heard_beat_raw but smoothed for the display: runs at the block's
        rate and is pulled towards the measured value with time constant SMOOTH_S.
        Never goes backwards; for large differences (> 0.25 beat) it jumps directly."""
        raw = self.heard_beat_raw()
        t = time.perf_counter()
        now = self._now
        if now is None or self._sm is None:
            self._sm = (raw, t)
            return raw
        b0, b1, _ = now
        rate = (b1 - b0) / (BLOCK / self.sr)          # beats per second right now
        prev, t_prev = self._sm
        dt = max(0.0, t - t_prev)
        pred = prev + rate * dt
        err = raw - pred
        if abs(err) > 0.25:
            pred = raw
        else:
            pred += err * min(1.0, dt / SMOOTH_S)
        pred = max(pred, prev)
        self._sm = (pred, t)
        return pred

    def buffered(self) -> int:
        return self.q.qsize()
