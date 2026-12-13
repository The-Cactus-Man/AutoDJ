"""Silent test: looks for audio glitches while the next track loads.

Starts the app without sound (gain 0, but the audio stream really runs), plays
three tracks, jumps to the mix (Ctrl+J) so a transition and the next load
happen, and logs every callback from the sound card. A glitch shows as a
callback that comes late (a gap) or as an underflow flag. Events from the log
and the GUI's slow frames are printed with their time, so gaps can be tied to
what happened.

    .venv\\Scripts\\python tools\\glitch_probe.py [seconds]

Does not touch state.json, the queue or the corrections.
"""

import glob
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    import autodj.gui.app as A
    import autodj.live as L

    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    T0 = time.perf_counter()
    events = []           # (t, text)

    def ev(text):
        events.append((time.perf_counter() - T0, text))

    import gc
    gc_t = {}

    def gc_cb(phase, info):
        if phase == "start":
            gc_t["t"] = time.perf_counter()
        else:
            d = time.perf_counter() - gc_t.get("t", time.perf_counter())
            if d > 0.01:
                ev(f"gc gen{info['generation']} {d * 1000:.0f} ms")
    gc.callbacks.append(gc_cb)

    cb_times = []
    orig_cb = L.LivePlayer._callback

    def cb(self, outdata, frames, time_info, status):
        cb_times.append((time.perf_counter() - T0, bool(status.output_underflow), self.q.qsize()))
        return orig_cb(self, outdata, frames, time_info, status)
    L.LivePlayer._callback = cb

    app = QApplication([])
    A.dark(app)
    music = ROOT / "testmusik"
    tracks = [glob.glob(str(music / g))[0] for g in ("*Lisa*", "*Moon*", "*Rez*")]
    w = A.MainWindow(tracks, silent=True)
    w.resize(1600, 1000)
    w.show()
    w.bridge.log.connect(lambda m: ev("LOG " + m.strip()))

    # slow frames in the GUI thread
    orig_frame = w.frame
    def frame():
        t = time.perf_counter()
        orig_frame()
        d = time.perf_counter() - t
        if d > 0.03:
            ev(f"slow GUI frame {d * 1000:.0f} ms")
    w.frame_timer.timeout.disconnect()
    w.frame_timer.timeout.connect(frame)

    st = {"go": 0, "jumps": 0}

    def poll():
        t = time.perf_counter() - T0
        if not st["go"]:
            st["go"] = 1
            w.toggle_play()
            ev("toggle_play")
        dj = w.s.dj
        if w.s.player and dj.plan and st["jumps"] < 2 and t > 12 + 25 * st["jumps"]:
            st["jumps"] += 1
            dj.key("j")
            ev("jump")
        if t > secs:
            finish()

    def finish():
        import numpy as np
        ct = np.array([c[0] for c in cb_times])
        if len(ct) > 2:
            dt = np.diff(ct) * 1000
            blk = L.BLOCK / 48000 * 1000
            print(f"callbacks {len(ct)}, interval ms median {np.median(dt):.1f}, "
                  f"max {dt.max():.1f} (block {blk:.1f})")
            print("underflows", sum(c[1] for c in cb_times), "stats", w.s.player.stats if w.s.player else None)
            bad = [(ct[i + 1], dt[i]) for i in range(len(dt)) if dt[i] > 1.6 * blk]
            for t, d in bad:
                print(f"  late callback at {t:7.2f} s: gap {d:.0f} ms")
        under = [c[0] for c in cb_times if c[1]]
        for t in under:
            print(f"  underflow at {t:7.2f} s")
        print("events:")
        for t, e in events:
            print(f"  {t:7.2f}  {e[:110]}")
        w.force_close = True
        w.close()
        w.s.dj.shutdown(wait=True)
        w.wave_pool.shutdown(wait=True, cancel_futures=True)
        sys.stdout.flush()
        os._exit(0)

    tm = QTimer()
    tm.timeout.connect(poll)
    tm.start(500)
    app.exec()
