"""Silent test: looks for audio glitches while the next track loads.

Starts the app without sound (gain 0, but the audio stream really runs), plays
three tracks, jumps to the mix (Ctrl+J) so a transition and the next load
happen, and logs every callback from the sound card. A glitch shows as a
callback that comes late (a gap) or as an underflow flag. Events from the log
and the GUI's slow frames are printed with their time, so gaps can be tied to
what happened.

    .venv\\Scripts\\python tools\\glitch_probe.py [seconds] [extra tracks]

extra tracks: after the start, queue this many more tracks (taken from the
app's analysis cache) so they are analysed while the mix plays. Then all data
and the cache go to a temporary folder (AUTODJ_DATA), so everything is
analysed afresh and the app's own cache is not touched.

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
    n_extra = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    extra = []
    if n_extra:
        import json
        import tempfile
        for f in sorted((ROOT / "cache").rglob("*.json")):
            try:
                fp = json.loads(f.read_text(encoding="utf-8")).get("file")
            except (OSError, ValueError):
                continue
            if fp and Path(fp).exists() and fp not in extra:
                extra.append(fp)
        extra = extra[:n_extra]
        tmp = tempfile.TemporaryDirectory()
        os.environ["AUTODJ_DATA"] = tmp.name      # before autodj is imported; children inherit it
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

    # watchdog: when a render block runs long, note what every thread is doing
    # (the one holding the GIL is what stalls the audio)
    import threading
    import traceback
    from autodj.engine.core import Mixer
    render_start = {"t": None, "dumped": False}
    orig_render = Mixer.render

    def timed_render(self, n):
        render_start["t"], render_start["dumped"] = time.perf_counter(), False
        try:
            return orig_render(self, n)
        finally:
            d = time.perf_counter() - render_start["t"]
            render_start["t"] = None
            if d > 0.15:
                ev(f"slow render block {d * 1000:.0f} ms")
    Mixer.render = timed_render

    def watchdog():
        me = threading.get_ident()
        names = {}
        while True:
            time.sleep(0.05)
            t = render_start["t"]
            if t is None or render_start["dumped"] or time.perf_counter() - t < 0.3:
                continue
            render_start["dumped"] = True
            names = {th.ident: th.name for th in threading.enumerate()}
            for tid, fr in sys._current_frames().items():
                if tid == me:
                    continue
                stack = traceback.extract_stack(fr)
                own = [f for f in stack if "autodj" in f.filename or "site-packages" in f.filename
                       or "concurrent" in f.filename or "multiprocessing" in f.filename]
                tail = (own or stack)[-4:]
                txt = " <- ".join(f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in reversed(tail))
                ev(f"  [stall {names.get(tid, tid)}] {txt}")
    threading.Thread(target=watchdog, daemon=True, name="watchdog").start()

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
        if extra and w.s.player and not st.get("added") and t > 8:
            st["added"] = 1
            w.add_paths(extra)
            ev(f"queued {len(extra)} tracks for analysis")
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
            print(f"  {t:7.2f}  {e[:400]}")
        sys.stdout.flush()                 # before closing: a running analysis can take a while
        # the worker processes, taken before shutdown empties the list
        procs = [pr for pool in (w.s.dj.pool, w.s.dj.repool, w.wave_pool)
                 for pr in list((getattr(pool, "_processes", None) or {}).values())]
        w.force_close = True
        w.close()
        w.s.dj.shutdown(wait=False)
        w.wave_pool.shutdown(wait=False, cancel_futures=True)
        for pr in procs:                   # do not leave workers behind
            pr.terminate()
        os._exit(0)

    tm = QTimer()
    tm.timeout.connect(poll)
    tm.start(500)
    app.exec()
