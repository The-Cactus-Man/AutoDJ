"""Silent GUI test: starts the app without sound (gain 0), plays for a while,
measures how smoothly the waveform scrolls and saves a screenshot.

    .venv\\Scripts\\python tools\\gui_smoke.py [full|compact|minimal] [out folder]

Does not touch state.json (silent mode) and never plays audible sound.
"""

import glob
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    import autodj.gui.app as A

    layout = sys.argv[1] if len(sys.argv) > 1 else "full"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tools" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    paint = []
    orig = A.ZoomView.paintEvent

    def timed(self, ev):
        t = time.perf_counter()
        orig(self, ev)
        paint.append(time.perf_counter() - t)
    A.ZoomView.paintEvent = timed
    app = QApplication([])
    A.dark(app)
    music = ROOT / "testmusik"
    tracks = [glob.glob(str(music / "*Lisa*"))[0], glob.glob(str(music / "*Moon*"))[0]]
    w = A.MainWindow(tracks, silent=True)
    w.resize(1600, 1000)
    w.show()
    w.set_layout(layout)
    rec = []
    orig_frame = w.frame

    def frame():
        orig_frame()
        pl = w.s.player
        if pl is not None and pl._now is not None:
            rec.append((time.perf_counter(), w.s.heard, pl.heard_beat_raw()))
    w.frame_timer.timeout.disconnect()
    w.frame_timer.timeout.connect(frame)
    t0 = time.time()
    st = {"go": 0}

    def finish():
        try:
            if len(rec) > 200:
                r = np.array(rec[120:])
                t, sm, raw = r[:, 0], r[:, 1], r[:, 2]
                dt = np.diff(t) * 1000
                print(f"frames {len(r)}, interval ms: median {np.median(dt):.1f}, "
                      f"p95 {np.percentile(dt, 95):.1f}, max {dt.max():.1f}")
                bpp = A.ZOOM_BEATS / max(1, w.decks["A"].zoom.width())
                for name, v in (("smoothed", sm), ("raw", raw)):
                    fit = np.polyval(np.polyfit(t, v, 1), t)
                    e = (v - fit) / bpp
                    print(f"{name:9s}: deviation {np.std(e):.2f} px (max {np.abs(e).max():.2f}), "
                          f"step sd {np.std(np.diff(v) / bpp):.2f} px")
            if paint:
                pp = np.array(paint) * 1000
                print(f"ZoomView paint ms: median {np.median(pp):.2f}, p95 {np.percentile(pp, 95):.2f}, "
                      f"max {pp.max():.1f}")
            print("stats", w.s.player.stats if w.s.player else None)
            shot = out_dir / f"layout_{layout}.png"
            w.grab().save(str(shot))
            print("screenshot", shot)
        except Exception:
            traceback.print_exc()
        w.force_close = True
        w.close()
        w.s.dj.shutdown(wait=True)
        w.wave_pool.shutdown(wait=True, cancel_futures=True)
        os._exit(0)

    def poll():
        if not st["go"]:
            st["go"] = 1
            w.toggle_play()
        if len(rec) > 60 * 15 or time.time() - t0 > 100:
            finish()
    tm = QTimer()
    tm.timeout.connect(poll)
    tm.start(1000)
    app.exec()
