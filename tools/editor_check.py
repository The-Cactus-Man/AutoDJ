"""Silent test of the track editor: opens it for one track, saves screenshots,
moves the phrase start, sets a marker, saves (captured, nothing written),
and plays a preview at gain 0.

    .venv\\Scripts\\python tools\\editor_check.py [track glob] [out folder]

Does not touch state.json or corrections.json and never plays audible sound.
"""

import glob
import hashlib
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    import autodj.gui.app as A
    from autodj import paths

    pat = sys.argv[1] if len(sys.argv) > 1 else "*Lisa*"
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tools" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    corr_file = paths.CORRECTIONS_FILE
    md5 = lambda: hashlib.md5(corr_file.read_bytes()).hexdigest() if corr_file.exists() else None  # noqa: E731
    before = md5()

    app = QApplication([])
    A.dark(app)
    track = glob.glob(str(ROOT / "testmusik" / pat))[0]
    w = A.MainWindow([track], silent=True)
    w.resize(1400, 900)
    w.show()
    saved = []
    w.apply_correction = lambda path, fields: saved.append(fields)
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Discard)
    t0 = time.time()
    st = {"step": 0, "ed": None, "t": 0.0}
    fails = []

    def check(cond, what):
        print(("  ok   " if cond else "  FAIL ") + what, flush=True)
        if not cond:
            fails.append(what)

    def step():
        try:
            ed = st["ed"]
            s = st["step"]
            if s == 0:
                w.open_editor(track)
                st["ed"] = w.editors[track]
                st["step"] = 1
            elif s == 1:
                if ed.a is not None and ed.wave_ready() and ed.audio is not None:
                    print(f"ready after {time.time() - t0:.1f} s", flush=True)
                    a = ed.a
                    print(f"  phrase {ed.L} bars from bar {ed.o + 1}; scores {ed.phrase_scores()}")
                    print(f"  markers {ed.marks}")
                    check(len(a['bars'].get('change', [])) > 0, "analysis has per-bar change")
                    ed.grab().save(str(out_dir / "editor_1.png"))
                    st["step"] = 2
                elif time.time() - t0 > 240:
                    check(False, "editor became ready within 240 s")
                    st["step"] = 99
            elif s == 2:
                o0 = ed.o
                ed.focus_bar = ed.nearest_phrase(40)
                ed.shift_phrase(1)
                check(ed.pending().get("phrase_offset_bars") == (o0 + 1) % ed.L, "→ moves the phrase start")
                check((ed.focus_bar - ed.o) % ed.L == 0, f"focus follows the phrase start ({ed.focus_bar})")
                ed.set_length(16 if ed.L != 16 else 8)
                check((ed.focus_bar - ed.o) % ed.L == 0, "focus stays on a phrase start after a length change")
                ed.revert()
                check(ed.pending() == {}, "revert clears the changes")
                bo = ed.marks["bass_out"]
                ed.marks["bass_out"] = bo + 4
                ed._refresh()
                p = ed.pending()
                check("bass_out" in p and isinstance(p["bass_out"], str), f"moved bass out is pending ({p})")
                ed.grab().save(str(out_dir / "editor_2.png"))
                ed.save()
                check(saved and "bass_out" in saved[-1], f"save sends the correction ({saved[-1:]})")
                check(not ed.dirty() and not ed.save_btn.isEnabled(), "nothing pending while re-analysing")
                ed.waiting = False          # nothing was really saved: back to the analysis
                ed.revert()
                ed.view.show_around(20.0, 16)       # working at the start of the track
                ed.last_t = 20.0
                view = (ed.view.t0, ed.view.spp)
                ed.focus_bar = None                 # as after a downbeat/beat/tempo change
                ed._load(dict(ed.a))                # the re-analysis arrives
                check((ed.view.t0, ed.view.spp) == view, "the view stays put after a reload")
                fb = ed.a["bars"]["start"][ed.focus_bar]
                check(abs(fb - 20.0) < 4 * ed.L * ed.a["bar_seconds"], f"Enter targets where you work ({fb:.1f} s)")
                ed.view.fit()
                ed.play_from(60.0)
                st["t"] = time.time()
                st["step"] = 3
            elif s == 3:
                if time.time() - st["t"] > 1.5:
                    pos = ed.preview.position()
                    check(ed.preview.playing and 60.0 < pos < 62.5, f"preview plays (pos {pos:.2f} s)")
                    check(ed.preview.gain == 0.0, "preview is silent")
                    ed.grab().save(str(out_dir / "editor_3.png"))
                    ed.audition()
                    check(ed.preview.playing, "Enter-audition plays")
                    ed.stop()
                    check(not ed.preview.playing, "stop")
                    st["step"] = 99
            if st["step"] == 99:
                check(md5() == before, "corrections.json untouched")
                for e in list(w.editors.values()):
                    e.close()
                w.s.dj.shutdown(wait=True)
                w.wave_pool.shutdown(wait=True)
                print("FAILED: " + ", ".join(fails) if fails else "ALL OK", flush=True)
                app.exit(1 if fails else 0)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            app.exit(2)

    timer = QTimer()
    timer.timeout.connect(step)
    timer.start(200)
    rc = app.exec()
    sys.stdout.flush()
    import os
    os._exit(rc)
