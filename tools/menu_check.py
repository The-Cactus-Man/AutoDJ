"""Show the right-click menu entries for a track (no playback, nothing saved)."""
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication

    import autodj.gui.app as A
    from autodj.analyze import analyze_file
    from autodj.director import make_track

    def show(menu, pos):
        for a in menu.actions():
            if a.menu():
                print("  ▸", a.text(), [x.text() for x in a.menu().actions()])
            else:
                print("   ", a.text() or "────")
        return None
    A.MainWindow._exec_menu = staticmethod(show)
    app = QApplication([])
    A.dark(app)
    p = glob.glob(str(ROOT / "testmusik" / "*Prodigy*"))[0]
    w = A.MainWindow([], silent=True)
    tr = make_track(p, analyze_file(p, png=False), 48000)
    w.mark_menu("A", tr, 30.0, QPoint(0, 0), True)
    w.s.dj.shutdown(wait=True)
    w.wave_pool.shutdown(wait=True)
