# PyInstaller spec for AutoDJ (one-folder build).
# Build:  .venv\Scripts\pyinstaller packaging\autodj.spec --noconfirm
from pathlib import Path

ROOT = Path(SPECPATH).parent

a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "autodj" / "gui" / "fonts"), "autodj/gui/fonts")],
    excludes=["matplotlib", "tkinter", "IPython", "pytest",
              "PySide6.QtNetwork", "PySide6.QtOpenGL"],
    noarchive=False,
)

# Qt parts the app never uses: software OpenGL fallback (the UI paints with
# QPainter), Qt's own translations (the UI is English only), and the network
# plugins.
DROP = ("opengl32sw.dll", "Qt6Network.dll", "/translations/", "/plugins/tls/",
        "/plugins/networkinformation/")


def keep(entry):
    dest = "/" + entry[0].replace("\\", "/")
    return not any(d in dest for d in DROP)


a.binaries = [b for b in a.binaries if keep(b)]
a.datas = [d for d in a.datas if keep(d)]

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="AutoDJ",
          console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="AutoDJ", upx=False)
