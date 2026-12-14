# PyInstaller spec for AutoDJ (one-folder build).
# Build:  .venv\Scripts\pyinstaller packaging\autodj.spec --noconfirm
import re
from importlib import metadata
from pathlib import Path

from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct,
                                                 StringTable, VarFileInfo, VarStruct,
                                                 VSVersionInfo)

ROOT = Path(SPECPATH).parent
VERSION = re.search(r'__version__ = "([^"]+)"',
                    (ROOT / "autodj" / "__init__.py").read_text(encoding="utf-8")).group(1)


# Licence texts of the bundled packages -> licenses/<package>/ in the build
def licence_files():
    out = []
    for dist in ("av", "numpy", "scipy", "pylibrb", "pyloudnorm", "PySide6_Essentials",
                 "shiboken6", "sounddevice", "soundfile", "soxr"):
        files = metadata.distribution(dist).files or []
        for f in files:
            name = f.name.lower()
            if "commercial" in name:          # Qt: we use it under the LGPL
                continue
            if "dist-info" in str(f) and ("licen" in name or "copying" in name or "notice" in name):
                out.append((str(f.locate()), f"licenses/{dist}"))
    import _soundfile_data
    out.append((str(Path(_soundfile_data.__file__).parent / "COPYING"), "licenses/libsndfile"))
    for f in (ROOT / "packaging" / "licenses").iterdir():
        out.append((str(f), "licenses"))
    for f in (ROOT / "autodj" / "gui" / "fonts").glob("OFL-*.txt"):
        out.append((str(f), "licenses/fonts"))
    return out


a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT)],
    datas=[(str(ROOT / "autodj" / "gui" / "fonts"), "autodj/gui/fonts"),
           (str(ROOT / "autodj" / "gui" / "icons"), "autodj/gui/icons"),
           (str(ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
           (str(ROOT / "LICENSE"), ".")] + licence_files(),
    hiddenimports=["av"],
    excludes=["matplotlib", "tkinter", "IPython", "pytest", "setuptools",
              "PySide6.QtNetwork", "PySide6.QtOpenGL"],
    noarchive=False,
)

# Qt parts the app never uses: software OpenGL fallback (the UI paints with
# QPainter), Qt's own translations (the UI is English only), and the network
# plugins. PortAudio: only the 64-bit DLL without ASIO is used (the ASIO SDK's
# licence does not go with the GPL), so the other builds are left out.
DROP = ("opengl32sw.dll", "Qt6Network.dll", "/translations/", "/plugins/tls/",
        "/plugins/networkinformation/", "-asio.dll", "libportaudio32bit",
        "libportaudioarm64", "libportaudio.dylib")


def keep(entry):
    dest = "/" + entry[0].replace("\\", "/")
    return not any(d in dest for d in DROP)


a.binaries = [b for b in a.binaries if keep(b)]
a.datas = [d for d in a.datas if keep(d)]

nums = tuple(int(x) for x in VERSION.split(".")) + (0,) * (4 - len(VERSION.split(".")))
version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=nums, prodvers=nums),
    kids=[StringFileInfo([StringTable("040904B0", [
        StringStruct("CompanyName", "The Cactus Man"),
        StringStruct("FileDescription", "AutoDJ"),
        StringStruct("FileVersion", VERSION),
        StringStruct("InternalName", "AutoDJ"),
        StringStruct("LegalCopyright", "GPL-3.0-or-later"),
        StringStruct("OriginalFilename", "AutoDJ.exe"),
        StringStruct("ProductName", "AutoDJ"),
        StringStruct("ProductVersion", VERSION)])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])])])

pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="AutoDJ",
          console=False, upx=False,
          icon=str(ROOT / "autodj" / "gui" / "icons" / "autodj.ico"),
          version=version_info)
coll = COLLECT(exe, a.binaries, a.datas, name="AutoDJ", upx=False)
