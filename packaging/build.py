"""Build the Windows app and pack it for download.

    .venv\\Scripts\\python packaging\\build.py [--no-build] [--installer]

1. PyInstaller (packaging/autodj.spec) -> dist/AutoDJ/  (skipped with --no-build)
2. dist/AutoDJ-<version>-win64.zip: the folder AutoDJ/ with AutoDJ.exe and portable.txt
   (portable: its data stays in AutoDJ/data); unpack and run
3. with --installer: dist/AutoDJ-<version>-setup.exe via Inno Setup (packaging/autodj.iss)

Prints the size and SHA-256 of each file, for the release notes.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
APP = DIST / "AutoDJ"


def version() -> str:
    text = (ROOT / "autodj" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__ = "([^"]+)"', text).group(1)


def build():
    if APP.exists():
        shutil.rmtree(APP)
    subprocess.run([sys.executable, "-m", "PyInstaller", str(ROOT / "packaging" / "autodj.spec"),
                    "--noconfirm", "--distpath", str(DIST),
                    "--workpath", str(ROOT / "build")], check=True, cwd=ROOT)


PORTABLE_TXT = """\
AutoDJ portable

While this file is next to AutoDJ.exe, AutoDJ keeps everything it saves (the
queue, settings, corrections, the analysis cache and the log files) in the
folder "data" beside it, and nothing in your user profile. Move the whole
AutoDJ folder and your data goes with it.

Delete this file to keep the data in your user profile instead
(%APPDATA%\\AutoDJ and %LOCALAPPDATA%\\AutoDJ), as the installed version does.
"""


def make_zip(ver: str) -> Path:
    """The portable build: the app folder plus portable.txt (data stays in AutoDJ\\data)."""
    out = DIST / f"AutoDJ-{ver}-win64.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(APP.rglob("*")):
            if f.is_file():
                z.write(f, Path("AutoDJ") / f.relative_to(APP))
        z.writestr("AutoDJ/portable.txt", PORTABLE_TXT.replace("\n", "\r\n"))
    return out


def find_iscc() -> str | None:
    for p in (shutil.which("iscc"),
              os.path.expandvars(r"%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"),
              os.path.expandvars(r"%ProgramFiles%\Inno Setup 6\ISCC.exe"),
              os.path.expandvars(r"%LocalAppData%\Programs\Inno Setup 6\ISCC.exe")):
        if p and Path(p).exists():
            return p
    return None


def make_installer(ver: str) -> Path:
    iscc = find_iscc()
    if iscc is None:
        sys.exit("Inno Setup 6 (ISCC.exe) was not found: install it from https://jrsoftware.org/isinfo.php")
    subprocess.run([iscc, f"/DAppVersion={ver}", f"/O{DIST}",
                    str(ROOT / "packaging" / "autodj.iss")], check=True, cwd=ROOT)
    return DIST / f"AutoDJ-{ver}-setup.exe"


def describe(f: Path):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    print(f"{f.name}  {f.stat().st_size / 1e6:.1f} MB  sha256 {h.hexdigest()}")


def main():
    ver = version()
    if "--no-build" not in sys.argv:
        build()
    if not (APP / "AutoDJ.exe").exists():
        sys.exit(f"{APP / 'AutoDJ.exe'} is missing: build first")
    files = [make_zip(ver)]
    if "--installer" in sys.argv:
        files.append(make_installer(ver))
    print()
    for f in files:
        describe(f)


if __name__ == "__main__":
    main()
