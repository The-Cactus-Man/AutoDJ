"""Collect the source code of the GPL software bundled in the app, for a release.

    .venv\\Scripts\\python packaging\\gpl_sources.py

Downloads the exact upstream source archives (pinned below) into
dist/AutoDJ-<version>-gpl-sources.zip, with SOURCES.txt listing each file's
origin and SHA-256. Published next to the app on every release, so the
"corresponding source" of the GPL parts is available from the same place as the
binaries (AutoDJ's own source is the release's tag on GitHub).

The pins follow requirements.txt. When av or pylibrb is upgraded, update them:
- av (PyAV) X: its scripts/ffmpeg-latest.json names the pyav-ffmpeg release;
  that release's scripts/pkg.py has the FFmpeg, x264, x265 and fribidi URLs.
- pylibrb X: vcpkg-configuration.json names the pylibrb_vcpkg registry commit;
  its ports/rubberband and ports/fftw3 give the versions.
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

# (component, licence, URL) - for av==19.1.0 (FFmpeg 9.1, pyav-ffmpeg 9.1-2)
# and pylibrb==0.1.2 (Rubber Band 3.3.0, pylibrb_vcpkg 3cef632)
SOURCES = [
    ("FFmpeg 9.1", "GPL-2.0-or-later (as built)",
     "https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz"),
    ("x264 (0480cb05)", "GPL-2.0-or-later",
     "https://code.videolan.org/videolan/x264/-/archive/0480cb05fa188d37ae87e8f4fd8f1aea3711f7ee/"
     "x264-0480cb05fa188d37ae87e8f4fd8f1aea3711f7ee.tar.bz2"),
    ("x265 4.3", "GPL-2.0-or-later",
     "https://github.com/Multicorewareinc/x265/releases/download/4.3/x265_4.3.tar.gz"),
    ("fribidi 1.0.18", "LGPL-2.1-or-later",
     "https://github.com/fribidi/fribidi/releases/download/v1.0.18/fribidi-1.0.18.tar.xz"),
    ("pyav-ffmpeg 9.1-2 (build scripts for FFmpeg and its libraries)", "BSD-3-Clause",
     "https://github.com/PyAV-Org/pyav-ffmpeg/archive/refs/tags/9.1-2.tar.gz"),
    ("PyAV 19.1.0", "BSD-3-Clause",
     "https://github.com/PyAV-Org/PyAV/archive/refs/tags/v19.1.0.tar.gz"),
    ("Rubber Band Library 3.3.0", "GPL-2.0-or-later",
     "https://github.com/breakfastquay/rubberband/archive/refs/tags/v3.3.0.tar.gz"),
    ("FFTW 3.3.10 (built into Rubber Band)", "GPL-2.0-or-later",
     "https://www.fftw.org/fftw-3.3.10.tar.gz"),
    ("libsamplerate 0.2.2 (built into Rubber Band)", "BSD-2-Clause",
     "https://github.com/libsndfile/libsamplerate/archive/refs/tags/0.2.2.tar.gz"),
    ("pylibrb 0.1.2", "GPL-2.0",
     "https://files.pythonhosted.org/packages/c9/96/4ed0cedacc7763c11b44a238240ae037f2290120fd619039aadff466a02d/pylibrb-0.1.2.tar.gz"),
    ("pylibrb_vcpkg 3cef632 (build recipes for Rubber Band, FFTW, libsamplerate)", "MIT",
     "https://github.com/pawel-glomski/pylibrb_vcpkg/archive/"
     "3cef6329d23401941500effc99bb27ff7581ada5.tar.gz"),
]


def version() -> str:
    text = (ROOT / "autodj" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'__version__ = "([^"]+)"', text).group(1)


def fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "autodj-release-build"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def file_name(name: str, url: str) -> str:
    """The upstream file name; GitHub tag archives get the component's name instead."""
    tail = url.rstrip("/").split("/")[-1]
    if "/archive/" in url and "github.com" in url:
        ext = re.search(r"\.tar\.(gz|bz2|xz)$", tail).group(0)
        tail = re.sub(r"[^A-Za-z0-9.]+", "-", name.split(" (")[0]).strip("-") + ext
    return tail


def main():
    ver = version()
    work = DIST / "gpl-sources"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    lines = [f"Source code of the GPL software bundled in AutoDJ {ver}",
             "AutoDJ's own source: https://github.com/The-Cactus-Man/AutoDJ (tag v" + ver + ")", ""]
    for name, lic, url in SOURCES:
        dest = work / file_name(name, url)
        print(f"{name} …", flush=True)
        fetch(url, dest)
        sha = hashlib.sha256(dest.read_bytes()).hexdigest()
        lines += [f"{name}  [{lic}]", f"  file:   {dest.name}", f"  from:   {url}",
                  f"  sha256: {sha}", ""]
    (work / "SOURCES.txt").write_text("\n".join(lines), encoding="utf-8")
    out = DIST / f"AutoDJ-{ver}-gpl-sources.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:     # the archives are compressed already
        for f in sorted(work.iterdir()):
            z.write(f, f"AutoDJ-{ver}-gpl-sources/{f.name}")
    shutil.rmtree(work)
    print(f"{out.name}  {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
