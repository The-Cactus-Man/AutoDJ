"""Test the built app in Windows Sandbox: a clean Windows without Python or ffmpeg.

    .venv\\Scripts\\python tools\\sandbox_check.py

Needs dist\\AutoDJ-<version>-win64.zip and -setup.exe (packaging\\build.py --installer)
and the Windows Sandbox feature. Copies three test tracks to tools\\out\\sandbox_media\\
(an m4a made from a FLAC in testmusik\\, a damaged MP3 that libsndfile rejects, a FLAC),
starts the sandbox with tools\\sandbox_inside.ps1, waits until it has finished (the
sandbox shuts itself down) and prints its log. Results: tools\\out\\sandbox\\.
The sandbox opens a window while it runs; the app is silent throughout.
"""

import glob
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tools" / "out" / "sandbox"
MEDIA = ROOT / "tools" / "out" / "sandbox_media"
SANDBOX = Path(r"C:\Windows\System32\WindowsSandbox.exe")


def prepare_media():
    if MEDIA.exists():
        shutil.rmtree(MEDIA)
    MEDIA.mkdir(parents=True)
    flac = sorted(glob.glob(str(ROOT / "testmusik" / "*.flac")))[0]
    shutil.copy(flac, MEDIA)
    damaged = glob.glob(str(ROOT / "testmusik" / "*Emerald*.mp3"))[0]   # libsndfile rejects it
    shutil.copy(damaged, MEDIA)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", flac, "-t", "90", "-c:a", "aac",
                    "-b:a", "192k", str(MEDIA / "test.m4a")], check=True)


def main():
    if not SANDBOX.exists():
        sys.exit("Windows Sandbox is not available (enable the feature and restart).")
    dist = ROOT / "dist"
    if not list(dist.glob("AutoDJ-*-win64.zip")) or not list(dist.glob("AutoDJ-*-setup.exe")):
        sys.exit("Build first: .venv\\Scripts\\python packaging\\build.py --installer")
    prepare_media()
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    wsb = ROOT / "tools" / "out" / "autodj_test.wsb"
    wsb.write_text(f"""<Configuration>
  <Networking>Disable</Networking>
  <MappedFolders>
    <MappedFolder><HostFolder>{dist}</HostFolder><SandboxFolder>C:\\dist</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder>
    <MappedFolder><HostFolder>{MEDIA}</HostFolder><SandboxFolder>C:\\media</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder>
    <MappedFolder><HostFolder>{ROOT / "tools"}</HostFolder><SandboxFolder>C:\\tools</SandboxFolder><ReadOnly>true</ReadOnly></MappedFolder>
    <MappedFolder><HostFolder>{OUT}</HostFolder><SandboxFolder>C:\\out</SandboxFolder><ReadOnly>false</ReadOnly></MappedFolder>
  </MappedFolders>
  <LogonCommand>
    <Command>powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\\tools\\sandbox_inside.ps1</Command>
  </LogonCommand>
</Configuration>
""", encoding="utf-8")
    print(f"Starting Windows Sandbox ({wsb}) …", flush=True)
    subprocess.Popen(["cmd", "/c", "start", "", str(wsb)])
    t0 = time.time()
    while not (OUT / "done.txt").exists():
        if time.time() - t0 > 20 * 60:
            print("Timed out after 20 minutes.")
            break
        time.sleep(10)
    log = OUT / "inside.log"
    print(log.read_text(encoding="utf-8-sig", errors="replace") if log.exists() else "(no log)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
