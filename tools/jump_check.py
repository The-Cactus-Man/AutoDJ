"""Offline test of "jump to mix" (Ctrl+J): plays Lisa → Moon, jumps once the
plan exists and writes mix/jumptest.flac. Does not touch the queue or corrections."""
import glob, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    import soundfile as sf
    from autodj.director import BLOCK, Director
    from autodj.play import warm_up
    paths = [glob.glob(str(ROOT / "testmusik" / g))[0] for g in ("*Lisa*", "*Moon*")]
    log = []
    dj = Director(paths, keylock="finer", mbc=True, log=lambda m: (log.append(m), print(f"[{dj.mx.clock.beat / 4:7.1f}] {m}")))
    warm_up(dj.sr)
    dj.immediate = True
    dj.start_first()
    out = []
    jumped = None
    for i in range(int(90 * dj.sr / BLOCK)):
        dj.tick(sync=True)
        if jumped is None and dj.plan and i * BLOCK / dj.sr > 10:
            jumped = i
            dj.key("j")
        out.append(dj.mx.render(BLOCK))
    dj.shutdown(wait=True)
    y = np.concatenate(out)
    sf.write(ROOT / "mix" / "jumptest.flac", y, dj.sr, subtype="PCM_24")
    print(f"jump at {jumped * BLOCK / dj.sr:.1f} s; peak {np.abs(y).max():.3f}; "
          f"rms per 10 s:", " ".join(f"{20 * np.log10(np.sqrt(np.mean(c ** 2)) + 1e-9):.0f}"
                                     for c in np.array_split(y, 9)))
