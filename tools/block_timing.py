"""Engine time per block (keylock finer, compressor on, with a transition)."""
import glob, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from autodj.director import BLOCK, Director
    from autodj.play import warm_up
    paths = [glob.glob(str(ROOT / "testmusik" / g))[0] for g in ("*Lisa*", "*Moon*")]
    dj = Director(paths, keylock=sys.argv[1] if len(sys.argv) > 1 else "finer", mbc=True,
                  log=lambda m: None)
    warm_up(dj.sr)
    dj.immediate = True
    dj.start_first()
    dj.key("m")
    ts = []
    for i in range(int(100 * dj.sr / BLOCK)):
        dj.tick(sync=True)
        t = time.perf_counter()
        dj.mx.render(BLOCK)
        ts.append(time.perf_counter() - t)
    dj.shutdown(wait=True)
    ts = np.array(ts[5:]) * 1000
    print(f"block {BLOCK / dj.sr * 1000:.1f} ms: median {np.median(ts):.1f} ms, "
          f"p99 {np.percentile(ts, 99):.1f} ms, max {ts.max():.1f} ms")
