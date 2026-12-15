"""Analyse one track → JSON + PNG in the cache.

Command line:
    python -m autodj.analyze testmusik            (every audio file in the folder)
    python -m autodj.analyze file1.flac file2.mp3 --force --workers 3
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import corrections, paths

ANALYSIS_VERSION = 48
ANALYSIS_SR = 22050
AUDIO_EXT = {".flac", ".mp3", ".ogg", ".oga", ".wav", ".m4a", ".mp4", ".aac", ".aiff", ".aif", ".opus", ".wma"}
DEFAULT_CACHE = paths.CACHE_DIR

# decoder warnings that mean nothing to us
IGNORED_WARNINGS = ("Estimating duration from bitrate", "Guessed Channel Layout")


# Intermediate results of the last track analysed with keep=True (the app's
# re-analysis process): {"track": (path, sha1), stage: {inputs: result}}.
_MEMO: dict = {}


def _memo(keep: bool, track: tuple, stage: str, inputs: tuple, fn):
    """fn() once per track, stage and inputs; copies, since later steps change them."""
    if not keep:
        return fn()
    if _MEMO.get("track") != track:
        _MEMO.clear()
        _MEMO["track"] = track
    box = _MEMO.setdefault(stage, {})
    if inputs not in box:
        box.clear()
        box[inputs] = fn()
    return copy.deepcopy(box[inputs]) if stage != "file" else box[inputs]


def prime(path: str) -> None:
    """Fill the memory for a track (the editor opened it), so that the first
    correction is quick too. Nothing is written."""
    if _MEMO.get("track") != (path, file_hash(path)):
        analyze_file(path, force=True, png=False, keep=True, save=False)


def file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_paths(cache: Path, path: str, digest: str):
    stem = Path(path).stem
    safe = "".join(c if c.isalnum() or c in " -_.()&'" else "_" for c in stem)[:80]
    return cache / f"{digest}.json", cache / f"{safe} [{digest[:8]}].png"


def load_cached(path: str, cache: Path = DEFAULT_CACHE) -> dict | None:
    digest = file_hash(path)
    js, _ = cache_paths(cache, path, digest)
    if js.exists():
        data = json.loads(js.read_text(encoding="utf-8"))
        if (data.get("analysis_version") == ANALYSIS_VERSION
                and data.get("corrections", {}) == corrections.for_file(path)):
            return data
    return None


def analyze_file(path: str, cache: Path = DEFAULT_CACHE, force: bool = False,
                 png: bool = True, keep: bool = False, save: bool = True) -> dict:
    """keep: remember the intermediate results of this track in this process, so that a
    re-analysis after a correction only redoes the steps that the correction affects.
    save: write the result to the cache."""
    import soxr
    from . import beatgrid as bgm, structure as stm, tonality
    from .decode import decode

    t_start = time.time()
    digest = file_hash(path)
    js, pngp = cache_paths(cache, path, digest)
    if not force and js.exists():
        data = json.loads(js.read_text(encoding="utf-8"))
        if (data.get("analysis_version") == ANALYSIS_VERSION
                and data.get("corrections", {}) == corrections.for_file(path)):
            return data

    corr = corrections.for_file(path)

    def file_stage():
        """Decoding and the measurements that no correction affects."""
        dec = decode(path)  # stereo, at the file's own sample rate
        warnings = [w for w in dec.warnings if not any(s in w for s in IGNORED_WARNINGS)]
        loud = tonality.loudness(dec.audio, dec.sr)
        y = dec.audio.mean(axis=1)
        if dec.sr != ANALYSIS_SR:
            n_out = int(np.ceil(len(y) * ANALYSIS_SR / dec.sr))
            y = soxr.resample(y, dec.sr, ANALYSIS_SR, quality="HQ")
            y = np.pad(y, (0, max(0, n_out - len(y))))[:n_out]
        y = y.astype(np.float32)
        del dec.audio
        sr = ANALYSIS_SR
        duration = len(y) / sr

        env, low_env = bgm.onset_envelopes(y, sr)
        ofps = sr / bgm.HOP
        kick_att = bgm.kick_attacks(y, sr)
        key = tonality.estimate_key(y, sr)
        return (dec.source_sr, warnings, loud, y, sr, duration, env, low_env, ofps,
                kick_att, key)

    (source_sr, warnings, loud, y, sr, duration, env, low_env, ofps,
     kick_att, key) = _memo(keep, (path, digest), "file", (), file_stage)

    def grid_stage():
        """Tempo, phase and beat map (corrections: bpm, beat_shift)."""
        grid = bgm.fit_grid(env, low_env, sr, bpm_hint=corr.get("bpm"))
        if corr.get("beat_shift"):
            grid.offset = (grid.offset + float(corr["beat_shift"]) * grid.period) % grid.period
        # Anchor the phase on the kick attacks and build the beat map from them.
        # Falls back to the onset folding when there are too few kicks (e.g. ambient).
        anchor = bgm.kick_anchor(kick_att, grid, duration)
        if anchor is not None:
            k_shift, bm_beats, bm_dev, n_kicks = anchor
            phase_source = "kick"
        else:
            k_shift, n_kicks = bgm.ONSET_TO_ATTACK, 0
            bm_beats, bm_dev = bgm.beat_map(env, low_env, ofps, grid, duration)
            phase_source = "onset"
        raw = grid.offset + k_shift
        wrap = int(np.floor(raw / grid.period))   # the phase wrapped: beat numbers shift
        grid.offset = raw - wrap * grid.period
        bm_beats = [b + wrap for b in bm_beats]
        # Fine-tune against the transients: the kick's bass rise and the click/hi-hat
        # can differ by 20–30 ms between tracks, and the ear follows the transients.
        tp = bgm.transient_phase(y, sr, grid, bm_beats, bm_dev)
        # No clear peak: back to the onset folding's phase, which follows the
        # transients (the kick shift is undone).
        t_shift = tp[0] if tp else -k_shift
        grid.offset += t_shift
        wrap = int(np.floor(grid.offset / grid.period))
        grid.offset -= wrap * grid.period
        bm_beats = [b + wrap for b in bm_beats]
        # The beat map then follows the transients through the track (the ear's
        # reference; vinyl rips drift). The kick map is kept only if that fails.
        tr_beats, tr_dev = bgm.transient_track(y, sr, grid, kicks=kick_att)
        if len(tr_beats) >= 3:
            bm_beats, bm_dev = tr_beats, tr_dev
            map_source = "transient"
        else:
            map_source = phase_source
        # A second look with the final (sharper) map, only for the hard house case:
        # a click well before the beat with an offbeat partner (Anne Savage – Four
        # Leaf Clover: the kick map was too smeared for the first look to see it).
        tp2 = bgm.transient_phase(y, sr, grid, bm_beats, bm_dev, extended_only=True)
        if tp2:
            t_shift += tp2[0]
            grid.offset += tp2[0]
            wrap = int(np.floor(grid.offset / grid.period))
            grid.offset -= wrap * grid.period
            bm_beats = [b + wrap for b in bm_beats]
        return grid, k_shift, bm_beats, bm_dev, n_kicks, phase_source, map_source, t_shift, tp

    (grid, k_shift, bm_beats, bm_dev, n_kicks, phase_source, map_source, t_shift,
     tp) = _memo(keep, (path, digest), "grid", (corr.get("bpm"), corr.get("beat_shift")), grid_stage)

    def beat_stage(grid, bm_beats, phase_source):
        """The hand-set beat and the measurements per beat (also: beat_at)."""
        if "beat_at" in corr:
            # A hand-set reference for the phase: a beat exactly here, including the
            # map's deviation at that point.
            t_at = corrections.parse_time(corr["beat_at"])
            if corr.get("beat_at_snap"):
                # set with a click: nearest clear onset within ±40 ms
                fl, ffs = bgm._hi_flux(y, sr)
                i0, i1 = int((t_at - 0.04) * ffs), int((t_at + 0.04) * ffs)
                if i0 >= 0 and i1 < len(fl) and i1 > i0:
                    t_at = (i0 + int(np.argmax(fl[i0:i1]))) / ffs
            k_at = np.round((t_at - grid.offset) / grid.period)
            dev_at = float(np.interp(k_at, bm_beats, bm_dev)) if len(bm_beats) else 0.0
            grid.offset = t_at - dev_at - k_at * grid.period
            wrap = int(np.floor(grid.offset / grid.period))
            grid.offset -= wrap * grid.period
            bm_beats = [b + wrap for b in bm_beats]
            phase_source = "korrigering"
        drift = bgm.drift(env, ofps, grid)

        bm_b, bm_d = np.array(bm_beats, float), np.array(bm_dev, float)

        def warp(times):
            """Straight grid -> real beat times according to the beat map."""
            if not len(bm_b):
                return times
            return times + np.interp(np.round((times - grid.offset) / grid.period), bm_b, bm_d)

        bf = stm.beat_features(y, sr, grid, env, low_env, ofps, warp=warp)
        return grid, bm_beats, phase_source, drift, bf

    grid, bm_beats, phase_source, drift, bf = _memo(
        keep, (path, digest), "beat",
        (corr.get("bpm"), corr.get("beat_shift"), corr.get("beat_at"), corr.get("beat_at_snap")),
        lambda: beat_stage(copy.deepcopy(grid), list(bm_beats), phase_source))
    # Does the track start straight on a kick, on a beat? (within 2 s, ±0.15 beat)
    start_beat = None
    kick_frames = np.nonzero(low_env > 0.3 * np.percentile(low_env, 99))[0]
    if len(kick_frames):
        t_kick = kick_frames[0] / ofps
        k = int(round((t_kick - bf.times[0]) / grid.period))
        if t_kick < 2.0 and 0 <= k < len(bf.times) and abs(t_kick - bf.times[k]) < 0.15 * grid.period:
            start_beat = k
    d, o, L, db_conf, ph_conf, change = stm.downbeat_and_phrase(bf, start_beat=start_beat)
    if "downbeat" in corr:
        k = int(np.argmin(np.abs(bf.times - corrections.parse_time(corr["downbeat"]))))
        if k % 4 != d:
            d = k % 4
            _, o, L, _, ph_conf, change = stm.downbeat_and_phrase(bf, force_downbeat=d)
    L_old = L
    L = int(corr.get("phrase_bars", stm.PHRASE_BARS))
    bars = stm.bars_from_beats(bf, d)
    bars["sync"] = stm.bar_sync(env, ofps, bf.times, bars["beat_index"])
    bar_seconds = 4 * grid.period
    starts = np.asarray(bars["start"], float)

    def corr_bar(v):
        """A corrected time -> the nearest bar (bars follow the beat map); after the
        last bar -> len(starts)."""
        t = corrections.parse_time(v)
        if t > starts[-1] + bar_seconds / 2:
            return len(starts)
        return int(np.argmin(np.abs(starts - t)))

    # the phrase grid (it may re-phase where the track does), from the change per
    # bar as stored (the editor recomputes it from bars["change"] the same way)
    change = [round(float(x), 3) for x in np.asarray(change) / (np.max(change) + 1e-9)] \
        if len(change) else []
    anchors = [corr_bar(v) for v in corr.get("phrase_starts", [])]
    if "phrase_offset_bars" in corr and not anchors:      # an older correction
        b = stm.legacy_phrase_anchor(change, corr["phrase_offset_bars"],
                                     int(corr.get("phrase_bars", L_old)))
        anchors = [b] if b is not None else []
    fade = corr.get("fade_start")

    def markers(p_starts):
        mk = stm.find_markers(bars, p_starts, L, bar_seconds, duration,
                              no_fade=fade == "none",
                              force_fade=corr_bar(fade) if fade not in (None, "none") else None)
        for name in ("mix_in", "bass_in", "bass_out", "mix_out"):
            if name in corr:
                bar = corr_bar(corr[name])
                mk["markers"][name] = {
                    "bar": bar,
                    "time": round(float(starts[bar] if bar < len(starts) else starts[-1] + bar_seconds), 3),
                    "phrase_start": bar in p_starts,
                    "manual": True,
                }
        return mk

    # two passes: where the music starts (mix in, rhythm) needs a phrase grid,
    # and the grid has none of its own before the music starts
    mk = markers(stm.phrase_grid(change, L, anchors))
    music_from = min((mk["markers"].get("mix_in") or {}).get("bar", 0), mk["rhythm_in"])
    p_starts = stm.phrase_grid(change, L, anchors, start=music_from)
    o = p_starts[0] % L if p_starts else 0
    mk = markers(p_starts)

    # first_beat is the straight grid's first beat; the engine applies the
    # beat map itself (Track.beat_to_sample)
    first_beat = float(grid.beat_times(duration)[0])
    result = {
        "analysis_version": ANALYSIS_VERSION,
        "file": os.path.abspath(path),
        "sha1": digest,
        "duration": round(duration, 3),
        "source_sample_rate": source_sr,
        "decode_warnings": warnings,
        "bpm": round(grid.bpm, 4),
        "beat_period": grid.period,
        "bar_seconds": bar_seconds,
        # beat k (integer, also negative) is at first_beat + k * beat_period
        "first_beat": round(first_beat, 4),
        "downbeat_beat": d,           # bar 0 starts on beat d
        "starts_on_kick_beat": start_beat,
        "phrase_bars": L,             # phrase length in bars (8 or 16; 4 if corrected)
        "phrase_offset_bars": o,      # the first phrase start mod L (the grid may re-phase)
        "phrase_starts": p_starts,    # the bars where a phrase starts
        "phrase_anchors": anchors,    # of them, set by corrections
        "phrase_from": music_from,    # the grid's own start (it runs back before it)
        "grid_confidence": round(grid.confidence, 3),
        "downbeat_confidence": round(db_conf, 3),
        "phrase_confidence": round(ph_conf, 3),
        "bpm_candidates": grid.candidates,
        "drift_ms": drift,
        # local adjustment: beat no. (counted from the grid offset, not first_beat)
        # and deviation in seconds; time(beat) = straight line + interpolated deviation
        "beat_map": {"grid_offset": round(grid.offset, 5), "beats": bm_beats, "dev_s": bm_dev},
        "phase_source": phase_source,     # "kick": the beats sit on the kick attacks
        "kick_phase_shift_ms": round(k_shift * 1000, 1),
        "kicks_used": n_kicks,
        "beat_map_source": map_source,
        "transient_shift_ms": round(t_shift * 1000, 1),
        "transient_peak": round(tp[1], 2) if tp else None,
        "key": key,
        "loudness": loud,
        "markers": mk["markers"],
        "rhythm_in": mk["rhythm_in"],         # first bar with rhythm (drums)
        "breakdowns": mk["breakdowns"],
        "bass": {"threshold_db": round(mk["bass_threshold_db"], 2)},
        "bars": {
            "start": [round(float(x), 3) for x in bars["start"]],
            "bass_db": [round(float(x), 2) for x in mk["bass_rel_db"]],
            "rms_db": [round(float(x), 2) for x in mk["rms_rel_db"]],
            "kick": [round(float(x), 3) for x in mk["kick_rel"]],
            "onset": [round(float(x), 3) for x in mk["onset_rel"]],
            "bass_on": [bool(x) for x in mk["bass_on"]],
            "phrase_start": [bool(x) for x in mk["phrase_start"]],
            "sync": [round(float(x), 2) for x in bars["sync"]],
            # change at each bar start (bass and timbre entries), 0..1
            "change": change,
        },
        "corrections": corr,
        "analysis_seconds": None,
    }
    result["analysis_seconds"] = round(time.time() - t_start, 2)

    if not save:
        return result
    cache.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    if png:
        try:
            from .plot import plot_track        # matplotlib: development tool only
        except ImportError:
            return result
        title = (f"{Path(path).name}   {grid.bpm:.3f} BPM   {key['key']} ({key['camelot']})   "
                 f"{loud['lufs']} LUFS")
        plot_track(str(pngp), title, y, sr, result, bf)
    return result


def _collect(inputs: list[str]) -> list[str]:
    files = []
    for p in inputs:
        pp = Path(p)
        if pp.is_dir():
            files += sorted(str(f) for f in pp.iterdir() if f.suffix.lower() in AUDIO_EXT)
        elif pp.exists():
            files.append(str(pp))
        else:
            print(f"not found: {p}", file=sys.stderr)
    return files


def _fmt_marker(m):
    return f"{m['bar']:>4d} {m['time']:7.1f}s" if m else "       –     "


def summary_line(r: dict) -> str:
    m = r["markers"]
    name = Path(r["file"]).name[:44]
    return (f"{name:44s} {r['bpm']:8.3f} {r['key']['camelot']:>4s} {r['loudness']['lufs']:6.1f} "
            f"| in {_fmt_marker(m['mix_in'])} | bas {_fmt_marker(m['bass_in'])} → "
            f"{_fmt_marker(m['bass_out'])} | ut {_fmt_marker(m['mix_out'])} "
            f"| bd {len(r['breakdowns'])}" + ("  FADE" if m.get("fade_start") else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyse tracks for AutoDJ")
    ap.add_argument("inputs", nargs="+", help="audio files or folders")
    ap.add_argument("--force", action="store_true", help="re-analyse even if cached")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--cache", default=str(DEFAULT_CACHE))
    ap.add_argument("--no-png", action="store_true")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    files = _collect(args.inputs)
    cache = Path(args.cache)
    results = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(analyze_file, f, cache, args.force, not args.no_png): f for f in files}
        for fut in as_completed(futs):
            f = futs[fut]
            try:
                results[f] = fut.result()
                print(f"  done: {Path(f).name}  ({results[f]['analysis_seconds']} s)", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  ERROR: {Path(f).name}: {e!r}", file=sys.stderr, flush=True)
    print(f"\n{len(results)}/{len(files)} tracks in {time.time() - t0:.1f} s\n")
    for f in files:
        if f in results:
            print(summary_line(results[f]))


if __name__ == "__main__":
    main()
