"""Debug picture: waveform, bass curve, novelty, bars/phrases and markers."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MARKER_COLORS = {"mix_in": "#2a9d8f", "bass_in": "#e76f51", "bass_out": "#e76f51",
                 "mix_out": "#2a9d8f", "fade_start": "#888888"}


def plot_track(path_png: str, title: str, y: np.ndarray, sr: int, result: dict, bf) -> None:
    dur = len(y) / sr
    fig, axes = plt.subplots(3, 1, figsize=(18, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})
    # waveform (peak per 50 ms)
    hop = int(sr * 0.05)
    n = len(y) // hop
    env = np.abs(y[:n * hop]).reshape(n, hop).max(axis=1)
    t = np.arange(n) * 0.05
    ax = axes[0]
    ax.fill_between(t, -env, env, color="#555", lw=0)
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(title, loc="left", fontsize=11)

    bars = result["bars"]
    # bass curve per bar
    ax = axes[1]
    bt = np.array(bars["start"])
    ax.step(bt, bars["bass_db"], where="post", color="#e76f51", label="bas (dB rel.)")
    ax.step(bt, bars["rms_db"], where="post", color="#264653", alpha=0.6, label="total (dB rel.)")
    ax.axhline(result["bass"]["threshold_db"], color="#e76f51", ls=":", lw=1)
    on = np.array(bars["bass_on"], bool)
    for s, flag in zip(bt, on):
        if flag:
            ax.axvspan(s, s + result["bar_seconds"], color="#e76f51", alpha=0.12, lw=0)
    ax.set_ylim(-45, 3)
    ax.legend(loc="lower right", fontsize=8)

    ax = axes[2]
    ax.step(bt, bars["kick"], where="post", color="#e76f51", lw=0.8, label="kick")
    ax.step(bt, bars["onset"], where="post", color="#2a9d8f", lw=0.8, label="anslag")
    ax.set_ylim(0, 1.6)
    ax.legend(loc="lower right", fontsize=8)

    for a in axes:
        for i, s in enumerate(bt):
            if bars["phrase_start"][i]:
                a.axvline(s, color="#1d3557", lw=0.8, alpha=0.5)
        for name, m in result["markers"].items():
            if m is None:
                continue
            a.axvline(m["time"], color=MARKER_COLORS.get(name, "k"), lw=2)
        for bd in result["breakdowns"]:
            a.axvspan(bd["start"]["time"], bd["end"]["time"], color="#a8dadc", alpha=0.3, lw=0)
    for name, m in result["markers"].items():
        if m is not None:
            axes[0].text(m["time"], 1.0, f" {name}\n bar {m['bar']}", fontsize=8, va="top",
                         color=MARKER_COLORS.get(name, "k"))
    axes[-1].set_xlim(0, dur)
    axes[-1].set_xlabel("sekunder")
    fig.tight_layout()
    fig.savefig(path_png, dpi=80)
    plt.close(fig)
