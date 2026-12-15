"""Track editor: a window per track for checking and correcting the analysis.

Built around the phrases, since the bass swap lands on a phrase boundary:
the whole track with numbered bars and phrase boundaries, how strongly each bar
starts something new (the analysis's evidence), where the phrase grid
re-phases (an odd-length section before it), and where MAIN and OUTRO sit
against the phrases. "Phrase starts here" fixes a phrase start; the grid
follows it and may still re-phase elsewhere.

Mouse: left-click plays from there (the set must be stopped), right-click
opens a menu to put a phrase start, downbeat, beat or marker there. Everything
snaps: markers and phrase starts to the nearest bar, the downbeat to the
nearest beat, "beat here" to the nearest clear onset (±40 ms).

Phrase and marker changes stay pending (shown at once) until Save; changes to
the grid itself (downbeat, beat, tempo) are saved straight away, since the
track must be re-analysed before they can be shown.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton, QSizePolicy,
                               QVBoxLayout, QWidget)

from .. import corrections
from ..engine.core import Track
from ..engine.transition import BASS_OUT_SLACK, bass_in_swap_bar
from . import theme as T
from . import waveform as WF
from .waveform import Wave, render, wave_job

EDITABLE = {"mix_in": "Start", "bass_in": "Main", "bass_out": "Outro", "mix_out": "Out"}
LABELS = {"mix_in": "START", "bass_in": "MAIN", "bass_out": "OUTRO", "mix_out": "OUT",
          "fade_start": "FADE"}
PHRASE_LENGTHS = (4, 8, 16)
AUDITION_BARS = 4          # Enter plays this many bars before and after a phrase start
MAX_PREVIEW_S = 90.0       # a left-click preview stops by itself after this long
TARGET_LUFS = -14.0        # as director.TARGET_LUFS


def fmt(t: float) -> str:
    t = max(0.0, t)
    return f"{int(t // 60)}:{t % 60:04.1f}"


# ======================================================================= audio
class Preview:
    """Plays a stretch of a decoded track on the default output, with an
    optional click on every downbeat (accented on phrase starts)."""

    def __init__(self, sr: int, silent: bool):
        self.sr, self.silent = sr, silent
        self.stream = None
        self.audio = None
        self.pos = self.end = 0
        self.gain = 1.0
        self.clicks = np.zeros(0, np.int64)
        self.accent = np.zeros(0, bool)
        t = np.arange(int(0.025 * sr)) / sr
        env = np.exp(-t / 0.006)
        self.tick = (0.35 * np.sin(2 * np.pi * 1800 * t) * env).astype(np.float32)
        self.tock = (0.55 * np.sin(2 * np.pi * 3000 * t) * env).astype(np.float32)

    @property
    def playing(self) -> bool:
        return self.stream is not None and self.stream.active

    def position(self) -> float:
        return self.pos / self.sr

    def play(self, audio, start_s, end_s, gain, clicks=None, accent=None):
        import sounddevice as sd
        self.stop()
        self.audio = audio
        self.pos = max(0, int(start_s * self.sr))
        self.end = min(len(audio), int(end_s * self.sr))
        self.gain = 0.0 if self.silent else gain
        self.clicks = np.zeros(0, np.int64) if clicks is None else np.asarray(clicks, np.int64)
        self.accent = np.zeros(len(self.clicks), bool) if accent is None else np.asarray(accent, bool)
        wasapi = [i for i, h in enumerate(sd.query_hostapis()) if "WASAPI" in h["name"]]
        device = sd.query_hostapis(wasapi[0])["default_output_device"] if wasapi else None
        self.stream = sd.OutputStream(samplerate=self.sr, channels=2, dtype="float32",
                                      device=device, latency="high", callback=self._callback)
        self.stream.start()

    def stop(self):
        st, self.stream = self.stream, None
        if st is not None:
            try:
                st.stop()
                st.close()
            except Exception:  # noqa: BLE001
                pass

    def _callback(self, outdata, frames, time_info, status):
        import sounddevice as sd
        a, b = self.pos, min(self.pos + frames, self.end)
        n = max(0, b - a)
        outdata[:n] = self.audio[a:b] * self.gain
        outdata[n:] = 0
        if len(self.clicks) and n:
            i0, i1 = np.searchsorted(self.clicks, [a - len(self.tock), b])
            for c, acc in zip(self.clicks[i0:i1], self.accent[i0:i1]):
                w = self.tock if acc else self.tick
                s0, s1 = max(a, c), min(b, c + len(w))
                if s1 > s0:
                    outdata[s0 - a:s1 - a] += (w[s0 - c:s1 - c] * (0.0 if self.silent else 1.0))[:, None]
        self.pos = b
        if b >= self.end:
            raise sd.CallbackStop


# ======================================================================= view
class EditorView(QWidget):
    """The whole track, zoomable: waveform, bars, phrases, markers and the
    per-bar change strength. Wheel zooms around the cursor, Shift+wheel (or a
    middle-button drag) pans; the strip on top shows the whole track and moves
    the view when clicked."""

    NAV_H, RULER_H, CHANGE_H = 26, 20, 34
    EDGE_ZOOM = 48              # px: the wheel this near an edge zooms on that edge

    def __init__(self, ed: "TrackEditor"):
        super().__init__()
        self.ed = ed
        self.setMinimumSize(640, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.t0, self.spp = 0.0, 0.05       # view start (s), seconds per pixel
        self.hover = None
        self.center_on = None         # (time, bars) to show when first laid out
        self._drag = None
        self._img = (None, None)
        self._nav = (None, None)
        self.f_tag = T.font("label", 10, QFont.DemiBold)
        self.f_num = T.font("mono", 10)

    # ---------------------------------------------------------------- geometry
    def duration(self) -> float:
        return max(1.0, float((self.ed.a or {}).get("duration", 1.0)))

    def fit(self):
        self.spp = self.duration() / max(1, self.width())
        self.t0 = 0.0
        self.update()

    def show_around(self, t: float, bars: float = 32):
        a = self.ed.a or {}
        span = bars * float(a.get("bar_seconds", 2.0))
        self.spp = max(1e-3, span / max(1, self.width()))
        self.t0 = t - span / 2
        self._clamp()
        self.update()

    def _clamp(self):
        span = self.spp * self.width()
        dur = self.duration()
        self.spp = min(self.spp, dur * 1.02 / max(1, self.width()))
        self.t0 = float(np.clip(self.t0, -span * 0.02, max(0.0, dur - span * 0.98)))

    def x_of(self, t):
        return (t - self.t0) / self.spp

    def t_of(self, x):
        return self.t0 + x * self.spp

    def wave_rect(self):
        top = self.NAV_H + self.RULER_H
        return QRectF(0, top, self.width(), self.height() - top - self.CHANGE_H)

    # ---------------------------------------------------------------- input
    def wheelEvent(self, ev):
        dy = ev.angleDelta().y() or ev.angleDelta().x()
        if ev.modifiers() & Qt.ShiftModifier or ev.angleDelta().x():
            self.t0 -= dy / 120 * 60 * self.spp
        else:
            x = ev.position().x()
            # near an edge the zoom holds that edge: zooming in at the left edge
            # stays at the track's start instead of drifting into it
            if x < self.EDGE_ZOOM:
                x = 0.0
            elif x > self.width() - self.EDGE_ZOOM:
                x = float(self.width())
            t = self.t_of(x)
            self.spp *= 0.8 ** (dy / 120)
            self.spp = max(0.0015, self.spp)
            self.t0 = t - x * self.spp
        self._clamp()
        self.update()

    def mousePressEvent(self, ev):
        y = ev.position().y()
        if y < self.NAV_H:
            self._drag = ("nav", None)
            self._nav_to(ev.position().x())
            return
        if ev.button() == Qt.MiddleButton:
            self._drag = ("pan", ev.position().x(), self.t0)
            return
        if ev.button() == Qt.LeftButton:
            self.ed.play_from(self.t_of(ev.position().x()))

    def mouseMoveEvent(self, ev):
        x = ev.position().x()
        if self._drag and self._drag[0] == "nav":
            self._nav_to(x)
            return
        if self._drag and self._drag[0] == "pan":
            self.t0 = self._drag[2] - (x - self._drag[1]) * self.spp
            self._clamp()
        self.hover = self.t_of(x) if ev.position().y() >= self.NAV_H else None
        self.update()

    def mouseReleaseEvent(self, ev):
        self._drag = None

    def leaveEvent(self, ev):
        self.hover = None
        self.update()

    def _nav_to(self, x):
        span = self.spp * self.width()
        self.t0 = x / max(1, self.width()) * self.duration() - span / 2
        self._clamp()
        self.update()

    def contextMenuEvent(self, ev):
        if ev.pos().y() >= self.NAV_H:
            self.ed.context_menu(self.t_of(ev.pos().x()), ev.globalPos())

    def resizeEvent(self, ev):
        if ev.oldSize().width() <= 0:
            if self.center_on is not None:
                self.show_around(*self.center_on)
            else:
                self.fit()
        else:
            self._clamp()

    # ---------------------------------------------------------------- drawing
    def _wave_img(self, W, H):
        ed = self.ed
        key = (id(ed.wave), round(self.t0, 6), round(self.spp, 9), W, H, WF.PALETTE_GEN)
        if self._img[0] != key:
            edges = (self.t0 + np.arange(W + 1) * self.spp) * 1000.0
            lo, mi, hi = ed.wave.columns(edges, 1000)
            img = render(lo * 0.9, mi * 0.9, hi * 0.9, H)
            self._img = (key, (img, QImage(img.data, W, H, 4 * W, QImage.Format_RGBA8888)))
        return self._img[1][1]

    def _nav_img(self, W, H):
        ed = self.ed
        key = (id(ed.wave), W, H, WF.PALETTE_GEN)
        if self._nav[0] != key:
            edges = np.linspace(0, self.duration() * 1000.0, W + 1)
            lo, mi, hi = ed.wave.columns(edges, 1000)
            img = render(lo * 0.8, mi * 0.8, hi * 0.8, H)
            self._nav = (key, (img, QImage(img.data, W, H, 4 * W, QImage.Format_RGBA8888)))
        return self._nav[1][1]

    def _tag(self, p, x, y, text, color, fg=None):
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 10
        r = QRectF(min(x + 3, self.width() - w - 3), y, w, 15)
        p.setPen(Qt.NoPen)
        p.setBrush(T.qc(color))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(T.qc(fg or T.WAVE_BG))
        p.drawText(r, Qt.AlignCenter, text)

    def paintEvent(self, ev):
        p = QPainter(self)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, T.qc(T.WAVE_BG))
        ed = self.ed
        a = ed.a
        if a is None:
            p.setFont(T.font("label", 12, QFont.DemiBold))
            p.setPen(T.qc(T.FAINT))
            p.drawText(QRectF(0, 0, W, H), Qt.AlignCenter, ed.wait_text())
            return
        bars = np.asarray(a["bars"]["start"], float)
        bar_s = float(a["bar_seconds"])
        L = ed.L
        wr = self.wave_rect()
        top, wb = wr.top(), wr.bottom()
        x_of = self.x_of

        # navigation strip: the whole track and the visible window
        if ed.wave_ready():
            p.drawImage(0, 0, self._nav_img(W, self.NAV_H - 4))
        dur = self.duration()
        vx0, vx1 = self.t0 / dur * W, (self.t0 + W * self.spp) / dur * W
        p.fillRect(QRectF(0, 0, max(0, vx0), self.NAV_H - 4), QColor(8, 7, 10, 150))
        p.fillRect(QRectF(vx1, 0, max(0, W - vx1), self.NAV_H - 4), QColor(8, 7, 10, 150))
        p.setPen(QPen(T.qc(T.LINE2), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(vx0, 0.5, vx1 - vx0, self.NAV_H - 5))
        for name, bar in ed.marks.items():
            if bar is not None and bar < len(bars):
                p.setPen(QPen(T.qc(T.MARKERS.get(name, T.DIM)), 2.2))
                x = bars[bar] / dur * W
                p.drawLine(QLineF(x, 0, x, self.NAV_H - 4))

        # phrase blocks: every other phrase slightly lighter
        vis = np.nonzero((bars + bar_s >= self.t0) & (bars <= self.t_of(W)))[0]
        for k in vis:
            if ed.phrase_no(k) % 2 == 0:
                x0, x1 = x_of(bars[k]), x_of(bars[k] + bar_s)
                p.fillRect(QRectF(x0, top, x1 - x0, wb - top + self.CHANGE_H), QColor(255, 250, 240, 9))

        # waveform
        if ed.wave_ready():
            p.setOpacity(0.82)
            p.drawImage(QPointF(0, top), self._wave_img(W, int(wr.height())))
            p.setOpacity(1.0)

        # beats, when zoomed in enough to see them
        px_per_bar = bar_s / self.spp
        bone = QColor(T.TEXT)
        if px_per_bar > 60 and ed.tr is not None and len(vis):
            b0 = ed.tr.bar_beat(int(vis[0]))
            beats = b0 + np.arange(0, 4 * (len(vis) + 1))
            tb = ed.tr.beat_to_sample(beats) / ed.tr.sr
            bone.setAlpha(45)
            p.setPen(QPen(bone, 1))
            for k, t in zip(beats, tb):
                if (k - ed.tr.downbeat_beat) % 4:
                    x = x_of(t)
                    p.drawLine(QLineF(x, top, x, top + 6))
                    p.drawLine(QLineF(x, wb - 6, x, wb))

        # bars and phrase boundaries, numbers on the ruler
        p.setFont(self.f_num)
        px_per_phrase = px_per_bar * L
        label_gap = p.fontMetrics().horizontalAdvance("0000") + 6
        last_label = -1e9
        for k in vis:
            x = x_of(bars[k])
            phrase = ed.is_start(k)
            if phrase:
                bone.setAlpha(170 if px_per_phrase > 14 else 80)
                p.setPen(QPen(bone, 1.6 if px_per_phrase > 14 else 1.0))
                p.drawLine(QLineF(x, self.NAV_H + 18, x, wb + self.CHANGE_H))
            elif px_per_bar > 5:
                bone.setAlpha(55 if px_per_bar > 12 else 28)
                p.setPen(QPen(bone, 1))
                p.drawLine(QLineF(x, top, x, wb))
            if x - last_label >= label_gap and (phrase or px_per_bar >= label_gap):
                p.setPen(T.qc(T.TEXT if phrase else T.FAINT))
                p.drawText(QPointF(x + 3, self.NAV_H + 14), str(k + 1))
                last_label = x

        # change strength per bar (the analysis's evidence for phrase starts)
        ch = ed.change()
        cy = wb + 3
        ch_h = self.CHANGE_H - 6
        for k in vis:
            if k < len(ch) and ch[k] > 0.02:
                x0 = x_of(bars[k]) + 1
                w = max(1.5, min(px_per_bar - 2, 10))
                h = ch_h * float(np.sqrt(ch[k]))
                on = ed.is_start(k)
                p.fillRect(QRectF(x0, cy + ch_h - h, w, h),
                           T.qc(T.SIGNAL if on else T.DIM, 220 if on else 120))

        # where the phrase grid re-phases (an odd-length section before it)
        p.setFont(self.f_tag)
        for k in ed.rephasings():
            if k < len(bars):
                x = x_of(bars[k])
                if -60 <= x <= W + 10:
                    shift = (k - ed.prev_start(k - 1)) % L
                    self._tag(p, x, wb - 19, f"GRID {shift:+d}", T.BG2, T.SIGNAL)

        # markers
        names = list((a.get("markers") or {}).keys())
        for name in names + [n for n in ed.marks if n not in names]:
            bar = ed.marks.get(name) if name in EDITABLE else (a["markers"].get(name) or {}).get("bar")
            if bar is None or bar >= len(bars):
                continue
            x = x_of(bars[bar])
            if not (-120 <= x <= W + 10):
                continue
            col = T.MARKERS.get(name, T.DIM)
            p.setPen(QPen(T.qc(col), 1.8, Qt.DashLine if name == "bass_out" else Qt.SolidLine))
            p.drawLine(QLineF(x, top, x, wb))
            label = LABELS.get(name, name)
            if ed.is_changed(name):
                label += " •"
            elif (a["markers"].get(name) or {}).get("manual"):
                label += " *"
            y = top + 4 + 18 * (list(LABELS).index(name) % 2 if name in LABELS else 0)
            self._tag(p, x, y, label, col)
            if name in ("bass_in", "bass_out"):
                off = bar - ed.prev_start(bar)
                if off and name == "bass_out" and not ed.is_start(bar + BASS_OUT_SLACK):
                    self._tag(p, x, y + 18, f"+{off} BAR{'S' if off > 1 else ''}", T.BG2, T.SIGNAL)

        # hover: the bar the mouse is over
        if self.hover is not None and len(bars):
            k = int(np.clip(np.searchsorted(bars, self.hover, "right") - 1, 0, len(bars) - 1))
            kb = int(np.argmin(np.abs(bars - self.hover)))
            x = x_of(bars[kb])
            p.setPen(QPen(T.qc(T.TEXT, 90), 1, Qt.DotLine))
            p.drawLine(QLineF(x, self.NAV_H, x, wb))
            p.setFont(self.f_num)
            p.setPen(T.qc(T.DIM))
            p.drawText(QRectF(0, self.NAV_H + 2, W - 6, 16), Qt.AlignRight,
                       f"bar {k + 1}  ·  {fmt(self.hover)}")

        # audition target and playhead
        if ed.focus_bar is not None and ed.focus_bar < len(bars):
            x = x_of(bars[ed.focus_bar])
            p.setPen(Qt.NoPen)
            p.setBrush(T.qc(T.SIGNAL))
            y0 = self.NAV_H + 1
            p.drawPolygon(QPolygonF([QPointF(x - 5, y0), QPointF(x + 5, y0), QPointF(x, y0 + 7)]))
        if ed.preview.playing:
            x = x_of(ed.preview.position())
            p.setPen(Qt.NoPen)
            p.setBrush(T.qc(T.SIGNAL))
            p.drawRect(QRectF(x - 0.75, self.NAV_H, 1.5, H - self.NAV_H))
            px = ed.preview.position() / dur * W
            p.drawRect(QRectF(px - 0.75, 0, 1.5, self.NAV_H - 4))


# ======================================================================= window
class TrackEditor(QWidget):
    def __init__(self, win, path: str):
        super().__init__(None, Qt.Window)
        self.win, self.path = win, path
        self.setWindowTitle(f"{Path(path).stem} — AutoDJ")
        self.resize(1320, 720)
        self.setMinimumHeight(620)
        self.a = None                 # the analysis shown
        self.tr = None                # Track (no audio) for beat/time maths
        self.wave = None
        self.audio = None             # decoded at the engine's rate, for listening
        self._wave_job = None
        self._decoding = False
        self.L = 8                    # phrase length (pending)
        self.anchors = []             # phrase starts set by hand, bars (pending)
        self.starts = []              # all phrase starts, bars, 0..n_bars
        self.marks = {}               # name -> bar (pending)
        self.focus_bar = None         # phrase start that Enter plays across
        self.last_t = 0.0
        self.waiting = False          # a correction is being re-analysed
        self.click = True
        self.error = None
        self._cached_at = 0.0
        self._cached = None
        self.preview = Preview(win.s.dj.sr if win.s.dj else 48000, win.silent)
        self._build()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)
        self._tick()

    # ---------------------------------------------------------------- layout
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        self.view = EditorView(self)
        root.addWidget(self.view, 1)
        side = QWidget()
        side.setFixedWidth(280)
        col = QVBoxLayout(side)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(6)
        self.title = QLabel()
        self.title.setWordWrap(True)
        self.title.setTextFormat(Qt.RichText)
        col.addWidget(self.title)
        col.addSpacing(6)

        col.addWidget(self._section("Phrases"))
        row = QHBoxLayout()
        row.setSpacing(4)
        self.len_btns = {}
        for n in PHRASE_LENGTHS:
            b = QPushButton(f"{n} bars")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, n=n: self.set_length(n))
            self.len_btns[n] = b
            row.addWidget(b)
        col.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(4)
        prev = QPushButton("◀")
        prev.setToolTip("Phrase start one bar earlier (←)")
        prev.clicked.connect(lambda: self.shift_phrase(-1))
        nxt = QPushButton("▶")
        nxt.setToolTip("Phrase start one bar later (→)")
        nxt.clicked.connect(lambda: self.shift_phrase(1))
        self.start_lab = QLabel()
        self.start_lab.setAlignment(Qt.AlignCenter)
        row.addWidget(prev)
        row.addWidget(self.start_lab, 1)
        row.addWidget(nxt)
        col.addLayout(row)
        self.alt_box = QVBoxLayout()
        self.alt_box.setSpacing(3)
        col.addLayout(self.alt_box)
        self.alt_btns = []

        col.addSpacing(8)
        col.addWidget(self._section("Bass swap"))
        self.swap_lab = QLabel()
        self.swap_lab.setTextFormat(Qt.RichText)
        self.swap_lab.setWordWrap(True)
        col.addWidget(self.swap_lab)
        row = QHBoxLayout()
        row.setSpacing(4)
        for name, text in (("bass_in", "Hear main"), ("bass_out", "Hear outro")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, n=name: self.audition_marker(n))
            row.addWidget(b)
        col.addLayout(row)

        col.addSpacing(8)
        col.addWidget(self._section("Listen"))
        row = QHBoxLayout()
        row.setSpacing(4)
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.toggle_play)
        self.click_btn = QPushButton("Click on downbeats")
        self.click_btn.setCheckable(True)
        self.click_btn.setChecked(True)
        self.click_btn.toggled.connect(lambda on: setattr(self, "click", on))
        row.addWidget(self.play_btn)
        row.addWidget(self.click_btn, 1)
        col.addLayout(row)
        hint = QLabel("Left-click: play from there · Space: play/stop · Enter: hear across the "
                      "phrase start nearest the last click · ←/→: move the phrase start · "
                      "Right-click: put a marker or phrase start there · wheel: zoom, "
                      "Shift+wheel: scroll")
        hint.setObjectName("Dim")
        hint.setWordWrap(True)
        col.addWidget(hint)

        col.addStretch(1)
        self.status = QLabel()
        self.status.setObjectName("Dim")
        self.status.setWordWrap(True)
        col.addWidget(self.status)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.revert_btn = QPushButton("Revert")
        self.revert_btn.clicked.connect(self.revert)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self.save)
        row.addWidget(self.revert_btn)
        row.addWidget(self.save_btn, 1)
        col.addLayout(row)
        root.addWidget(side)
        for b in side.findChildren(QPushButton):
            b.setFocusPolicy(Qt.NoFocus)

        for seq, fn in ((Qt.Key_Space, self.toggle_play), (Qt.Key_Return, self.audition),
                        (Qt.Key_Enter, self.audition), (Qt.Key_Left, lambda: self.shift_phrase(-1)),
                        (Qt.Key_Right, lambda: self.shift_phrase(1)), (Qt.Key_Escape, self.stop),
                        (QKeySequence.Save, self.save), (Qt.Key_Home, self.view.fit)):
            QShortcut(QKeySequence(seq), self, activated=fn)

    @staticmethod
    def _section(text):
        lab = QLabel(text.upper())
        lab.setObjectName("Section")
        return lab

    # ---------------------------------------------------------------- loading
    def wait_text(self):
        return "RE-ANALYSING …" if self.waiting else "WAITING FOR THE ANALYSIS …"

    def _current_analysis(self):
        dj = self.win.s.dj
        if dj is not None:
            st, a = dj.analysis_state(self.path)
            if st == "done":
                return a
            if st in ("queued", "analysing"):
                return None
        now = time.monotonic()
        if now - self._cached_at > 2.0:
            from ..analyze import load_cached
            self._cached_at = now
            new = load_cached(self.path)
            if new is not None and (self._cached is None or new != self._cached):
                self._cached = new
        return self._cached

    def _tick(self):
        before = (self.a, self.wave_ready(), self.preview.playing)
        a = self._current_analysis()
        if a is not None and a is not self.a and not (self.dirty() and self.a is not None
                                                       and not self.waiting):
            first = self.a is None
            self._load(a)
            if not first:
                self.status.setText("New analysis loaded.")
        if self.wave is None:
            if self._wave_job is None:
                self._wave_job = self.win.wave_pool.submit(wave_job, self.path)
            elif self._wave_job.done():
                try:
                    self.wave = Wave(*self._wave_job.result())
                except Exception as e:  # noqa: BLE001
                    self.status.setText(f"Waveform failed: {e!r}")
                    self.wave = False
        if self.audio is None and not self._decoding:
            self._decoding = True
            threading.Thread(target=self._decode, daemon=True).start()
        if self.error:
            self.status.setText(self.error)
            self.error = None
        self.play_btn.setText("Stop" if self.preview.playing else "Play")
        # repaint only when something moved: idle editors cost nothing while a set plays
        if self.preview.playing or before != (self.a, self.wave_ready(), self.preview.playing) \
                or self.a is None:
            self.view.update()

    def _decode(self):
        from ..decode import decode
        try:
            self.audio = decode(self.path, sr=self.preview.sr, channels=2).audio
        except Exception as e:  # noqa: BLE001
            self.error = f"Could not decode: {e!r}"
            self.audio = False

    def _load(self, a):
        first = self.a is None
        self.a = a
        self.waiting = False
        sr = self.preview.sr
        self.tr = Track(name=Path(self.path).name, audio=np.zeros((0, 2), np.float32), sr=sr,
                        bpm=a["bpm"], first_beat=a["first_beat"], beat_period=a["beat_period"],
                        downbeat_beat=a["downbeat_beat"], analysis=a, path=self.path)
        self.L = int(a.get("phrase_bars", 8))
        self.anchors = sorted(int(b) for b in a.get("phrase_anchors", []))
        self._update_starts()
        self.marks = {n: (a["markers"].get(n) or {}).get("bar") for n in EDITABLE}
        if first:
            # first load: the whole track (the editor is mostly used for the beat
            # grid; zoom in with the wheel where it needs work)
            self.view.center_on = None
            if self.view.isVisible():
                self.view.fit()
        elif self.focus_bar is None and len(a["bars"]["start"]):
            # reloaded after a grid change: the view stays where it is (it counts
            # in seconds), and Enter targets the phrase start where you work
            kb = int(np.argmin(np.abs(np.asarray(a["bars"]["start"]) - self.last_t)))
            self.focus_bar = self.nearest_phrase(kb)
        self._refresh()

    def wave_ready(self):
        return isinstance(self.wave, Wave)

    # ---------------------------------------------------------------- state
    def change(self) -> np.ndarray:
        return np.asarray((self.a or {}).get("bars", {}).get("change") or [], float)

    def dirty(self) -> bool:
        # while a save is being re-analysed the changes are already stored
        return not self.waiting and bool(self.pending())

    def is_changed(self, name) -> bool:
        a = self.a or {}
        return name in EDITABLE and self.marks.get(name) != (a.get("markers", {}).get(name) or {}).get("bar")

    def pending(self) -> dict:
        """Corrections for what has been changed here but not saved."""
        a = self.a
        if a is None:
            return {}
        out = {}
        starts = a["bars"]["start"]
        if self.L != int(a.get("phrase_bars", 8)):
            out["phrase_bars"] = self.L
        if self.anchors_changed():
            # none left: the correction is removed (None)
            out["phrase_starts"] = [corrections.fmt_time(starts[b]) for b in self.anchors
                                    if b < len(starts)] or None
            out["phrase_offset_bars"] = None       # the older form is replaced
        for n in EDITABLE:
            if self.is_changed(n) and self.marks[n] is not None and self.marks[n] < len(starts):
                out[n] = corrections.fmt_time(starts[self.marks[n]])
        return out

    def anchors_changed(self) -> bool:
        return self.anchors != sorted(int(b) for b in (self.a or {}).get("phrase_anchors", []))

    def _update_starts(self):
        """All phrase starts: the analysis's, or the grid recomputed (as the
        analysis does) when the length or the hand-set starts are changed here."""
        a = self.a
        nb = len(a["bars"]["start"])
        if self.L == int(a.get("phrase_bars", 8)) and not self.anchors_changed() \
                and a.get("phrase_starts"):
            st = [int(b) for b in a["phrase_starts"]]
        else:
            from ..structure import phrase_grid
            st = phrase_grid(self.change(), self.L, self.anchors,
                             start=int(a.get("phrase_from", 0))) if len(self.change()) else [0]
        first, last = st[0], st[-1]
        before = list(range(first - self.L * (first // self.L), first, self.L))
        after = list(range(last + self.L, nb + 1, self.L))
        self.starts = before + st + after
        self._start_set = set(self.starts)

    def is_start(self, bar) -> bool:
        return bar in self._start_set

    def phrase_no(self, bar) -> int:
        """Index of the phrase that bar is in."""
        import bisect
        return bisect.bisect_right(self.starts, bar) - 1

    def prev_start(self, bar) -> int:
        i = self.phrase_no(bar)
        return self.starts[i] if i >= 0 else self.starts[0]

    def next_start(self, bar) -> int:
        import bisect
        i = bisect.bisect_left(self.starts, bar)
        return self.starts[i] if i < len(self.starts) else self.starts[-1] + self.L

    def nearest_phrase(self, bar) -> int:
        return min(self.starts, key=lambda b: (abs(b - bar), b)) if self.starts else 0

    def rephasings(self) -> list[int]:
        """Phrase starts where the grid re-phases (not a phrase length after the previous)."""
        return [b for a_, b in zip(self.starts, self.starts[1:]) if b - a_ != self.L]

    # ---------------------------------------------------------------- panel
    def _refresh(self):
        a = self.a
        if a is None:
            return
        from .app import split_name
        title, artist = split_name(Path(self.path).stem)
        key = (a.get("key") or {}).get("camelot", "")
        self.title.setText(
            f"<span style='font-size:16px;font-weight:600'>{title}</span><br>"
            f"<span style='color:{T.DIM}'>{artist}</span><br>"
            f"<span style='font-family:\"{T.MONO_FAMILY}\";color:{T.DIM}'>"
            f"{a['bpm']:.2f} BPM · {key} · {fmt(a['duration'])}</span>")
        for n, b in self.len_btns.items():
            b.setChecked(n == self.L)
        fb = self.focus_bar if self.focus_bar is not None else (self.starts[0] if self.starts else 0)
        self.start_lab.setText(f"phrase start bar {fb + 1}" +
                               ("  •" if self.anchors_changed() else
                                "  *" if fb in self.anchors else ""))
        for b in self.alt_btns:
            b.deleteLater()
        self.alt_btns = []
        rp = self.rephasings()
        if rp:
            lab = QLabel("The grid shifts (an odd-length section ends) at:")
            lab.setObjectName("Dim")
            lab.setWordWrap(True)
            self.alt_box.addWidget(lab)
            self.alt_btns.append(lab)
            for k in rp[:6]:
                shift = (k - self.prev_start(k - 1)) % self.L
                b = QPushButton(f"bar {k + 1:<4d} {fmt(self.a['bars']['start'][k])}   "
                                f"shift {shift:+d} bar{'s' if abs(shift) != 1 else ''}")
                b.setObjectName("Ghost")
                b.setMinimumHeight(24)
                b.setFont(T.font("mono", 11))
                b.setStyleSheet("text-align: left;" + f"color: {T.SIGNAL if k == self.focus_bar else T.TEXT};")
                b.setToolTip("The phrase grid re-phases here (an odd-length section before it). "
                             "Click to listen across it.")
                b.clicked.connect(lambda _=False, k=int(k): self.audition(k))
                b.setFocusPolicy(Qt.NoFocus)
                self.alt_box.addWidget(b)
                self.alt_btns.append(b)
        else:
            lab = QLabel("One phrase grid through the whole track.")
            lab.setObjectName("Dim")
            lab.setWordWrap(True)
            self.alt_box.addWidget(lab)
            self.alt_btns.append(lab)
        lines = []
        for n in ("bass_in", "bass_out"):
            bar = self.marks.get(n)
            if bar is None:
                lines.append(f"{EDITABLE[n]}: <span style='color:{T.FAINT}'>none</span>")
                continue
            off = bar - self.prev_start(bar)
            if off == 0:
                where = f"<span style='color:{T.OK}'>on a phrase start</span>"
            elif n == "bass_out" and self.is_start(bar + BASS_OUT_SLACK):
                where = (f"<span style='color:{T.OK}'>a bar before a phrase start</span>"
                         f" · swaps on bar {bar + BASS_OUT_SLACK + 1}")
            elif n == "bass_in":
                # B's swap is on its bass in (transition.bass_in_swap_bar)
                swap = bass_in_swap_bar(bar, self.prev_start(bar), self.next_start(bar))
                where = (f"<span style='color:{T.OK}'>next to a phrase start</span> · swaps on bar {swap + 1}"
                         if swap != bar else
                         f"<span style='color:{T.SIGNAL}'>{off} bars into a phrase</span> · "
                         f"swaps on the main start")
            else:
                # the mix puts the swap on a phrase start: A's before bass out, B's after bass in
                swap = bar - off if n == "bass_out" else self.next_start(bar)
                where = (f"<span style='color:{T.SIGNAL}'>{off} bar{'s' if off > 1 else ''} after a "
                         f"phrase start</span> · swaps on bar {swap + 1}")
            lines.append(f"{EDITABLE[n]}: bar {bar + 1} — {where}")
        self.swap_lab.setText("<br>".join(lines))
        d = self.dirty()
        self.save_btn.setEnabled(d)
        self.save_btn.setStyleSheet(f"color: {T.WAVE_BG}; background: {T.SIGNAL}; border-color: {T.SIGNAL};"
                                    if d else "")
        self.revert_btn.setEnabled(d)
        self.setWindowTitle(f"{'• ' if d else ''}{Path(self.path).stem} — AutoDJ")
        self.view.update()

    # ---------------------------------------------------------------- edits
    def set_length(self, n):
        if self.a is None:
            return
        self.L = n
        self._update_starts()
        if self.focus_bar is not None:
            self.focus_bar = self.nearest_phrase(self.focus_bar)
        self._refresh()

    def set_phrase_start(self, bar):
        """A phrase starts on this bar for sure; hand-set starts within a phrase of it
        are replaced. The grid follows (and may still re-phase elsewhere)."""
        if self.a is None:
            return
        bar = int(max(0, bar))
        self.anchors = sorted([b for b in self.anchors if abs(b - bar) >= self.L] + [bar])
        self._update_starts()
        self.focus_bar = bar
        self._refresh()

    def shift_phrase(self, d):
        """Move the phrase start you work on (the triangle) one bar."""
        if self.a is None:
            return
        fb = self.focus_bar if self.focus_bar is not None else self.nearest_phrase(
            int(np.argmin(np.abs(np.asarray(self.a["bars"]["start"]) - self.last_t))))
        self.anchors = [b for b in self.anchors if b != fb]
        self.set_phrase_start(fb + d)

    def revert(self):
        if self.a is not None:
            self.focus_bar = None
            self._load(self.a)
            self.status.setText("Changes reverted.")

    def save(self, extra=None):
        fields = self.pending() | (extra or {})
        if not fields:
            return
        self.win.apply_correction(self.path, fields)
        self.waiting = True
        self.status.setText("Saved — re-analysing the track …")
        self._refresh()

    def context_menu(self, t, pos):
        a, tr = self.a, self.tr
        if a is None:
            return
        self.last_t = t                 # where you work: Enter and a reload follow it
        bars = np.asarray(a["bars"]["start"], float)
        kb = int(np.argmin(np.abs(bars - t)))
        from .app import track_beat_of_time
        beat = round(track_beat_of_time(tr, t))
        t_beat = max(0.0, float(tr.beat_to_sample(beat)) / tr.sr)
        ft = corrections.fmt_time
        menu = QMenu(self)
        head = menu.addAction(f"Bar {kb + 1}  —  {fmt(t)}")
        head.setEnabled(False)
        menu.addSeparator()
        local = {}
        local[menu.addAction(f"Phrase starts here   (bar {kb + 1})")] = ("phrase", kb)
        # a hand-set phrase start near the click (within two bars)
        near = [b for b in self.anchors if abs(b - kb) <= 2]
        if near:
            b = min(near, key=lambda b: abs(b - kb))
            local[menu.addAction(f"Remove the phrase start set by hand   (bar {b + 1})")] = ("unphrase", b)
        for n, label in EDITABLE.items():
            local[menu.addAction(f"{label}{' starts' if label in ('Main', 'Outro') else ''} here   (bar {kb + 1})")] = ("mark", n, kb)
        menu.addSeparator()
        grid = {}
        grid[menu.addAction(f"Fade-out starts here   (bar {kb + 1})")] = {"fade_start": ft(bars[kb])}
        if (a.get("markers") or {}).get("fade_start"):
            grid[menu.addAction("No fade-out — remove FADE")] = {"fade_start": "none"}
        menu.addSeparator()
        grid[menu.addAction(f"Downbeat here — this beat is the one   ({ft(t_beat)})")] = {"downbeat": ft(t_beat)}
        grid[menu.addAction(f"Beat here — move the whole beat grid in time   ({ft(t)})")] = {
            "beat_at": ft(t), "beat_at_snap": True, "beat_shift": None}
        self.win._tempo_menu(menu, float(a["bpm"]), grid)
        corr = {k: v for k, v in corrections.for_file(self.path).items() if k != "note"}
        if corr:
            menu.addSeparator()
            from .app import CORR_LABELS
            sub = menu.addMenu("Remove correction")
            for k, v in corr.items():
                if k == "beat_at_snap":
                    continue
                f = {k: None} | ({"beat_at_snap": None} if k == "beat_at" else {})
                grid[sub.addAction(f"{CORR_LABELS.get(k, k)}   ({v})")] = f
            sub.addSeparator()
            grid[sub.addAction("All for this track")] = {k: None for k in corr} | {"note": None}
        chosen = menu.exec(pos)
        if chosen in local:
            act = local[chosen]
            if act[0] == "phrase":
                self.set_phrase_start(act[1])
            elif act[0] == "unphrase":
                self.anchors = [b for b in self.anchors if b != act[1]]
                self._update_starts()
                self.focus_bar = self.nearest_phrase(act[1])
                self._refresh()
            else:
                self.marks[act[1]] = act[2]
                self._refresh()
        elif chosen in grid:
            fields = grid[chosen]
            if "bpm" in fields or "downbeat" in fields:
                # the bar numbers change: pending phrase starts would point elsewhere
                pend = {k: v for k, v in self.pending().items()
                        if k not in ("phrase_offset_bars", "phrase_bars")}
            else:
                pend = self.pending()
            self.focus_bar = None
            self.save(pend | fields)

    # ---------------------------------------------------------------- listening
    def _can_play(self) -> bool:
        if self.win.s.player is not None or self.win.starting:
            self.status.setText("Listening works when the set is stopped.")
            return False
        if self.audio is None:
            self.status.setText("Still decoding the track …")
            return False
        if self.audio is False or self.a is None:
            return False
        return True

    def _gain(self) -> float:
        lufs = (self.a.get("loudness") or {}).get("lufs", TARGET_LUFS)
        return float(10 ** (np.clip(TARGET_LUFS - lufs, -9, 9) / 20))

    def _clicks(self):
        if not self.click or self.a is None:
            return None, None
        bars = np.asarray(self.a["bars"]["start"], float)
        k = np.arange(len(bars))
        return (bars * self.preview.sr).astype(np.int64), np.isin(k, self.starts)

    def _play(self, t0, t1):
        if not self._can_play():
            return
        c, acc = self._clicks()
        try:
            self.preview.play(self.audio, t0, t1, self._gain(), c, acc)
            self.status.setText("")
        except Exception as e:  # noqa: BLE001
            self.status.setText(f"Could not play: {e!r}")

    def play_from(self, t):
        """Left-click: play from the nearest beat before t."""
        self.last_t = t
        a = self.a
        if a is None:
            return
        bars = np.asarray(a["bars"]["start"], float)
        kb = int(np.argmin(np.abs(bars - t)))
        self.focus_bar = self.nearest_phrase(kb)
        if self.tr is not None:
            from .app import track_beat_of_time
            beat = np.floor(track_beat_of_time(self.tr, t) + 0.25)
            t = max(0.0, float(self.tr.beat_to_sample(beat)) / self.tr.sr)
        self._play(t, t + MAX_PREVIEW_S)
        self.view.update()

    def toggle_play(self):
        if self.preview.playing:
            self.stop()
        else:
            self.play_from(self.last_t)

    def stop(self):
        self.preview.stop()
        self.view.update()

    def audition(self, bar=None):
        """Play AUDITION_BARS bars before and after a phrase start."""
        a = self.a
        if a is None:
            return
        bars = a["bars"]["start"]
        b = self.focus_bar if bar is None else bar
        if b is None:
            b = self.nearest_phrase(int(np.argmin(np.abs(np.asarray(bars) - self.last_t))))
        self.focus_bar = b
        bar_s = float(a["bar_seconds"])
        t = bars[min(b, len(bars) - 1)]
        self._play(max(0.0, t - AUDITION_BARS * bar_s), t + AUDITION_BARS * bar_s)

    def audition_marker(self, name):
        bar = self.marks.get(name)
        if bar is None:
            self.status.setText(f"No {EDITABLE[name].lower()} marker.")
            return
        a = self.a
        bar_s = float(a["bar_seconds"])
        t = a["bars"]["start"][min(bar, len(a["bars"]["start"]) - 1)]
        self.view.show_around(t, 32)
        self.last_t = t
        self._play(max(0.0, t - AUDITION_BARS * bar_s), t + AUDITION_BARS * bar_s)

    # ---------------------------------------------------------------- closing
    def closeEvent(self, ev):
        if self.dirty():
            r = QMessageBox.question(self, "AutoDJ", "Save the changes to this track?",
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                                     QMessageBox.Save)
            if r == QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QMessageBox.Save:
                self.save()
        self.preview.stop()
        self.timer.stop()
        self.win.editors.pop(self.path, None)
        super().closeEvent(ev)
