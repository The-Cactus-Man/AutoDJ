"""The AutoDJ window (PySide6). The interface is in English.

    python -m autodj.gui [tracks, folders or playlists ...]

Two decks with a three-band waveform (low/mid/high), beat grid and markers, a
countdown to the next transition, the Director's buttons and the queue with
analysis status. EQ and volume can be taken over by hand per deck; "Auto" hands
them back to the automation. The look lives in theme.py.

Keys: M mix now, F extend, S skip next, P automix on/off, C compressor on/off.
Stopping and closing ask first (there is no key for stop, so a stray key
press cannot stop a set).
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QLineF, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMainWindow, QMenu,
                               QPlainTextEdit, QPushButton, QSizePolicy, QSplitter, QTableWidget,
                               QTableWidgetItem, QToolTip, QVBoxLayout, QWidget)

from .. import SOURCE_URL, __version__, applog, corrections, paths
from ..director import AUDIO_EXT, Director
from ..engine.transition import phrase_test
from ..live import AudioDeviceError, LivePlayer
from . import theme as T
from . import waveform as WF
from .waveform import Wave, render, wave_job

ZOOM_BEATS = 32               # master beats visible in the zoomed waveform
STRIP_CHUNK = 48              # columns the waveform strip is extended by at a time
EQ_MIN, EQ_MAX = -40.0, 6.0   # dB on the faders; below EQ_MIN = kill
KILL_DB = -60.0
MARKER_LABELS = {"mix_in": "START", "bass_in": "MAIN", "bass_out": "OUTRO",
                 "mix_out": "OUT", "fade_start": "FADE"}
MARK_FIELDS = {"mix_in": "Start", "bass_in": "Main", "bass_out": "Outro", "mix_out": "Out"}
MARKER_HELP = {
    "mix_in": "START (green) — where the mix starts: as the incoming track it begins to be "
              "heard here (mid and high only, its bass is held back until the swap). "
              "Where the track's steady tempo starts.",
    "bass_in": "MAIN (red) — where the track takes over: the bass or whatever else is "
               "its real start. As the incoming track, the bass swap is here (on the "
               "phrase start next to it).",
    "bass_out": "OUTRO (red, dashed) — where the track's content ends: what follows is DJ "
                "beats, a fade-out or the end. As the outgoing track, the bass swap is on "
                "the phrase start at or before this.",
    "mix_out": "OUT (grey) — where the track effectively ends. A hard cut "
               "happens on the phrase start at or before this.",
    "fade_start": "FADE — where a fade-out starts; OUT follows it. Wrong? Right-click → "
                  "Fade-out starts here, or No fade-out.",
    "swap": "SWAP (yellow) — the planned bass swap: the outgoing bass goes out and the "
            "incoming bass comes in here, on a phrase start in both tracks.",
    "cut": "CUT (yellow) — the planned hard cut (the tempos are too far apart to mix).",
}


def marker_help(name, mk) -> str:
    text = MARKER_HELP.get(name, name)
    if isinstance(mk, dict) and mk.get("bar") is not None:
        text += f"\nBar {mk['bar'] + 1}"
        if mk.get("pending"):
            text += " · saved, re-analysing …"
        elif mk.get("manual"):
            text += " · set by hand"
    return text


class MarkerTips:
    """Mixin for the waveforms: hovering a marker line shows what it is. The
    view fills self._marks with (x, name, marker) while painting."""

    _marks: list = []

    def event(self, ev):
        if ev.type() == QEvent.ToolTip:
            x = ev.pos().x()
            near = min(self._marks, key=lambda m: abs(m[0] - x), default=None)
            if near is not None and abs(near[0] - x) <= 6:
                QToolTip.showText(ev.globalPos(), marker_help(near[1], near[2]), self)
            else:
                QToolTip.showText(ev.globalPos(), self.toolTip(), self)
            return True
        return super().event(ev)


def draw_tags(p: QPainter, items, W, rows):
    """Small labels by lines, without overlapping: items are (x, text, colour);
    each goes in the first row (y) where it fits, to the right of its line (to
    the left at the right edge)."""
    fm = p.fontMetrics()
    taken = [[] for _ in rows]
    for x, text, col in sorted(items, key=lambda it: it[0]):
        w = fm.horizontalAdvance(text) + 8
        x0 = x + 2 if x + 2 + w <= W - 2 else x - 2 - w
        row = next((i for i, occ in enumerate(taken)
                    if all(x0 + w + 2 <= a or x0 >= b + 2 for a, b in occ)), 0)
        taken[row].append((x0, x0 + w))
        r = QRectF(x0, rows[row], w, 12)
        p.setPen(Qt.NoPen)
        p.setBrush(T.qc(col))
        p.drawRoundedRect(r, 2.5, 2.5)
        p.setPen(T.qc(T.WAVE_BG))
        p.drawText(r, Qt.AlignCenter, text)
CORR_LABELS = {"bpm": "tempo", "downbeat": "downbeat", "beat_at": "beat", "beat_at_snap": "beat (snapped)",
               "beat_shift": "beat shift", "phrase_bars": "phrase length",
               "phrase_offset_bars": "phrase start (old)", "phrase_starts": "phrase starts",
               "mix_in": "start", "bass_in": "main",
               "bass_out": "outro", "mix_out": "out", "fade_start": "fade-out"}

STATE_FILE = paths.STATE_FILE
PLAYLIST_DIR = paths.PLAYLIST_DIR


def fmt_time(s: float) -> str:
    s = max(0.0, s)
    return f"{int(s // 60)}:{s % 60:04.1f}"


_LEAD = None


def split_name(stem: str) -> tuple[str, str]:
    """'01 - Artist - Title' -> (title, artist). Track numbers and vinyl sides
    ('A', 'B2') at the start are removed; without ' - ' the whole name is the title."""
    import re
    global _LEAD
    if _LEAD is None:
        _LEAD = re.compile(r"^\s*(?:\d+(?:\.\d+)?\.?|[A-D]\d?)\s*-\s+|^\s*\d+\.\s+")
    s = _LEAD.sub("", stem, count=1)
    if " - " in s:
        artist, title = s.split(" - ", 1)
        return _LEAD.sub("", title, count=1).strip(), artist.strip()
    return s.strip(), ""


def track_beat_of_time(tr, t: float) -> float:
    """The track's beat number at time t (the inverse of beat_to_sample)."""
    k = (t - tr.first_beat) / tr.beat_period
    for _ in range(3):
        k -= (float(tr.beat_to_sample(k)) / tr.sr - t) / tr.beat_period
    return k


def load_state() -> dict:
    try:
        import json
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(data: dict):
    import json
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(STATE_FILE)


def span(text, kind="label", color=None, px=None, weight=None):
    """HTML snippet for rich text in labels."""
    fam = {"label": T.LABEL_FAMILY, "mono": T.MONO_FAMILY, "ui": T.UI_FAMILY}[kind]
    st = [f"font-family:'{fam}'"]
    if color:
        st.append(f"color:{color}")
    if px:
        st.append(f"font-size:{px}px")
    if weight:
        st.append(f"font-weight:{weight}")
    if kind == "label":
        st.append("letter-spacing:1px")
        text = text.upper()
    return f"<span style=\"{';'.join(st)}\">{text}</span>"


def panel(name="Panel") -> QFrame:
    f = QFrame()
    f.setObjectName(name)
    return f


def section(text: str) -> QLabel:
    lab = QLabel(text.upper())
    lab.setObjectName("Section")
    return lab


# ======================================================================= state
class Shared:
    """What the views read every frame."""

    def __init__(self):
        self.dj: Director | None = None
        self.player: LivePlayer | None = None
        self.waves: dict[str, Wave] = {}     # per file path
        self.heard = 0.0
        self.mark_menu = None                # MainWindow.mark_menu(deck, tr, t, pos, fine)

    def plan(self):
        dj = self.dj
        return dj.plan[1] if dj and dj.plan else None


# ======================================================================= views
def rounded_clip(p: QPainter, W, H, r=6.0):
    path = QPainterPath()
    path.addRoundedRect(QRectF(0, 0, W, H), r, r)
    p.setClipPath(path)


class ZoomView(MarkerTips, QWidget):
    """Waveform around what is heard, in master beats: both decks scroll at the
    same speed and their beat grids line up when they are in sync."""

    def __init__(self, shared: Shared, deck: str):
        super().__init__()
        self.s, self.deck = shared, deck
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setToolTip("Right-click to correct the downbeat, beat grid, phrase or markers")
        self._strip = None
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self.f_tag = T.font("label", 10, QFont.DemiBold)
        self.f_msg = T.font("label", 12, QFont.DemiBold)

    def contextMenuEvent(self, ev):
        dj = self.s.dj
        d = dj.mx.decks[self.deck] if dj else None
        if d is None or d.track is None or self.s.mark_menu is None:
            return
        mb = self.s.heard - ZOOM_BEATS / 2 + ev.pos().x() / max(1, self.width()) * ZOOM_BEATS
        tb = float(d.track_beat_at(mb))
        t = float(d.track.beat_to_sample(tb)) / d.track.sr
        self.s.mark_menu(self.deck, d.track, t, ev.globalPos(), True)

    def _columns_img(self, d, tr, wave, bpp, H, j0, n):
        mb = (j0 + np.arange(n + 1)) * bpp
        pos = tr.beat_to_sample(d.track_beat_at(mb))
        lo, mi, hi = wave.columns(pos, tr.sr)
        silent = (mb[:-1] < d.start_master) | (mb[:-1] >= d.stop_master)
        outside = (pos[:-1] < 0) | (pos[:-1] >= len(tr.audio))
        for arr in (lo, mi, hi):
            arr[silent] *= 0.25
            arr[outside] = 0.0
        return render(lo, mi, hi, H)

    def _strip_for(self, d, tr, wave, bpp, H, j_need0, j_need1):
        """The waveform as a strip pinned to the master beats: column j covers
        master beats [j·bpp, (j+1)·bpp). The columns are sampled at the same
        places every frame (the shape does not shimmer), and the strip is shifted
        sideways. It is extended forwards in small chunks, and redrawn completely
        only when the deck moves or the size changes."""
        key = (id(tr), id(wave), d.master_anchor, d.track_anchor, d.ratio,
               d.start_master, d.stop_master, bpp, H, WF.PALETTE_GEN)
        st = self._strip
        w = j_need1 - j_need0
        if st is not None and st[0] == key and st[1] <= j_need0:
            _, j0, n, qi, img = st
            if j_need1 <= j0 + n:
                return st
            if j_need1 - (j0 + n) < w:
                add = max(STRIP_CHUNK, j_need1 - (j0 + n))
                new = self._columns_img(d, tr, wave, bpp, H, j0 + n, add)
                keep_from = max(0, j_need0 - w // 4 - j0)
                img = np.ascontiguousarray(np.concatenate([img[:, keep_from:], new], axis=1))
                j0, n = j0 + keep_from, img.shape[1]
                qi = QImage(img.data, n, H, 4 * n, QImage.Format_RGBA8888)
                self._strip = (key, j0, n, qi, img)
                return self._strip
        j0, n = j_need0 - w // 4, w + w // 4 + STRIP_CHUNK
        img = self._columns_img(d, tr, wave, bpp, H, j0, n)
        qi = QImage(img.data, n, H, 4 * n, QImage.Format_RGBA8888)
        self._strip = (key, j0, n, qi, img)
        return self._strip

    def _tag(self, p, x, text, color, y=4):
        """Small label with a coloured background by a line."""
        fm = p.fontMetrics()
        w = fm.horizontalAdvance(text) + 10
        r = QRectF(x + 3, y, w, 15)
        c = T.qc(color)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(r, 3, 3)
        p.setPen(T.qc(T.WAVE_BG))
        p.drawText(r, Qt.AlignCenter, text)

    def paintEvent(self, ev):
        p = QPainter(self)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, T.qc(T.BG1))
        p.setRenderHint(QPainter.Antialiasing, True)
        rounded_clip(p, W, H)
        p.fillRect(0, 0, W, H, T.qc(T.WAVE_BG))
        dj = self.s.dj
        if dj is None:
            return
        d = dj.mx.decks[self.deck]
        tr = d.track
        heard = self.s.heard
        m0, m1 = heard - ZOOM_BEATS / 2, heard + ZOOM_BEATS / 2
        bpp = ZOOM_BEATS / max(1, W)
        x_of = lambda mb: (mb - m0) / bpp
        self._marks = []
        if tr is None:
            p.setFont(self.f_msg)
            p.setPen(T.qc(T.FAINT))
            p.drawText(QRectF(0, 0, W, H), Qt.AlignCenter, "EMPTY")
        else:
            wave = self.s.waves.get(tr.path)
            if wave is not None:
                j_need0 = int(np.floor(m0 / bpp)) - 1
                _, j0, n, qi, _ = self._strip_for(d, tr, wave, bpp, H, j_need0, j_need0 + W + 3)
                p.save()
                p.setRenderHint(QPainter.SmoothPixmapTransform, True)
                p.translate(j0 - m0 / bpp, 0.0)        # fractional pixels: smooth scrolling
                p.drawImage(0, 0, qi)
                p.restore()
                p.fillRect(QRectF(0, 0, W / 2, H), QColor(8, 7, 10, 125))   # what has been heard
            # beat grid
            a = tr.analysis
            is_phrase = phrase_test(tr)
            tb0, tb1 = float(d.track_beat_at(m0)), float(d.track_beat_at(m1))
            k0, k1 = int(np.ceil(min(tb0, tb1))), int(np.floor(max(tb0, tb1)))
            step = 1 if d.ratio <= 1 else 2
            bone = QColor(T.TEXT)
            for k in range(k0, k1 + 1, step):
                x = float(x_of(d.master_beat_of(k)))
                rel = k - tr.downbeat_beat
                if rel % 4 == 0:
                    if is_phrase(rel // 4):
                        bone.setAlpha(150)
                        p.setPen(QPen(bone, 1.6))
                    else:
                        bone.setAlpha(70)
                        p.setPen(QPen(bone, 1.0))
                    p.drawLine(QLineF(x, 0, x, H))
                else:
                    bone.setAlpha(55)
                    p.setPen(QPen(bone, 1.0))
                    p.drawLine(QLineF(x, 0, x, 5))
                    p.drawLine(QLineF(x, H - 5, x, H))
            # markers (* = set by hand)
            p.setFont(self.f_tag)
            for name, mk in (a.get("markers") or {}).items():
                if not mk:
                    continue
                x = float(x_of(d.master_beat_of(tr.bar_beat(mk["bar"]))))
                if -80 <= x <= W + 10:
                    col = T.MARKERS.get(name, T.DIM)
                    p.setPen(QPen(T.qc(col), 1.6, Qt.DashLine if name == "bass_out" else Qt.SolidLine))
                    p.drawLine(QLineF(x, 0, x, H))
                    self._tag(p, x, MARKER_LABELS.get(name, name) + ("*" if mk.get("manual") else ""),
                              col, y=H - 19)
                    self._marks.append((x, name, mk))
            if heard < d.start_master and np.isfinite(d.start_master):
                bars = (d.start_master - heard) / 4
                msg = f"CUED  ·  STARTS IN {bars:.0f} BARS" if bars >= 1 else "CUED"
                p.setFont(self.f_msg)
                tw = p.fontMetrics().horizontalAdvance(msg) + 20
                r = QRectF(W / 2 + 14, H / 2 - 12, tw, 24)
                p.setPen(QPen(T.qc(T.LINE2), 1))
                p.setBrush(T.qc(T.BG1))
                p.drawRoundedRect(r, 5, 5)
                p.setPen(T.qc(T.SIGNAL))
                p.drawText(r, Qt.AlignCenter, msg)
        # planned swap
        plan = self.s.plan()
        if plan is not None and self.deck in (plan.out_deck, plan.in_deck):
            x = x_of(plan.swap_beat)
            if -60 <= x <= W:
                p.setPen(QPen(T.qc(T.SIGNAL), 2.4))
                p.drawLine(QLineF(x, 0, x, H))
                p.setFont(self.f_tag)
                self._tag(p, x, "SWAP" if plan.kind == "swap" else plan.kind.upper(), T.SIGNAL)
                self._marks.append((x, "swap" if plan.kind == "swap" else "cut", None))
        # playhead with small triangles at the top and bottom
        p.setPen(Qt.NoPen)
        p.setBrush(T.qc(T.TEXT))
        cx = W / 2
        p.drawRect(QRectF(cx - 0.75, 0, 1.5, H))
        p.drawPolygon(QPolygonF([QPointF(cx - 5, 0), QPointF(cx + 5, 0), QPointF(cx, 6)]))
        p.drawPolygon(QPolygonF([QPointF(cx - 5, H), QPointF(cx + 5, H), QPointF(cx, H - 6)]))


class OverviewView(MarkerTips, QWidget):
    """The whole track: waveform, the played part dimmed, markers, playhead, the swap."""

    def __init__(self, shared: Shared, deck: str):
        super().__init__()
        self.s, self.deck = shared, deck
        self.setFixedHeight(46)
        self._cache = (None, None)
        self._marks = []
        self.f_tag = T.font("label", 9, QFont.DemiBold)
        self.setToolTip("Right-click to correct the markers (snapped to the nearest bar). "
                        "Hover a line to see what it is.")

    def contextMenuEvent(self, ev):
        dj = self.s.dj
        d = dj.mx.decks[self.deck] if dj else None
        if d is None or d.track is None or self.s.mark_menu is None:
            return
        tr = d.track
        t = ev.pos().x() / max(1, self.width()) * len(tr.audio) / tr.sr
        self.s.mark_menu(self.deck, tr, t, ev.globalPos(), False)

    def _image(self, tr, wave, W, H):
        key = (id(tr), W, H, WF.PALETTE_GEN)
        if self._cache[0] != key:
            pos = np.linspace(0, len(tr.audio), W + 1)
            lo, mi, hi = wave.columns(pos, tr.sr)
            img = render(lo, mi, hi, H)
            self._cache = (key, (img, QImage(img.data, W, H, 4 * W, QImage.Format_RGBA8888)))
        return self._cache[1][1]

    def paintEvent(self, ev):
        p = QPainter(self)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, T.qc(T.BG1))
        p.setRenderHint(QPainter.Antialiasing, True)
        rounded_clip(p, W, H, 5)
        p.fillRect(0, 0, W, H, T.qc(T.WAVE_BG))
        dj = self.s.dj
        if dj is None:
            return
        d = dj.mx.decks[self.deck]
        tr = d.track
        if tr is None:
            return
        wave = self.s.waves.get(tr.path)
        dur = len(tr.audio) / tr.sr
        x_of_t = lambda t: t / dur * W
        if wave is not None:
            p.drawImage(0, 0, self._image(tr, wave, W, H))
        t_now = float(tr.beat_to_sample(d.track_beat_at(self.s.heard))) / tr.sr
        if d.start_master <= self.s.heard:
            p.fillRect(QRectF(0, 0, x_of_t(t_now), H), QColor(8, 7, 10, 140))
        # lines at the very edges (mix in on bar 1) are drawn just inside, or the
        # rounded corner and the playhead would hide them
        edge = lambda x: min(max(x, 2.0), W - 2.0)  # noqa: E731
        self._marks, tags = [], []
        for name, mk in (tr.analysis.get("markers") or {}).items():
            if mk:
                col = T.MARKERS.get(name, T.DIM)
                x = edge(x_of_t(mk["time"]))
                p.setPen(QPen(T.qc(col), 2.2, Qt.DashLine if name == "bass_out" else Qt.SolidLine))
                p.drawLine(QLineF(x, 0, x, H))
                tags.append((x, MARKER_LABELS.get(name, name) + ("*" if mk.get("manual") else ""), col))
                self._marks.append((x, name, mk))
        plan = self.s.plan()
        if plan is not None and self.deck in (plan.out_deck, plan.in_deck):
            t = float(tr.beat_to_sample(d.track_beat_at(plan.swap_beat))) / tr.sr
            x = edge(x_of_t(t))
            p.setPen(QPen(T.qc(T.SIGNAL), 3))
            p.drawLine(QLineF(x, 0, x, H))
            kind = "swap" if plan.kind == "swap" else "cut"
            tags.append((x, kind.upper(), T.SIGNAL))
            self._marks.append((x, kind, None))
        p.setPen(Qt.NoPen)
        p.setBrush(T.qc(T.TEXT))
        p.drawRect(QRectF(x_of_t(t_now) - 1, 0, 2, H))
        p.setFont(self.f_tag)
        draw_tags(p, tags, W, (2, 17, 32))


class Fader(QWidget):
    """Vertical fader, custom drawn. Drag to take over, double-click for auto."""

    moved = Signal(float)
    released_to_auto = Signal()

    def __init__(self, lo: float, hi: float, accent: str):
        super().__init__()
        self.lo, self.hi, self.accent = lo, hi, accent
        self.value = 0.0
        self.manual = False
        self.dragging = False
        self.setMinimumSize(34, 100)
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip("Drag to take over · double-click to hand back to automix")

    def _y_of(self, v):
        H = self.height()
        f = (np.clip(v, self.lo - 1, self.hi) - (self.lo - 1)) / (self.hi - self.lo + 1)
        return 8 + (1 - f) * (H - 16)

    def _v_of(self, y):
        H = self.height()
        f = 1 - (y - 8) / max(1, H - 16)
        return float(np.clip(self.lo - 1 + f * (self.hi - self.lo + 1), self.lo - 1, self.hi))

    def set_value(self, v, manual):
        if (v, manual) != (self.value, self.manual):
            self.value, self.manual = v, manual
            self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.dragging = True
            self.moved.emit(self._v_of(ev.position().y()))

    def mouseMoveEvent(self, ev):
        if self.dragging:
            self.moved.emit(self._v_of(ev.position().y()))

    def mouseReleaseEvent(self, ev):
        self.dragging = False

    def mouseDoubleClickEvent(self, ev):
        self.released_to_auto.emit()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        W = self.width()
        cx = W / 2
        top, bot = self._y_of(self.hi), self._y_of(self.lo - 1)
        # scale: 0 dB and every 10 dB
        for db in range(int(self.hi) // 10 * 10, int(self.lo) - 1, -10):
            y = self._y_of(db)
            p.setPen(QPen(T.qc(T.TEXT if db == 0 else T.LINE2, 160 if db == 0 else 255), 1))
            p.drawLine(QLineF(cx - 13, y, cx - 8, y))
            p.drawLine(QLineF(cx + 8, y, cx + 13, y))
        # track and fill up to the value
        p.setPen(Qt.NoPen)
        p.setBrush(T.qc(T.BG0))
        p.drawRoundedRect(QRectF(cx - 2.5, top, 5, bot - top), 2.5, 2.5)
        y = self._y_of(self.value)
        p.setBrush(T.qc(T.MANUAL if self.manual else self.accent, 90))
        p.drawRoundedRect(QRectF(cx - 1.5, y, 3, bot - y), 1.5, 1.5)
        # knob
        cap = QRectF(cx - 12, y - 6, 24, 12)
        p.setBrush(T.qc(T.BG3))
        p.setPen(QPen(T.qc(T.MANUAL if self.manual else T.LINE2), 1.2))
        p.drawRoundedRect(cap, 3, 3)
        p.setPen(QPen(T.qc(T.TEXT), 1.4))
        p.drawLine(QLineF(cx - 7, y, cx + 7, y))


class Strip(QWidget):
    """A fader (EQ band or volume). Touching it takes over by hand; otherwise it
    shows the automation's value. Cinnabar = manual."""

    def __init__(self, shared: Shared, deck: str, param: str, label: str):
        super().__init__()
        self.s, self.deck, self.param = shared, deck, param
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.value = QLabel("0")
        self.value.setAlignment(Qt.AlignCenter)
        self.value.setFont(T.font("mono", 11))
        self.value.setFixedWidth(42)
        self.fader = Fader(EQ_MIN, EQ_MAX if param != "fader" else 0.0, T.DECK[deck])
        self.fader.moved.connect(self._moved)
        self.fader.released_to_auto.connect(self.release)
        name = QLabel(label)
        name.setAlignment(Qt.AlignCenter)
        name.setObjectName("Section")
        lay.addWidget(self.value)
        lay.addWidget(self.fader, 1, Qt.AlignHCenter)
        lay.addWidget(name)

    def _deck(self):
        dj = self.s.dj
        return dj.mx.decks[self.deck] if dj else None

    def _moved(self, db):
        d = self._deck()
        if d is not None:
            d.manual[self.param] = KILL_DB if db < EQ_MIN else round(db, 1)

    def release(self):
        d = self._deck()
        if d is not None:
            d.manual[self.param] = None

    def kill(self):
        d = self._deck()
        if d is not None:
            d.manual[self.param] = None if d.manual[self.param] == KILL_DB else KILL_DB

    def refresh(self):
        d = self._deck()
        if d is None:
            return
        manual = d.manual[self.param]
        db = d.out_db[self.param]
        self.fader.set_value(max(db, EQ_MIN - 1), manual is not None)
        self.value.setText("KILL" if db <= EQ_MIN else f"{db:+.0f}")
        self.value.setStyleSheet(f"color: {T.MANUAL if manual is not None else T.DIM};")


class Badge(QWidget):
    """The deck's letter in a rounded box in the deck's colour."""

    def __init__(self, letter: str, color: str):
        super().__init__()
        self.letter, self.color = letter, color
        self.setFixedSize(30, 30)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        p.setPen(Qt.NoPen)
        p.setBrush(T.qc(self.color))
        p.drawRoundedRect(r, 7, 7)
        p.setPen(T.qc(T.BG0))
        p.setFont(T.font("label", int(self.height() * 0.6), QFont.Bold))
        p.drawText(r, Qt.AlignCenter, self.letter)


class DeckPanel(QFrame):
    def __init__(self, shared: Shared, deck: str):
        super().__init__()
        self.setObjectName("Panel")
        self.s, self.deck = shared, deck
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(12)
        self.badge = Badge(deck, T.DECK[deck])
        top.addWidget(self.badge, 0, Qt.AlignTop)
        names = QVBoxLayout()
        names.setSpacing(0)
        self.title = QLabel("—")
        self.title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.artist = QLabel("")
        self.artist.setObjectName("Dim")
        names.addWidget(self.title)
        names.addWidget(self.artist)
        top.addLayout(names, 1)
        self.time = QLabel("")
        self.time.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.time.setTextFormat(Qt.RichText)
        top.addWidget(self.time)
        left.addLayout(top)
        self.info = QLabel("")
        self.info.setTextFormat(Qt.RichText)
        left.addWidget(self.info)
        self.zoom = ZoomView(shared, deck)
        self.overview = OverviewView(shared, deck)
        left.addWidget(self.zoom, 1)
        left.addWidget(self.overview)
        lay.addLayout(left, 1)
        self.eq_box = QWidget()
        eq = QGridLayout(self.eq_box)
        eq.setContentsMargins(0, 0, 0, 0)
        eq.setHorizontalSpacing(4)
        eq.setVerticalSpacing(8)
        self.strips = [Strip(shared, deck, p, l) for p, l in
                       (("high", "Hi"), ("mid", "Mid"), ("low", "Low"), ("fader", "Vol"))]
        for i, st in enumerate(self.strips):
            eq.addWidget(st, 0, i)
        kill = QPushButton("Kill low")
        kill.setToolTip("Close or open the low band by hand")
        kill.clicked.connect(self.strips[2].kill)
        auto = QPushButton("Auto")
        auto.setToolTip("Hand EQ and volume back to automix")
        auto.clicked.connect(lambda: [st.release() for st in self.strips])
        eq.addWidget(kill, 1, 0, 1, 2)
        eq.addWidget(auto, 1, 2, 1, 2)
        lay.addWidget(self.eq_box)
        self._title_px = 16

    def set_mode(self, mode: str, screen_h: int):
        """minimal: title, time and overview. compact: + zoomed waveform and info.
        full: + EQ and volume; the sizes follow the window height."""
        self.zoom.setVisible(mode != "minimal")
        self.info.setVisible(mode != "minimal")
        self.artist.setVisible(mode != "minimal")
        self.eq_box.setVisible(mode == "full")
        m = self.layout()
        if mode == "minimal":
            self.overview.setFixedHeight(30)
            self._title_px = 14
            m.setContentsMargins(12, 8, 12, 8)
            self.badge.setFixedSize(24, 24)
        elif mode == "compact":
            self.overview.setFixedHeight(34)
            self.zoom.setMinimumHeight(70)
            self.zoom.setMaximumHeight(140)
            self._title_px = 15
            m.setContentsMargins(14, 10, 14, 10)
            self.badge.setFixedSize(28, 28)
        else:
            self.overview.setFixedHeight(int(np.clip(screen_h * 0.045, 40, 72)))
            self.zoom.setMinimumHeight(int(np.clip(screen_h * 0.13, 100, 260)))
            self.zoom.setMaximumHeight(16777215)
            self._title_px = int(np.clip(screen_h / 56, 16, 22))
            m.setContentsMargins(14, 12, 14, 12)
            self.badge.setFixedSize(32, 32)
        self.title.setFont(T.font("ui", self._title_px, QFont.DemiBold))
        self.artist.setFont(T.font("ui", max(12, self._title_px - 3)))

    def refresh(self, text=True):
        """The waveforms are redrawn every frame, the text and the faders (text=True)
        less often."""
        dj = self.s.dj
        self.zoom.update()
        self.overview.update()
        if dj is None or not text:
            return
        for st in self.strips:
            st.refresh()
        d = dj.mx.decks[self.deck]
        tr = d.track
        if tr is None:
            self.title.setText("—")
            self.artist.setText("")
            self.info.setText("")
            self.time.setText("")
            return
        title, artist = split_name(Path(tr.name).stem)
        self.title.setText(title)
        self.artist.setText(artist)
        heard = self.s.heard
        tb = float(d.track_beat_at(heard))
        t = float(tr.beat_to_sample(tb)) / tr.sr
        dur = len(tr.audio) / tr.sr
        bpm_now = dj.mx.clock.bpm * d.ratio
        pitch = (bpm_now / tr.bpm - 1) * 100
        bar = (tb - tr.downbeat_beat) / 4
        key = (tr.analysis.get("key") or {}).get("camelot", "")
        playing = d.start_master <= heard < d.stop_master
        mono = lambda s, c=T.TEXT: span(s, "mono", c, 12)
        lab = lambda s: span(s, "label", T.FAINT, 11, 600)
        gap = "&nbsp;" * 5
        state = "" if playing else gap + span("cued" if heard < d.start_master else "silent", "label",
                                              T.SIGNAL if heard < d.start_master else T.FAINT, 11, 600)
        self.info.setText(
            f"{lab('bpm')}&nbsp; {mono(f'{bpm_now:.2f}')} {mono(f'({pitch:+.1f} %)', T.DIM)}"
            f"{gap}{lab('orig')}&nbsp; {mono(f'{tr.bpm:.2f}', T.DIM)}"
            f"{gap}{lab('key')}&nbsp; {mono(key)}"
            f"{gap}{lab('bar')}&nbsp; {mono(f'{bar:.1f}')}"
            f"{gap}{lab('gain')}&nbsp; {mono(f'{tr.gain_db:+.1f} dB', T.DIM)}{state}")
        big = 20 if self._title_px >= 16 else 16
        self.time.setText(f"{span(fmt_time(t), 'mono', T.TEXT, big, 500)}"
                          f"&nbsp;&nbsp;{span('−' + fmt_time(dur - t), 'mono', T.FAINT, big - 4)}")


class KeyButton(QPushButton):
    """Button with its key printed on the right, dimmed."""

    def __init__(self, text: str, key: str, checkable=False):
        super().__init__(text)
        self.key = key
        self.setCheckable(checkable)
        self.setStyleSheet("padding-right: 28px;")
        self.f_key = T.font("mono", 10, QFont.Medium)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.width() - 23, (self.height() - 16) / 2, 15, 16)
        p.setPen(QPen(T.qc(T.LINE2), 1))
        p.setBrush(T.qc(T.BG1))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(T.qc(T.SIGNAL if self.isChecked() else T.DIM))
        p.setFont(self.f_key)
        p.drawText(r, Qt.AlignCenter, self.key)


class ChevronCombo(QComboBox):
    """Combo box with its own arrow (the style sheet removes Fusion's)."""

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(T.qc(T.DIM), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        x, y = self.width() - 13, self.height() / 2
        p.drawPolyline(QPolygonF([QPointF(x - 4, y - 2), QPointF(x, y + 2), QPointF(x + 4, y - 2)]))


class CenterPanel(QFrame):
    """The transport row: start/stop, master tempo, countdown and the buttons."""

    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(6)
        lay = QHBoxLayout()
        lay.setSpacing(8)
        self.play = QPushButton("PLAY")
        self.play.setObjectName("Play")
        self.play.setMinimumWidth(96)
        self.play.setCursor(Qt.PointingHandCursor)
        self.bpm = QLabel("")
        self.bpm.setTextFormat(Qt.RichText)
        self.countdown = QLabel("")
        self.countdown.setTextFormat(Qt.RichText)
        self.mix_now = KeyButton("Mix now", "M")
        self.extend = KeyButton("Extend +16", "F")
        self.skip = KeyButton("Skip next", "S")
        self.auto = KeyButton("Automix", "P", checkable=True)
        self.auto.setChecked(True)
        self.mbc = KeyButton("Comp", "C", checkable=True)
        self.mbc.setToolTip("Multiband compressor on the master")
        self.keylock = ChevronCombo()
        self.keylock.addItems(["finer", "faster", "off"])
        self.keylock.setToolTip("Keylock: tempo changes without pitch change (choose before starting)")
        self.gr = QLabel("")
        self.gr.setFont(T.font("mono", 11))
        self.gr.setObjectName("Dim")
        self.keylock_label = section("Keylock")
        lay.addWidget(self.play)
        lay.addSpacing(14)
        lay.addWidget(self.bpm)
        lay.addSpacing(22)
        lay.addWidget(self.countdown, 1)
        for w in (self.gr, self.mix_now, self.extend, self.skip, self.auto, self.mbc):
            lay.addWidget(w)
        lay.addSpacing(10)
        lay.addWidget(self.keylock_label)
        lay.addWidget(self.keylock)
        outer.addLayout(lay)
        self.rule = QFrame()
        self.rule.setFixedHeight(1)
        self.rule.setStyleSheet(f"background: {T.LINE};")
        outer.addWidget(self.rule)
        self.next_info = QLabel("")
        self.next_info.setTextFormat(Qt.RichText)
        outer.addWidget(self.next_info)
        self.short = False

    def set_mode(self, mode: str):
        self.next_info.setVisible(mode != "minimal")
        self.rule.setVisible(mode != "minimal")
        self.gr.setVisible(mode == "full")
        self.short = mode == "minimal"
        for b, long_, s in ((self.mix_now, "Mix now", "Mix"), (self.extend, "Extend +16", "+16"),
                            (self.skip, "Skip next", "Skip"), (self.auto, "Automix", "Auto"),
                            (self.mbc, "Comp", "Comp")):
            b.setText(s if self.short else long_)

    def set_playing(self, state: str):
        """state: 'stopped', 'starting' or 'playing'."""
        self.play.setText({"stopped": "PLAY", "starting": "STARTING", "playing": "STOP"}[state])
        self.play.setProperty("state", state)
        self.play.style().unpolish(self.play)
        self.play.style().polish(self.play)


QUEUE_COLS = ["#", "Track", "BPM", "Key", "Time", "Analysis", "Status"]
ROLE_COLORS = {"playing": T.TEXT, "mixing in": T.SIGNAL, "next": T.OK, "played": T.FAINT,
               "skipped": T.FAINT, "error": T.ERROR}


class QueuePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 6)
        lay.setSpacing(6)
        bar = QHBoxLayout()
        bar.setSpacing(2)
        bar.addWidget(section("Queue"))
        bar.addSpacing(10)
        self.summary = QLabel("")
        self.summary.setObjectName("Dim")
        self.summary.setFont(T.font("mono", 11))
        bar.addWidget(self.summary)
        bar.addStretch(1)
        self.add_files = QPushButton("Add files")
        self.add_dir = QPushButton("Add folder")
        self.play_next = QPushButton("Play next")
        self.up = QPushButton("Up")
        self.down = QPushButton("Down")
        self.remove = QPushButton("Remove")
        self.clear = QPushButton("Clear")
        self.clear.setToolTip("Empty the queue. While playing, the upcoming tracks are removed; "
                              "the playing track and the history stay.")
        self.smart = QPushButton("Smart order")
        self.smart.setToolTip("Order the unplayed tracks so they fit together: tempo (preferably "
                              "rising), key (Camelot) and style (breakbeat / four-to-the-floor). "
                              "Click # to go back to the original order.")
        self.restart = QPushButton("Start over")
        self.restart.setToolTip("Reset play status: the next start begins with the first track "
                                "(only when stopped)")
        for i, w in enumerate((self.add_files, self.add_dir, None, self.play_next, self.up, self.down,
                               self.remove, self.clear, None, self.smart, self.restart)):
            if w is None:
                sep = QFrame()
                sep.setFixedSize(1, 16)
                sep.setStyleSheet(f"background: {T.LINE2};")
                bar.addSpacing(6)
                bar.addWidget(sep)
                bar.addSpacing(6)
                continue
            w.setObjectName("Ghost")
            w.setCursor(Qt.PointingHandCursor)
            bar.addWidget(w)
        lay.addLayout(bar)
        self.table = QTableWidget(0, len(QUEUE_COLS))
        self.table.setHorizontalHeaderLabels([c.upper() for c in QUEUE_COLS])
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)   # Ctrl/Shift-click
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setHighlightSections(False)
        hh.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        lay.addWidget(self.table)
        vl = QVBoxLayout(self.table.viewport())
        self.empty_hint = QLabel("Drag tracks, folders or playlists here\n"
                                 "or use Add files / Add folder  (Ctrl+O / Ctrl+D)")
        self.empty_hint.setObjectName("Dim")
        self.empty_hint.setAlignment(Qt.AlignCenter)
        self.empty_hint.setAttribute(Qt.WA_TransparentForMouseEvents)
        vl.addWidget(self.empty_hint)
        hh.setSectionsClickable(True)
        hh.setToolTip("Click a column to sort the play order (unplayed tracks). "
                      "Click again to reverse. # = original order.")
        self.f_mono = T.font("mono", 12)
        self.f_title = T.font("ui", 13, QFont.Medium)
        self.f_label = T.font("label", 11, QFont.DemiBold)
        self._rows = None
        self._seqs = []

    def selected(self) -> int | None:
        rows = self.selected_rows()
        return rows[0] if rows else None

    def selected_rows(self) -> list[int]:
        return sorted(r.row() for r in self.table.selectionModel().selectedRows())

    def select_seqs(self, seqs):
        """Select the rows whose track has one of these seq numbers (rows move
        when the queue changes; the seq number follows the track)."""
        from PySide6.QtCore import QItemSelection, QItemSelectionModel
        sm, model = self.table.selectionModel(), self.table.model()
        sel = QItemSelection()
        for row, q in enumerate(self._seqs):
            if q in seqs:
                sel.select(model.index(row, 0), model.index(row, model.columnCount() - 1))
        sm.select(sel, QItemSelectionModel.ClearAndSelect)

    def fill(self, rows):
        """Update the table. Only changed rows are rewritten, and the column widths
        are measured once at the end: rebuilding all rows with ResizeToContents
        held the GIL for 0.5-0.7 s with 38 tracks, long enough to starve the audio
        (tools/glitch_probe.py)."""
        key = [(r["path"], r["role"], r["analysis"], r["seq"], tuple(r["warn"]), r["corrected"],
                r["bpm"], r["key"], r["duration"]) for r in rows]
        if key == self._rows:
            return
        self.empty_hint.setVisible(not rows)
        old = self._rows or []
        self._rows = key
        keep = {self._seqs[r] for r in self.selected_rows() if r < len(self._seqs)}
        self._seqs = [r["seq"] for r in rows]
        t, hh = self.table, self.table.horizontalHeader()
        t.setUpdatesEnabled(False)
        modes = [hh.sectionResizeMode(c) for c in range(t.columnCount())]
        for c, m in enumerate(modes):
            if m == QHeaderView.ResizeToContents:
                hh.setSectionResizeMode(c, QHeaderView.Fixed)
        try:
            self._fill_rows(rows, key, old)
        finally:
            for c, m in enumerate(modes):
                hh.setSectionResizeMode(c, m)
            t.setUpdatesEnabled(True)
        if keep:
            self.select_seqs(keep)
        total = sum(r["duration"] or 0 for r in rows if r["role"] in ("", "next", "mixing in"))
        self.summary.setText(f"{len(rows)} track{"" if len(rows) == 1 else "s"}  ·  {fmt_time(total)[:-2]} left")

    def _fill_rows(self, rows, key, old):
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            if i < len(old) and old[i] == key[i]:
                continue
            st = r["analysis"]
            if st == "done":
                st = ("⚠ " if r["warn"] else "") + ("corrected" if r["corrected"] else "ok")
            title, artist = split_name(r["name"])
            role = r["role"]
            vals = [str(r["seq"] + 1), f"{title}   ·   {artist}" if artist else title,
                    f"{r['bpm']:.2f}" if r["bpm"] else "",
                    r["key"] or "",
                    fmt_time(r["duration"])[:-2] if r["duration"] else "",
                    st, ("●  " if role in ("playing", "mixing in", "next") else "") + role]
            done = role in ("played", "skipped")
            for c, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setFont(self.f_mono if c in (0, 2, 3, 4) else self.f_label if c in (5, 6) else self.f_title)
                if c in (0, 2, 3, 4):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if c == 6:
                    it.setForeground(T.qc(ROLE_COLORS.get(role, T.DIM)))
                elif c == 5:
                    it.setForeground(T.qc(T.DECK["A"] if r["warn"] else T.ERROR if r["analysis"] == "error"
                                          else T.FAINT))
                elif c == 0:
                    it.setForeground(T.qc(T.FAINT))
                else:
                    it.setForeground(T.qc(T.FAINT if done else T.TEXT if c == 1 else T.DIM))
                if role == "playing" and c == 1:
                    it.setForeground(T.qc(T.TEXT))
                if c == 5 and r["analysis"] == "done":
                    tip = ["Uncertain: " + ", ".join(r["warn"])] if r["warn"] else []
                    if r["corrected"]:
                        tip.append("Has corrections in corrections.json")
                    if r["warn"]:
                        tip.append("Listen, and correct by right-clicking the waveform once the track is loaded.")
                    it.setToolTip("\n".join(tip) or "Analysis done")
                self.table.setItem(i, c, it)


class LogPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("Panel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 8)
        lay.setSpacing(6)
        lay.addWidget(section("Log"))
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(1000)
        lay.addWidget(self.view)


# ======================================================================= window
class Bridge(QObject):
    log = Signal(str)
    started = Signal()
    failed = Signal(str)
    error = Signal(str)          # unexpected error (traceback), from any thread


class MainWindow(QMainWindow):
    def __init__(self, paths=(), silent=False):
        super().__init__()
        self.setWindowTitle("AutoDJ")
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.silent = silent
        self.s = Shared()
        self.bridge = Bridge()
        self.bridge.log.connect(self._append_log)
        self.bridge.started.connect(self._on_started)
        self.bridge.failed.connect(self._on_failed)
        self.bridge.error.connect(self._show_error)
        self._error_box = None
        self.audio_device = None              # output name; None = the system default
        self.starting = False
        self._wave_jobs: dict = {}
        from concurrent.futures import ProcessPoolExecutor
        self.wave_pool = ProcessPoolExecutor(max_workers=1)
        self.editors = {}                     # path -> TrackEditor

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 4, 10, 10)
        root.setSpacing(8)
        self.decks = {k: DeckPanel(self.s, k) for k in ("A", "B")}
        self.center = CenterPanel()
        self.queue = QueuePanel()
        self.log_panel = LogPanel()
        self.logview = self.log_panel.view
        root.addWidget(self.decks["A"], 3)
        root.addWidget(self.center)
        root.addWidget(self.decks["B"], 3)
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self.queue)
        split.addWidget(self.log_panel)
        split.setSizes([1000, 460])
        root.addWidget(split, 3)
        self.root, self.split = root, split
        self.layout_mode = "full"
        self._build_menus()

        c = self.center
        c.play.clicked.connect(self.toggle_play)
        c.mix_now.clicked.connect(lambda: self.key("m"))
        c.extend.clicked.connect(lambda: self.key("f"))
        c.skip.clicked.connect(lambda: self.key("s"))
        c.auto.clicked.connect(lambda: self.key("p"))
        c.mbc.clicked.connect(lambda: self.key("c"))
        q = self.queue
        q.add_files.clicked.connect(self.add_files_dialog)
        q.add_dir.clicked.connect(self.add_dir_dialog)
        q.play_next.clicked.connect(self.play_next)
        q.up.clicked.connect(lambda: self.move_sel(-1))
        q.down.clicked.connect(lambda: self.move_sel(+1))
        q.remove.clicked.connect(self.remove_sel)
        q.clear.clicked.connect(self.clear_queue)
        q.restart.clicked.connect(self.restart_queue)
        q.smart.clicked.connect(self.smart_sort)
        q.table.horizontalHeader().sectionClicked.connect(self.sort_by)
        q.table.setContextMenuPolicy(Qt.CustomContextMenu)
        q.table.customContextMenuRequested.connect(self.queue_menu)
        self._sort = (None, False)
        for k, fn in (("M", lambda: self.key("m")), ("F", lambda: self.key("f")),
                      ("S", lambda: self.key("s")), ("P", lambda: self.key("p")),
                      ("C", lambda: self.key("c"))):
            sc = QShortcut(QKeySequence(k), self)
            sc.setContext(Qt.ApplicationShortcut)
            sc.activated.connect(fn)
        # hidden test function: jump to one phrase before the next transition
        sc = QShortcut(QKeySequence("Ctrl+J"), self)
        sc.setContext(Qt.ApplicationShortcut)
        sc.activated.connect(lambda: self.key("j"))

        self.s.mark_menu = self.mark_menu
        self._saved = None
        st = {} if silent else load_state()     # silent tests do not touch the queue
        self.act_log.setChecked(st.get("show_log", True))
        if st.get("keylock") in ("finer", "faster", "off"):
            self.center.keylock.setCurrentText(st["keylock"])
        self.center.mbc.setChecked(bool(st.get("mbc")))
        if st.get("palette"):
            self.set_palette(st["palette"])
        self.audio_device = st.get("device") or None
        if st.get("geometry"):
            from PySide6.QtCore import QByteArray
            self.restoreGeometry(QByteArray.fromBase64(st["geometry"].encode()))
        if paths or not st.get("paths"):
            self.new_director(list(paths))
        else:
            self.restore_queue(st)
        layout = {"kompakt": "compact"}.get(st.get("layout"), st.get("layout", "full"))
        self.set_layout(layout)
        self.center.set_playing("stopped")
        T.dark_title_bar(self)

        self.frame_timer = QTimer(self)
        self.frame_timer.setTimerType(Qt.PreciseTimer)    # 15.6 ms steps otherwise on Windows
        self.frame_timer.timeout.connect(self.frame)
        self.frame_timer.start(16)
        self.tick_timer = QTimer(self)
        self.tick_timer.timeout.connect(self.tick)
        self.tick_timer.start(100)

    # ------------------------------------------------------------ director
    def new_director(self, paths, keep_from=None):
        old = self.s.dj
        mbc = bool(old and old.mx.mbc is not None) or self.center.mbc.isChecked()
        dj = Director(paths, keylock=self.center.keylock.currentText(), mbc=mbc,
                      log=self.bridge.log.emit)
        if keep_from is not None:
            dj.cur_idx = keep_from - 1
            dj.next_idx = keep_from
        if old is not None and len(old.paths) == len(paths):
            dj.seq, dj._seq_next = list(old.seq), old._seq_next
        self.s.dj = dj
        if old is not None:
            old.shutdown()

    def log(self, msg):
        self.bridge.log.emit(msg)

    # ------------------------------------------------------------ menus and layout
    LAYOUTS = {"minimal": "Minimal — focus on the queue", "compact": "Compact — the essentials",
               "full": "Full — everything, sized to the screen"}

    def _build_menus(self):
        from PySide6.QtGui import QActionGroup
        mb = self.menuBar()
        m = mb.addMenu("File")
        for text, key, fn in (("Add files…", "Ctrl+O", self.add_files_dialog),
                              ("Add folder…", "Ctrl+D", self.add_dir_dialog),
                              (None, None, None),
                              ("Open playlist…", "Ctrl+Shift+O", self.open_playlist),
                              ("Append playlist…", None, lambda: self.open_playlist(append=True)),
                              ("Save playlist…", "Ctrl+S", self.save_playlist),
                              (None, None, None),
                              ("Quit", "Ctrl+Q", self.close)):
            if text is None:
                m.addSeparator()
                continue
            a = m.addAction(text)
            if key:
                a.setShortcut(QKeySequence(key))
            a.triggered.connect(fn)
        m = mb.addMenu("Queue")
        m.addAction("Smart order").triggered.connect(self.smart_sort)
        m.addAction("Original order (#)").triggered.connect(lambda: self.sort_by(0))
        m.addSeparator()
        m.addAction("Start over from the first track").triggered.connect(self.restart_queue)
        m.addAction("Clear queue").triggered.connect(self.clear_queue)
        m = mb.addMenu("View")
        grp = QActionGroup(self)
        self.layout_actions = {}
        for i, (k, text) in enumerate(self.LAYOUTS.items()):
            a = m.addAction(text)
            a.setCheckable(True)
            a.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            a.triggered.connect(lambda _=False, k=k: self.set_layout(k))
            grp.addAction(a)
            self.layout_actions[k] = a
        m.addSeparator()
        self.act_full = m.addAction("Full screen")
        self.act_full.setCheckable(True)
        self.act_full.setShortcut(QKeySequence("F11"))
        self.act_full.triggered.connect(self.toggle_fullscreen)
        self.act_log = m.addAction("Show log")
        self.act_log.setCheckable(True)
        self.act_log.setChecked(True)
        self.act_log.setShortcut(QKeySequence("Ctrl+L"))
        self.act_log.triggered.connect(lambda: self.set_layout(self.layout_mode))
        m.addSeparator()
        sub = m.addMenu("Waveform colours")
        grp = QActionGroup(self)
        self.palette_actions = {}
        for k, pal in WF.PALETTES.items():
            a = sub.addAction(pal["name"])
            a.setCheckable(True)
            a.setChecked(k == WF.PALETTE)
            a.triggered.connect(lambda _=False, k=k: self.set_palette(k))
            grp.addAction(a)
            self.palette_actions[k] = a
        m = mb.addMenu("Audio")
        self.output_menu = m.addMenu("Output")
        self.output_menu.aboutToShow.connect(self._fill_output_menu)
        m = mb.addMenu("Help")
        m.addAction("About AutoDJ").triggered.connect(self.show_about)
        m.addAction("Third-party licences").triggered.connect(self.show_licences)
        m.addSeparator()
        m.addAction("Open log folder").triggered.connect(self.open_log_folder)

    def set_palette(self, name: str):
        if not WF.set_palette(name):
            return
        self.palette_actions[name].setChecked(True)
        for w in self.findChildren(QWidget):
            w.update()
        for ed in self.editors.values():
            ed.view.update()

    def set_layout(self, mode: str):
        if mode not in self.LAYOUTS:
            mode = "full"
        self.layout_mode = mode
        self.layout_actions[mode].setChecked(True)
        h = self.height()
        for d in self.decks.values():
            d.set_mode(mode, h)
        self.center.set_mode(mode)
        self.log_panel.setVisible(self.act_log.isChecked())
        deck_stretch, queue_stretch = {"minimal": (0, 1), "compact": (2, 3), "full": (4, 3)}[mode]
        for i, st in ((0, deck_stretch), (2, deck_stretch), (3, queue_stretch)):
            self.root.setStretch(i, st)
        self.root.setStretch(1, 0)

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()
        self.act_full.setChecked(self.isFullScreen())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if getattr(self, "layout_mode", None) == "full" and abs(ev.size().height() - ev.oldSize().height()) > 20:
            for d in self.decks.values():
                d.set_mode("full", self.height())

    # ------------------------------------------------------------ playlists
    def open_playlist(self, append=False):
        from ..playlist import read_m3u
        f, _ = QFileDialog.getOpenFileName(self, "Append playlist" if append else "Open playlist",
                                           str(PLAYLIST_DIR), "Playlists (*.m3u8 *.m3u)")
        if not f:
            return
        try:
            found, missing = read_m3u(f)
        except OSError as e:
            self.log(f"! could not read {f}: {e!r}")
            return
        for m in missing[:10]:
            self.log(f"  missing: {m}")
        if len(missing) > 10:
            self.log(f"  … and {len(missing) - 10} more missing")
        name = Path(f).stem
        miss = f", {len(missing)} missing" if missing else ""
        if not append and not self.s.player and not self.starting:
            self.new_director(found)
            self.log(f"Opened {name}: {len(found)} track{"" if len(found) == 1 else "s"}{miss}")
        else:
            if not append:
                self.log("  playing: the playlist is added at the end of the queue")
            if found and self.s.dj.add(found):
                self.log(f"Added {name}: {len(found)} track{"" if len(found) == 1 else "s"}{miss}")

    def save_playlist(self):
        from ..playlist import write_m3u
        PLAYLIST_DIR.mkdir(parents=True, exist_ok=True)
        f, _ = QFileDialog.getSaveFileName(self, "Save playlist", str(PLAYLIST_DIR / "queue.m3u8"),
                                           "Playlist (*.m3u8);;Playlist, older format (*.m3u)")
        if not f:
            return
        dj = self.s.dj
        durs = {r["path"]: r["duration"] for r in dj.queue_info()}
        try:
            write_m3u(f, list(dj.paths), durs)
            self.log(f"Saved {Path(f).name}: {len(dj.paths)} track{"" if len(dj.paths) == 1 else "s"}")
        except OSError as e:
            self.log(f"! could not save: {e!r}")

    # ------------------------------------------------------------ memory
    def resume_index(self) -> int:
        """Where the next start begins: the first track that has not been played."""
        dj = self.s.dj
        nxt = dj.next_idx if dj.cur_idx >= 0 else 0
        if dj.plan:
            nxt = dj.plan[0] + 1
        return nxt

    def restore_queue(self, st):
        import os
        paths, seq, resume = [], [], 0
        for i, p in enumerate(st["paths"]):
            if os.path.exists(p):
                if i < st.get("resume", 0):
                    resume += 1
                paths.append(p)
                seq.append(st["seq"][i] if i < len(st.get("seq", [])) else i)
            else:
                self.log(f"  no longer found: {p}")
        self.new_director(paths, keep_from=resume if resume < len(paths) else 0)
        if len(seq) == len(paths):
            self.s.dj.seq, self.s.dj._seq_next = seq, max(seq, default=-1) + 1
        if paths:
            self.log(f"Queue from last time: {len(paths)} track{"" if len(paths) == 1 else "s"}"
                     + (f", continuing from no. {resume + 1}" if 0 < resume < len(paths) else ""))

    def save_state(self, force=False):
        dj = self.s.dj
        if dj is None or self.silent:
            return
        data = {"version": 1, "paths": list(dj.paths), "seq": list(dj.seq),
                "resume": self.resume_index(),
                "keylock": self.center.keylock.currentText(),
                "mbc": dj.mx.mbc is not None,
                "palette": WF.PALETTE,
                "device": self.audio_device,
                "layout": self.layout_mode,
                "show_log": self.act_log.isChecked(),
                "geometry": bytes(self.saveGeometry().toBase64()).decode()}
        if data == self._saved and not force:
            return
        try:
            save_state(data)
            self._saved = data
        except OSError as e:
            self.log(f"! could not save the queue: {e!r}")

    # ------------------------------------------------------------ corrections
    def mark_menu(self, deck, tr, t, pos, fine):
        """Right-click menu on a waveform: correct the track at time t."""
        a = tr.analysis or {}
        tb = track_beat_of_time(tr, t)
        beat = round(tb)
        bar = round((tb - tr.downbeat_beat) / 4)
        t_beat = max(0.0, float(tr.beat_to_sample(beat)) / tr.sr)
        t_bar = max(0.0, float(tr.beat_to_sample(tr.bar_beat(bar))) / tr.sr)
        L = int(a.get("phrase_bars", 4))
        ft = corrections.fmt_time
        menu = QMenu(self)
        head = menu.addAction(f"{Path(tr.path).stem}  —  {ft(t)}")
        head.setEnabled(False)
        menu.addSeparator()
        acts = {}
        edit = menu.addAction("Open in editor …")
        menu.addSeparator()
        acts[menu.addAction(f"Downbeat here — this beat is the one   ({ft(t_beat)})")] = {"downbeat": ft(t_beat)}
        if fine:
            acts[menu.addAction(f"Beat here — move the whole beat grid in time   ({ft(t)})")] = {
                "beat_at": ft(t), "beat_at_snap": True, "beat_shift": None}
        bar_s = float(a.get("bar_seconds") or 4 * tr.beat_period)
        acts[menu.addAction(f"Phrase starts here   (bar {bar + 1}, {L}-bar phrases)")] = {
            "phrase_starts": corrections.with_phrase_start(
                corrections.for_file(tr.path).get("phrase_starts"), t_bar, (L - 0.5) * bar_s),
            "phrase_offset_bars": None}
        menu.addSeparator()
        for field, label in MARK_FIELDS.items():
            acts[menu.addAction(f"{label}{' starts' if label in ('Main', 'Outro') else ''} here   ({ft(t_bar)})")] = {field: ft(t_bar)}
        acts[menu.addAction(f"Fade-out starts here   ({ft(t_bar)})")] = {"fade_start": ft(t_bar)}
        if (a.get("markers") or {}).get("fade_start"):
            acts[menu.addAction("No fade-out — remove FADE")] = {"fade_start": "none"}
        menu.addSeparator()
        self._tempo_menu(menu, float(a.get("bpm") or tr.bpm), acts)
        corr = {k: v for k, v in corrections.for_file(tr.path).items() if k != "note"}
        if corr:
            menu.addSeparator()
            sub = menu.addMenu("Remove correction")
            for k, v in corr.items():
                fields = {k: None}
                if k == "beat_at":
                    fields["beat_at_snap"] = None
                elif k == "beat_at_snap":
                    continue
                acts[sub.addAction(f"{CORR_LABELS.get(k, k)}   ({v})")] = fields
            sub.addSeparator()
            acts[sub.addAction("All for this track")] = {k: None for k in corr} | {"note": None}
        chosen = self._exec_menu(menu, pos)
        if chosen is edit:
            self.open_editor(tr.path)
        elif chosen in acts:
            self.apply_correction(tr.path, acts[chosen])

    @staticmethod
    def _tempo_menu(menu, bpm, acts):
        """Submenu for a wrong tempo: the usual mix-ups (octave and 3:2)."""
        tempo = menu.addMenu(f"Tempo is wrong   ({bpm:.1f} BPM)")
        opts = [(bpm * n / d, n, d) for n, d in ((1, 2), (2, 3), (3, 4), (4, 3), (3, 2), (2, 1))]
        for _, num, den in sorted(o for o in opts if 60 <= o[0] <= 200):
            ratio = f"×{num}/{den}" if den > 1 else f"×{num}"
            act = tempo.addAction(f"{bpm * num / den:.1f} BPM   ({ratio})")
            # the phase shift and phrase start count in the old grid and are removed;
            # corrections set as times still apply
            acts[act] = {"bpm": round(bpm * num / den, 2), "phrase_offset_bars": None,
                         "beat_shift": None}

    def queue_menu(self, pos):
        """Right-click menu on a queue row."""
        q, dj = self.queue, self.s.dj
        i = q.table.indexAt(pos).row()
        if i < 0 or i >= len(dj.paths):
            return
        if i not in q.selected_rows():
            q.table.selectRow(i)
        if len(q.selected_rows()) > 1:
            return self._queue_menu_many(q.table.viewport().mapToGlobal(pos))
        path = dj.paths[i]
        role = dj.queue_info()[i]["role"]
        st, a = dj.analysis_state(path)
        menu = QMenu(self)
        head = menu.addAction(Path(path).stem)
        head.setEnabled(False)
        menu.addSeparator()
        cmds, corr_acts = {}, {}
        cmds[menu.addAction("Open in editor …")] = lambda: self.open_editor(path)
        menu.addSeparator()
        if role in ("played", "skipped", "error"):
            cmds[menu.addAction("Play again next")] = lambda: dj.requeue(i, next_up=True)
            cmds[menu.addAction("Mark as unplayed (back to the end of the queue)")] = \
                lambda: dj.requeue(i)
        elif role in ("", "next", "mixing in"):
            if role == "":
                cmds[menu.addAction("Play next")] = lambda: dj.move(i, dj.next_idx)
            cmds[menu.addAction("Mark as played (skip it)")] = lambda: dj.mark_played(i)
            cmds[menu.addAction("Remove from queue")] = lambda: dj.remove(i)
        if a:
            menu.addSeparator()
            self._tempo_menu(menu, float(a["bpm"]), corr_acts)
            corr = {k: v for k, v in corrections.for_file(path).items() if k != "note"}
            if corr:
                corr_acts[menu.addAction("Remove all corrections")] = \
                    {k: None for k in corr} | {"note": None}
        menu.addSeparator()
        cmds[menu.addAction("Re-analyse")] = lambda: self.reanalyse([path])
        cmds[menu.addAction("Show in folder")] = lambda: self._show_in_folder(path)
        if not self.s.player and not self.starting and dj.cur_idx >= 0:
            menu.addSeparator()
            cmds[menu.addAction("Reset play status for all tracks …")] = self.restart_queue
        chosen = self._exec_menu(menu, q.table.viewport().mapToGlobal(pos))
        if chosen in corr_acts:
            self.apply_correction(path, corr_acts[chosen])
        elif chosen in cmds:
            if cmds[chosen]() is False:
                self._refused()

    def _queue_menu_many(self, gpos):
        """Right-click menu for several selected queue rows."""
        q, dj = self.queue, self.s.dj
        info = dj.queue_info()
        rows = [r for r in q.selected_rows() if r < len(info)]
        seqs = [info[r]["seq"] for r in rows]
        history = [s_ for r, s_ in zip(rows, seqs) if info[r]["role"] in ("played", "skipped", "error")]
        upcoming = [s_ for r, s_ in zip(rows, seqs) if info[r]["role"] in ("", "next", "mixing in")]
        menu = QMenu(self)
        head = menu.addAction(f"{len(rows)} tracks selected")
        head.setEnabled(False)
        menu.addSeparator()
        cmds = {}
        if history:
            cmds[menu.addAction(f"Mark {len(history)} as unplayed (back to the end of the queue)")] = \
                lambda: self._for_seqs(history, dj.requeue)
        if upcoming:
            cmds[menu.addAction(f"Mark {len(upcoming)} as played (skip them)")] = \
                lambda: self._for_seqs(upcoming, dj.mark_played)
            cmds[menu.addAction(f"Remove {len(upcoming)} from the queue")] = \
                lambda: self._for_seqs(upcoming, dj.remove)
        paths = [info[r]["path"] for r in rows]
        menu.addSeparator()
        reanalyse = menu.addAction(f"Re-analyse {len(rows)} tracks")
        chosen = self._exec_menu(menu, gpos)
        if chosen is reanalyse:
            self.reanalyse(paths)
        elif chosen in cmds:
            n, want = cmds[chosen]()
            if n < want:
                self.log(f"  {want - n} of the tracks could not be changed (playing or already mixing in)")

    def reanalyse(self, paths):
        """Analyse tracks again from scratch (the cache is ignored). The tracks
        are updated as the results come in, like after a correction."""
        dj = self.s.dj
        for p in dict.fromkeys(paths):
            dj.reanalyze(p, force=True)
        n = len(set(paths))
        self.log(f"Re-analysing {n} track{'' if n == 1 else 's'} …")

    def _for_seqs(self, seqs, fn):
        """Apply fn(index) to the tracks with these seq numbers, in queue order.
        Returns (done, asked)."""
        dj, n = self.s.dj, 0
        for s_ in seqs:
            if s_ in dj.seq and fn(dj.seq.index(s_)):
                n += 1
        return n, len(seqs)

    def open_editor(self, path):
        """One editor window per track; opening it again brings it forward."""
        ed = self.editors.get(path)
        if ed is None:
            from .editor import TrackEditor
            ed = self.editors[path] = TrackEditor(self, path)
            T.dark_title_bar(ed)
            if self.s.dj is not None:
                self.s.dj.prepare(path)      # makes the first correction quick
        ed.show()
        ed.raise_()
        ed.activateWindow()

    @staticmethod
    def _show_in_folder(path):
        import subprocess
        subprocess.Popen(["explorer", "/select,", str(Path(path))])

    @staticmethod
    def _exec_menu(menu, pos):
        return menu.exec(pos)

    def apply_correction(self, path, fields):
        dj = self.s.dj
        note = None if all(v is None for v in fields.values()) else \
            "set in app " + time.strftime("%Y-%m-%d")
        try:
            corrections.update(path, fields, note=note)
        except Exception as e:  # noqa: BLE001
            self.log(f"! could not save the correction: {e!r}")
            return
        what = ", ".join(f"{CORR_LABELS.get(k, k)} {'removed' if v is None else v}"
                         for k, v in fields.items() if k not in ("beat_at_snap", "note")
                         and not (k in ("beat_shift", "phrase_offset_bars") and v is None
                                  and any(x is not None for x in fields.values())))
        self.log(f"✎ {Path(path).stem}: {what} — re-analysing …")
        self._preview_markers(path, fields)
        dj.reanalyze(path)

    def _preview_markers(self, path, fields):
        """Show moved markers (and a removed fade) at once on the loaded tracks;
        the re-analysis replaces them a few seconds later."""
        names = [k for k in fields if k in MARK_FIELDS or k == "fade_start"]
        dj = self.s.dj
        if not names or dj is None:
            return
        tracks = [d.track for d in dj.mx.decks.values() if d.track is not None]
        if dj.next_track:
            tracks.append(dj.next_track[1])
        for tr in tracks:
            a = tr.analysis
            if tr.path != path or not a:
                continue
            mk = dict(a.get("markers") or {})
            starts = np.asarray(a["bars"]["start"], float)
            is_phrase = phrase_test(tr)
            for k in names:
                v = fields[k]
                if k == "fade_start" and v == "none":
                    mk["fade_start"] = None
                elif v is not None:              # a removal waits for the analysis
                    bar = int(np.argmin(np.abs(starts - corrections.parse_time(v))))
                    mk[k] = {"bar": bar, "time": round(float(starts[bar]), 3),
                             "phrase_start": is_phrase(bar), "manual": True, "pending": True}
            tr.analysis = {**a, "markers": mk}   # a new dict: the shared analysis is not changed

    def _append_log(self, msg):
        self.logview.appendPlainText(time.strftime("%H:%M:%S  ") + msg.strip("\r"))
        applog.info(msg)

    # ------------------------------------------------------------ errors and help
    def _show_error(self, text):
        """An unexpected error: one dialog at a time (later ones only go to the log)."""
        from PySide6.QtWidgets import QMessageBox
        if self._error_box is not None and self._error_box.isVisible():
            return
        if getattr(self, "_closing", False):  # a dialog now would keep the app alive
            return
        box = QMessageBox(QMessageBox.Warning, "AutoDJ", "Something went wrong.", parent=self)
        box.setInformativeText("AutoDJ keeps running, but if things behave oddly, save the "
                               "playlist and restart. The details are in the log file.")
        box.setDetailedText(text)
        copy = box.addButton("Copy details", QMessageBox.ActionRole)
        folder = box.addButton("Open log folder", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Close)
        for b in (copy, folder):           # these do not close the box
            b.clicked.disconnect()
        copy.clicked.connect(lambda: QApplication.clipboard().setText(applog.report_header() + text))
        folder.clicked.connect(self.open_log_folder)
        self._error_box = box
        box.open()

    def open_log_folder(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.LOG_FILE.parent)))

    def show_licences(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        f = paths.RESOURCE_ROOT / "THIRD_PARTY_NOTICES.txt"
        if f.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(f)))
        else:
            self.log(f"! {f.name} was not found")

    def show_about(self):
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.about(self, "About AutoDJ", (
            f"<p style='font-size:15px'><b>AutoDJ</b> {__version__}</p>"
            "<p>An automatic DJ for electronic music: beat-matched bass swaps "
            "on phrase boundaries.</p>"
            "<p>Copyright \u00a9 2026 The Cactus Man.<br>"
            "Free software under the GNU General Public License, version 3 or later. "
            "It comes with no warranty.</p>"
            f"<p>Source code: <a href='{SOURCE_URL}'>{SOURCE_URL}</a></p>"
            "<p>Built on Qt (PySide6), Rubber Band, FFmpeg, libsndfile, soxr, "
            "PortAudio, NumPy and SciPy. See Help \u2192 Third-party licences.</p>"))

    # ------------------------------------------------------------ audio output
    def _fill_output_menu(self):
        from PySide6.QtGui import QActionGroup
        from ..live import output_devices
        m = self.output_menu
        m.clear()
        grp = QActionGroup(m)
        try:
            names = output_devices()
        except Exception as e:  # noqa: BLE001
            names = []
            self.log(f"! could not list the sound outputs: {e}")
        for name in [None] + names:
            a = m.addAction("System default" if name is None else name)
            a.setCheckable(True)
            a.setChecked(name == self.audio_device)
            a.triggered.connect(lambda _=False, n=name: self.set_output(n))
            grp.addAction(a)
        if self.audio_device and self.audio_device not in names:
            a = m.addAction(f"{self.audio_device}  (not connected)")
            a.setEnabled(False)

    def set_output(self, name):
        if name == self.audio_device:
            return
        self.audio_device = name
        self.save_state()
        where = name or "the system default"
        if self.s.player:
            self.log(f"Output: {where} — applies the next time playback starts")
        else:
            self.log(f"Output: {where}")

    def key(self, k):
        dj = self.s.dj
        if dj is None:
            return
        if k == "c":
            dj.key("c")
            self.center.mbc.setChecked(dj.mx.mbc is not None)
            return
        if not self.s.player:
            self.log("  (not playing)")
            self.center.auto.setChecked(dj.auto)
            return
        dj.key(k)
        self.center.auto.setChecked(dj.auto)

    def toggle_play(self):
        if self.starting:
            return
        if self.s.player:
            if self._confirm("Stop playback?"):
                self.stop()
        else:
            self.start()

    def _confirm(self, text):
        from PySide6.QtWidgets import QMessageBox
        r = QMessageBox.question(self, "AutoDJ", text, QMessageBox.Yes | QMessageBox.No,
                                 QMessageBox.No)
        return r == QMessageBox.Yes

    def start(self):
        dj = self.s.dj
        if dj.next_idx >= len(dj.paths):
            self.log("The queue is empty: add tracks (drag in files, folders or playlists).")
            return
        for ed in self.editors.values():
            ed.stop()
        self.starting = True
        self.center.set_playing("starting")
        self.center.keylock.setEnabled(False)
        self.log("Starting: waiting for analysis and decoding of the first track …")

        def run():
            try:
                dj.start_first()
                pl = LivePlayer(dj, silent=self.silent, device=self.audio_device)
                pl.stop_when_done = False
                pl.start()
                self.s.player = pl
                self.bridge.log.emit(f"Output: {pl.device_name}")
                self.bridge.started.emit()
            except AudioDeviceError as e:
                dj.undo_start()
                self.bridge.failed.emit("audio:" + str(e))
            except BaseException as e:  # noqa: BLE001 (SystemExit from start_first)
                self.bridge.failed.emit(repr(e))
        threading.Thread(target=run, daemon=True).start()

    def _on_started(self):
        self.starting = False
        self.center.set_playing("playing")

    def _on_failed(self, msg):
        self.starting = False
        self.center.set_playing("stopped")
        self.center.keylock.setEnabled(True)
        if msg.startswith("audio:"):
            msg = msg[6:]
            if not self.silent:
                from PySide6.QtWidgets import QMessageBox
                QMessageBox.warning(self, "AutoDJ", msg)
        self.log(f"! could not start: {msg}")

    def stop(self):
        pl, dj = self.s.player, self.s.dj
        self.s.player = None
        pl.stop()
        st = pl.stats
        self.log(f"Stopped. Buffer empty {st['empty']} times, dropouts {st['under']}, "
                 f"worst block {st['worst'] * 1000:.0f} ms.")
        nxt = self.resume_index()
        self.new_director(list(dj.paths), keep_from=nxt)
        self.center.set_playing("stopped")
        self.center.keylock.setEnabled(True)

    # ------------------------------------------------------------ queue
    def add_paths(self, paths):
        dj = self.s.dj
        from ..playlist import PLAYLIST_EXT
        paths = [p for p in paths if Path(p).is_dir()
                 or Path(p).suffix.lower() in AUDIO_EXT | PLAYLIST_EXT]
        if paths and dj.add(paths):
            self.log(f"Added {len(paths)} items" if len(paths) > 1 else f"Added {Path(paths[0]).name}")

    def add_files_dialog(self):
        exts = " ".join(f"*{e}" for e in sorted(AUDIO_EXT))
        files, _ = QFileDialog.getOpenFileNames(self, "Add tracks", "", f"Audio ({exts})")
        self.add_paths(files)

    def add_dir_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Add folder")
        if d:
            self.add_paths([d])

    def _refused(self):
        self.log("  not possible: the track has already played or is on its way in")

    def play_next(self):
        i, dj = self.queue.selected(), self.s.dj
        if i is None:
            return
        if not dj.move(i, dj.next_idx):
            self._refused()

    def move_sel(self, delta):
        i, dj = self.queue.selected(), self.s.dj
        if i is None:
            return
        j = i + delta
        if dj.move(i, j):
            self.queue.table.selectRow(j)
        else:
            self._refused()

    SORT_KEYS = {0: None, 1: "name", 2: "bpm", 3: "key", 4: "duration"}

    def sort_by(self, col):
        if col not in self.SORT_KEYS:
            return
        key = self.SORT_KEYS[col]
        reverse = self._sort == (key, False) and key is not None
        if self.s.dj.sort(key, reverse):
            self._sort = (key, reverse)
            what = {None: "original order", "name": "name", "bpm": "BPM",
                    "key": "key", "duration": "length"}[key]
            self.log(f"  queue sorted by {what}{' (reversed)' if reverse else ''}")

    def smart_sort(self):
        if self.s.dj.sort("smart"):
            self._sort = ("smart", False)
        else:
            self._refused()

    def restart_queue(self):
        if self.s.player or self.starting:
            self.log("  start over: stop playback first")
            return
        dj = self.s.dj
        if self._confirm("Reset play status? The next start begins with the first track in the list."):
            paths, seq, nxt = list(dj.paths), list(dj.seq), dj._seq_next
            self.new_director(paths)
            self.s.dj.seq, self.s.dj._seq_next = seq, nxt
            self.log("  play status reset")

    def clear_queue(self):
        dj = self.s.dj
        if self.s.player or self.starting:
            n = len(dj.paths) - dj.next_idx
            if n <= 0:
                self.log("  clear: no upcoming tracks")
                return
            if not self._confirm(f"Remove the {n} upcoming track{'' if n == 1 else 's'}? "
                                 "The playing track stays."):
                return
            removed = sum(bool(dj.remove(i)) for i in range(len(dj.paths) - 1, dj.next_idx - 1, -1))
            kept = n - removed
            self.log(f"  cleared {removed} upcoming track{'' if removed == 1 else 's'}"
                     + (" (the one mixing in stays)" if kept else ""))
            return
        if not dj.paths:
            return
        n = len(dj.paths)
        if self._confirm(f"Remove all {n} track{'' if n == 1 else 's'} from the queue?"):
            self.new_director([])
            self._sort = (None, False)
            self.save_state()
            self.log("  queue cleared")

    def remove_sel(self):
        dj, info = self.s.dj, self.s.dj.queue_info()
        seqs = [info[r]["seq"] for r in self.queue.selected_rows() if r < len(info)]
        if seqs and self._for_seqs(seqs, dj.remove)[0] < len(seqs):
            self._refused()

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        self.add_paths([u.toLocalFile() for u in ev.mimeData().urls()])

    # ------------------------------------------------------------ timers
    def tick(self):
        dj, pl = self.s.dj, self.s.player
        if pl is not None:
            dj.tick()
            if pl.stats["err"]:
                self.log(f"! ERROR in rendering: {pl.stats['err']!r}")
                pl.stats["err"] = None
        elif dj.reanalysis:
            dj._apply_reanalysis()
        rows = dj.queue_info()
        if pl is None:                              # stopped: nothing is playing
            for r in rows:
                if r["role"] == "playing":
                    r["role"] = "played"
        self.queue.fill(rows)
        self._tick_n = getattr(self, "_tick_n", 0) + 1
        if self._tick_n % 50 == 0:                 # every 5 seconds, only if something changed
            self.save_state()
        # waveforms for the tracks on the decks and the next loaded one (own process)
        tracks = [d.track for d in dj.mx.decks.values() if d.track is not None]
        if dj.next_track:
            tracks.append(dj.next_track[1])
        for tr in tracks:
            if tr.path not in self.s.waves and tr.path not in self._wave_jobs:
                self._wave_jobs[tr.path] = self.wave_pool.submit(wave_job, tr.path)
        for path, f in list(self._wave_jobs.items()):
            if f.done():
                del self._wave_jobs[path]
                try:
                    self.s.waves[path] = Wave(*f.result())
                except Exception as e:  # noqa: BLE001
                    self.log(f"! waveform: {e!r}")
        live = {t.path for t in tracks}
        for k in list(self.s.waves):
            if k not in live:
                del self.s.waves[k]

    def frame(self):
        dj, pl = self.s.dj, self.s.player
        if pl is not None:
            self.s.heard = pl.heard_beat()
        self._frame_n = getattr(self, "_frame_n", 0) + 1
        text = self._frame_n % 3 == 0
        for d in self.decks.values():
            d.refresh(text)
        if not text:
            return
        c = self.center
        c.bpm.setText(f"{span('master', 'label', T.FAINT, 11, 600)}&nbsp;&nbsp;"
                      f"{span(f'{dj.mx.clock.bpm:.2f}', 'mono', T.TEXT, 22, 500)}")
        plan = self.s.plan()
        label, value, color = "", "", T.SIGNAL
        if pl is None:
            label = "stopped" if dj.next_idx < len(dj.paths) else "queue empty"
        elif plan is not None:
            n = (plan.swap_beat - self.s.heard) / 4
            what = {"swap": "bass swap", "cut": "cut", "start": "start"}.get(plan.kind, plan.kind)
            if n > 0:
                label, value = f"{what} in", f"{n:.1f} bars"
            else:
                left = (plan.a_stop_beat - self.s.heard) / 4
                label, value, color = f"{what} done · out in", f"{max(0, left):.1f} bars", T.DIM
        elif dj.next_track:
            label = "next loaded" + ("" if dj.auto else " · automix off")
        elif dj.loading is not None:
            label = "loading next …"
        else:
            label = "queue ended" if dj.next_idx >= len(dj.paths) else ""
        c.countdown.setText(span(label, "label", T.DIM, 12, 600)
                            + (f"&nbsp;&nbsp;{span(value, 'mono', color, 22, 500)}" if value else ""))
        if dj.mx.mbc is not None:
            c.gr.setText("GR " + " / ".join(f"{g:.1f}" for g in dj.mbc.gr_db))
        else:
            c.gr.setText("")
        if self.layout_mode != "minimal":
            c.next_info.setText(self.next_text())

    def next_text(self) -> str:
        """'Next: track — BPM, key, how it fits' for the line under the buttons."""
        from .. import order
        dj = self.s.dj
        idx = dj.plan[0] if dj.plan else (dj.next_track[0] if dj.next_track else dj.next_idx)
        lab = span("next", "label", T.FAINT, 11, 600) + "&nbsp;&nbsp;&nbsp;"
        if idx is None or idx >= len(dj.paths):
            return lab + span("—", "ui", T.FAINT)
        st, a = dj.analysis_state(dj.paths[idx])
        title, artist = split_name(Path(dj.paths[idx]).stem)
        name = span(title, "ui", T.TEXT, 13, 500) + (span(f"&nbsp;&nbsp;{artist}", "ui", T.DIM, 13) if artist else "")
        if a is None:
            return lab + name + "&nbsp;&nbsp;" + span(st, "label", T.FAINT, 11)
        sep = span("&nbsp;&nbsp;·&nbsp;&nbsp;", "ui", T.FAINT)
        txt = lab + name + sep + span(f"{a['bpm']:.2f}", "mono", T.DIM, 12) + "&nbsp;" + \
            span("bpm", "label", T.FAINT, 10) + "&nbsp;&nbsp;" + \
            span((a.get("key") or {}).get("camelot", ""), "mono", T.DIM, 12)
        cur = dj.mx.decks[dj.cur_deck].track if dj.cur_deck else None
        if cur is not None and cur.analysis:
            txt += sep + span(order.describe(cur.analysis, a), "ui", T.DIM, 12)
        w = dj.warnings(a)
        if w:
            txt += sep + span("⚠ " + ", ".join(w), "ui", T.DECK["A"], 12)
        return txt

    def closeEvent(self, ev):
        if self.s.player and not getattr(self, "force_close", False):
            if not self._confirm("Music is playing. Quit AutoDJ?"):
                ev.ignore()
                return
        for ed in list(self.editors.values()):
            if not ed.close():
                ev.ignore()
                return
        self.save_state()
        self._closing = True
        self.tick_timer.stop()              # nothing may poll the pools once they are shut down
        self.frame_timer.stop()
        if self.s.player:
            self.s.player.stop()
        if self.s.dj:
            self.s.dj.shutdown()
        self.wave_pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(ev)


def dark(app: QApplication):
    """Theme for the whole app (the name kept for the test scripts)."""
    T.apply(app)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="AutoDJ")
    ap.add_argument("inputs", nargs="*", help="tracks, folders or playlists to queue")
    ap.add_argument("--silent", action="store_true", help="silent (testing)")
    args = ap.parse_args(argv)
    if sys.platform == "win32":
        try:                          # own icon in the taskbar, not Python's
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AutoDJ.App")
        except Exception:  # noqa: BLE001
            pass
    applog.setup()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("AutoDJ")
    app.setApplicationVersion(__version__)
    icon = paths.RESOURCE_ROOT / "autodj" / "gui" / "icons" / "autodj.ico"
    if icon.exists():
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(str(icon)))
    dark(app)
    w = MainWindow(args.inputs, silent=args.silent)

    def report(t, v, tb):
        msg = applog.exception_text(t, v, tb)
        if sys.stderr is not None:          # no console in the frozen app
            print(msg, file=sys.stderr)
        w.log("! unexpected error:\n" + msg)      # the log panel and the log file
        if not args.silent:
            w.bridge.error.emit(msg)
    sys.excepthook = report
    threading.excepthook = lambda a: report(a.exc_type, a.exc_value, a.exc_traceback)
    w.show()
    sys.exit(app.exec())
