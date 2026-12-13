"""Look: colours, fonts, style sheet and icon.

Direction: warm graphite like a mixer panel, three band colours (rust, brass,
bone) that go together, semi-condensed text for labels (like the print on
hardware) and tabular figures for times and tempo. Deck A is brass, deck B
sage, the signal colour (the swap) warm yellow and manual control cinnabar.

The fonts (SIL Open Font License) are in fonts/ and are loaded at start-up.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap

FONT_DIR = Path(__file__).resolve().parent / "fonts"

# ---------------------------------------------------------------- colours
BG0 = "#121114"        # the window
BG1 = "#1a191d"        # panels
BG2 = "#232127"        # buttons, fields
BG3 = "#2d2a31"        # hover
LINE = "#2f2c33"       # hairlines
LINE2 = "#3b3740"
TEXT = "#ebe5d9"       # bone
DIM = "#9b958c"
FAINT = "#625d58"
WAVE_BG = "#0e0d10"

DECK = {"A": "#e0a04e", "B": "#86b8a8"}      # brass, sage
SIGNAL = "#f2cf6a"     # planned swap, countdown
MANUAL = "#f07a52"     # manual control
ERROR = "#e5634f"
OK = "#9cc28a"

# the waveform's bands, low innermost (RGB)
BAND_LOW = (196, 84, 60)       # rust
BAND_MID = (214, 160, 92)      # brass
BAND_HIGH = (238, 230, 212)    # bone

MARKERS = {
    "mix_in": "#9cc28a",
    "bass_in": "#e06a4f",
    "bass_out": "#e06a4f",
    "mix_out": "#9b958c",
    "fade_start": "#d6a05c",
}

UI_FAMILY = "Barlow"
LABEL_FAMILY = "Barlow Semi Condensed"
MONO_FAMILY = "IBM Plex Mono"


def qc(hex_: str, alpha: int | None = None) -> QColor:
    c = QColor(hex_)
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def load_fonts():
    """Load the bundled fonts. If they are missing the system's are used."""
    global UI_FAMILY, LABEL_FAMILY, MONO_FAMILY
    fams = set()
    for f in sorted(FONT_DIR.glob("*.ttf")):
        i = QFontDatabase.addApplicationFont(str(f))
        if i >= 0:
            fams.update(QFontDatabase.applicationFontFamilies(i))
    if "Barlow" not in fams:
        UI_FAMILY = "Segoe UI"
    if "Barlow Semi Condensed" not in fams:
        LABEL_FAMILY = UI_FAMILY
    if "IBM Plex Mono" not in fams:
        MONO_FAMILY = "Consolas"


def font(kind: str = "ui", px: int = 13, weight=QFont.Normal) -> QFont:
    fam = {"ui": UI_FAMILY, "label": LABEL_FAMILY, "mono": MONO_FAMILY}[kind]
    f = QFont(fam)
    f.setPixelSize(px)
    f.setWeight(weight)
    if kind == "label":
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        f.setCapitalization(QFont.AllUppercase)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f


def stylesheet() -> str:
    return f"""
* {{ outline: none; }}
QWidget {{ background: {BG0}; color: {TEXT}; font-family: "{UI_FAMILY}"; font-size: 13px; }}
QMainWindow::separator {{ background: {BG0}; }}
QToolTip {{ background: {BG2}; color: {TEXT}; border: 1px solid {LINE2}; border-radius: 6px;
            padding: 6px 8px; font-size: 12px; }}

QFrame#Panel {{ background: {BG1}; border: 1px solid {LINE}; border-radius: 10px; }}
QFrame#Panel QWidget {{ background: transparent; }}
QLabel#Section {{ color: {DIM}; font-family: "{LABEL_FAMILY}"; font-size: 11px; font-weight: 600;
                  letter-spacing: 1px; }}
QLabel#Dim {{ color: {DIM}; }}

QPushButton, QFrame#Panel QPushButton {{ background: {BG2}; color: {TEXT}; border: 1px solid {LINE2}; border-radius: 6px;
               padding: 6px 12px; font-family: "{LABEL_FAMILY}"; font-size: 12px; font-weight: 600;
               letter-spacing: 0.6px; }}
QPushButton:hover, QFrame#Panel QPushButton:hover {{ background: {BG3}; border-color: #4a4550; }}
QPushButton:pressed, QFrame#Panel QPushButton:pressed {{ background: {LINE}; }}
QPushButton:disabled, QFrame#Panel QPushButton:disabled {{ color: {FAINT}; border-color: {LINE}; }}
QPushButton:checked, QFrame#Panel QPushButton:checked {{ color: {SIGNAL}; border-color: {SIGNAL}; background: #2a2620; }}
QPushButton#Ghost, QFrame#Panel QPushButton#Ghost {{ background: transparent; border-color: transparent; color: {DIM}; padding: 5px 9px; }}
QPushButton#Ghost:hover, QFrame#Panel QPushButton#Ghost:hover {{ background: {BG2}; color: {TEXT}; border-color: {LINE2}; }}
/* Play sits in a panel: "QFrame#Panel QPushButton#Play" outweighs
   "QFrame#Panel QWidget" above, which otherwise makes the background transparent */
QPushButton#Play, QFrame#Panel QPushButton#Play {{
    background: {TEXT}; color: #17151a; border: 1px solid {TEXT};
    padding: 8px 18px; font-size: 13px; font-weight: 700; letter-spacing: 1.2px; }}
QPushButton#Play:hover, QFrame#Panel QPushButton#Play:hover {{ background: #fffaf0; }}
QPushButton#Play[state="playing"], QFrame#Panel QPushButton#Play[state="playing"] {{
    background: transparent; color: {MANUAL}; border-color: {MANUAL}; }}
QPushButton#Play[state="playing"]:hover, QFrame#Panel QPushButton#Play[state="playing"]:hover {{
    background: #2b1d18; }}

QComboBox {{ background: {BG2}; border: 1px solid {LINE2}; border-radius: 6px; padding: 4px 8px;
             font-family: "{LABEL_FAMILY}"; font-size: 12px; font-weight: 600; min-width: 64px; }}
QComboBox:hover {{ border-color: #4a4550; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {BG2}; border: 1px solid {LINE2}; selection-background-color: {BG3};
                               selection-color: {TEXT}; padding: 4px; }}

QMenuBar {{ background: {BG0}; color: {DIM}; padding: 2px 6px; font-family: "{LABEL_FAMILY}";
            font-size: 12px; font-weight: 600; letter-spacing: 0.6px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 5px; background: transparent; }}
QMenuBar::item:selected {{ background: {BG2}; color: {TEXT}; }}
QMenu {{ background: {BG1}; border: 1px solid {LINE2}; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 26px 6px 12px; border-radius: 5px; background: transparent; }}
QMenu::item:selected {{ background: {BG3}; }}
QMenu::item:disabled {{ color: {FAINT}; }}
QMenu::separator {{ height: 1px; background: {LINE}; margin: 5px 6px; }}
QMenu::indicator {{ width: 12px; height: 12px; margin-left: 4px; }}

QTableWidget {{ background: {BG1}; border: none; gridline-color: transparent;
                selection-background-color: {BG3}; selection-color: {TEXT}; }}
QTableWidget::item {{ padding: 0 8px; border-bottom: 1px solid #1f1e22; }}
QTableWidget::item:selected {{ background: {BG3}; }}
QHeaderView {{ background: {BG1}; }}
QHeaderView::section {{ background: {BG1}; color: {FAINT}; border: none; border-bottom: 1px solid {LINE};
                        padding: 6px 8px; font-family: "{LABEL_FAMILY}"; font-size: 11px; font-weight: 600;
                        letter-spacing: 1px; }}
QHeaderView::section:hover {{ color: {TEXT}; }}

QPlainTextEdit {{ background: {BG1}; border: none; color: {DIM}; font-family: "{MONO_FAMILY}";
                  font-size: 11px; selection-background-color: {BG3}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE2}; border-radius: 3px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #4d4853; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {LINE2}; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QSplitter::handle {{ background: {BG0}; }}
QSplitter::handle:horizontal {{ width: 8px; }}
QMessageBox QLabel {{ font-size: 13px; }}
"""


def palette() -> QPalette:
    pal = QPalette()
    for role, c in ((QPalette.Window, BG0), (QPalette.WindowText, TEXT), (QPalette.Base, BG1),
                    (QPalette.AlternateBase, BG2), (QPalette.Text, TEXT), (QPalette.Button, BG2),
                    (QPalette.ButtonText, TEXT), (QPalette.Highlight, BG3),
                    (QPalette.HighlightedText, TEXT), (QPalette.ToolTipBase, BG2),
                    (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, FAINT)):
        pal.setColor(role, QColor(c))
    return pal


def apply(app):
    app.setStyle("Fusion")
    load_fonts()
    app.setPalette(palette())
    f = font("ui", 13)
    app.setFont(f)
    app.setStyleSheet(stylesheet())
    app.setWindowIcon(app_icon())


def app_icon() -> QIcon:
    """Two records sliding into each other: A (brass) and B (sage)."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pm = QPixmap(size, size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        r = size * 0.22
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, size, size), r, r)
        p.fillPath(path, QColor(BG1))
        rad = size * 0.25
        for cx, col in ((size * 0.38, DECK["A"]), (size * 0.62, DECK["B"])):
            c = QColor(col)
            c.setAlpha(230)
            p.setPen(QPen(c, max(1.0, size * 0.075)))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(cx, size / 2), rad, rad)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(TEXT))
        p.drawEllipse(QPointF(size / 2, size / 2), size * 0.045, size * 0.045)
        p.end()
        icon.addPixmap(pm)
    return icon


def dark_title_bar(widget):
    """Dark title bar on Windows 10/11 (white otherwise)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        hwnd = int(widget.winId())
        val = ctypes.c_int(1)
        for attr in (20, 19):          # DWMWA_USE_IMMERSIVE_DARK_MODE (newer, older)
            if ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(val),
                                                          ctypes.sizeof(val)) == 0:
                break
    except Exception:  # noqa: BLE001
        pass
