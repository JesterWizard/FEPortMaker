"""FE Portrait Maker - PySide6 (Qt) front-end.

Same engine as the Tk app (fe_portrait / fe_frames / fe_preview / nb3_client),
with a QSS-styled interface: navy/violet palette, rounded cards with soft
shadows, gradient primary buttons, icon tab tiles, and a live Light/Dark
toggle. The Tk implementation remains in fe_app.py as a fallback.

Run:  python fe_app_qt.py [image_path]
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image

import fe_image
import fe_library
import fe_portrait
import fe_preview
import nb3_client
import nb3_tab
from fe_ui import THEMES, tab_icon
from nb3_expressions import (DEFAULT_EXPRESSION, EXPRESSION_NAMES, HEAD_PITCHES, HEAD_TILTS, HEAD_TURNS,
                             cues_text, head_text)

from PySide6.QtCore import QObject, QRunnable, QRect, QRectF, QSize, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog,
                               QFrame, QGraphicsDropShadowEffect, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
                               QListWidget, QListWidgetItem, QColorDialog, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QStackedWidget, QToolButton, QVBoxLayout, QWidget)

ROOT = os.path.dirname(os.path.abspath(__file__))
APP_TITLE = "FE Portrait Maker v0.95.4"
FE_SETTINGS = os.path.join(ROOT, "fe_settings.json")
SETTINGS = QSettings("FEPortMaker", "FEPortMaker")
FONT_FAMILY = "Segoe UI" if sys.platform == "win32" else ("SF Pro Text" if sys.platform == "darwin" else "DejaVu Sans")


def _theme_pref() -> str:
    try:
        with open(FE_SETTINGS, encoding="utf-8") as f:
            mode = json.load(f).get("theme")
        if mode in THEMES:
            return mode
    except Exception:
        pass
    return "light"


def _save_theme(mode: str) -> None:
    try:
        with open(FE_SETTINGS, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        data = {}
    data["theme"] = mode
    try:
        with open(FE_SETTINGS, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _pixmap_of(arr) -> QPixmap:
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    if a.ndim == 2:
        a = np.stack([a] * 3, -1)
    if a.shape[2] == 3:
        a = np.concatenate([a, np.full(a.shape[:2] + (1,), np.uint8)], 2)
    h, w = a.shape[:2]
    img = QImage(a.tobytes(), w, h, w * 4, QImage.Format.Format_RGBA8888).copy()
    return QPixmap.fromImage(img)


def _icon_pixmap(kind: str, color: str) -> QPixmap:
    pil = tab_icon(kind, color)
    return QPixmap.fromImage(QImage(pil.tobytes(), pil.width, pil.height, pil.width * 4,
                                     QImage.Format.Format_RGBA8888).copy())


def fit_button(btn, pad: int = 38):
    """Minimum width so the button's text (plus icon, if any) never clips."""
    fm = QFontMetrics(btn.font())
    extra = 26 if not btn.icon().isNull() else 0
    btn.setMinimumWidth(fm.horizontalAdvance(btn.text()) + pad + extra)
    return btn


def build_qss(pal: dict) -> str:
    return f"""
* {{ font-family: "{FONT_FAMILY}"; font-size: 10pt; color: {pal['FG']}; }}
QMainWindow, QWidget {{ background: {pal['BG']}; }}
QWidget#CentralRoot {{ border: 2px solid #ffffff; }}
QLabel {{ background: transparent; }}
QLabel#Caption {{ color: {pal['MUTED']}; font-size: 8pt; font-weight: 700; }}
QFrame#Card {{ background: {pal['PANEL']}; border: 1px solid {pal['BORDER']}; border-radius: 18px; }}
QFrame#Track {{ background: {pal['TRACK']}; border: none; border-radius: 20px; }}
QPushButton {{ background: {pal['FIELD']}; color: {pal['FG']}; border: 1px solid {pal['BORDER']};
  border-radius: 16px; padding: 6px 14px; font-weight: 600; }}
QPushButton:hover {{ background: {pal['HOVER']}; }}
QPushButton:pressed {{ background: {pal['PRESSED']}; color: #ffffff; }}
QPushButton:disabled {{ color: {pal['DISABLED_FG']}; background: {pal['TRACK']}; }}
QPushButton#Accent {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
  stop:0 {pal['ACCENT_HI']}, stop:0.55 {pal['ACCENT']}, stop:1 {pal['PRESSED']}); color: #ffffff; border: none; }}
QPushButton#Accent:hover {{ background: {pal['PRESSED']}; }}
QToolButton#TabTile {{ background: transparent; color: {pal['MUTED']}; border: none; border-radius: 16px;
  padding: 6px 10px; font-weight: 600; }}
QToolButton#TabTile:hover {{ background: {pal['HOVER']}; }}
QToolButton#TabTile:checked {{ background: {pal['SEG_SEL']}; color: {pal['FG']}; border-bottom: 3px solid {pal['ACCENT']}; }}
QToolButton#SegBtn {{ background: transparent; color: {pal['MUTED']}; border: none; border-radius: 12px;
  padding: 5px 12px; font-weight: 600; }}
QToolButton#SegBtn:checked {{ background: {pal['SEG_SEL']}; color: {pal['FG']}; }}
QPushButton#WinBtn {{ background: transparent; border: none; border-radius: 10px; padding: 0; }}
QPushButton#WinBtn:hover {{ background: {pal['HOVER']}; }}
QPushButton#WinClose {{ background: transparent; border: none; border-radius: 10px; padding: 0; }}
QPushButton#WinClose:hover {{ background: #e81123; }}
QComboBox, QLineEdit, QSpinBox, QPlainTextEdit {{ background: {pal['FIELD']}; color: {pal['FG']};
  border: 1px solid {pal['BORDER']}; border-radius: 10px; padding: 5px 8px; selection-background-color: {pal['ACCENT']}; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{ background: {pal['FIELD']}; color: {pal['FG']}; selection-background-color: {pal['ACCENT']}; }}
QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 20px; height: 20px; border-radius: 10px; background: {pal['TRACK']};
  border: 1px solid {pal['BORDER']}; }}
QCheckBox::indicator:hover {{ background: {pal['HOVER']}; }}
QCheckBox::indicator:checked {{ background: {pal['ACCENT']}; border: 1px solid {pal['ACCENT']}; }}
QRadioButton {{ spacing: 8px; background: transparent; }}
QRadioButton::indicator {{ width: 18px; height: 18px; border-radius: 9px; background: {pal['TRACK']};
  border: 1px solid {pal['BORDER']}; }}
QRadioButton::indicator:checked {{ background: {pal['ACCENT']}; border: 1px solid {pal['PRESSED']}; }}
QSlider::groove:horizontal {{ height: 6px; border-radius: 3px; background: {pal['TRACK']}; }}
QSlider::sub-page:horizontal {{ background: {pal['ACCENT']}; border-radius: 3px; }}
QSlider::handle:horizontal {{ width: 18px; height: 18px; margin: -6px 0; border-radius: 9px;
  background: #ffffff; border: 1px solid {pal['BORDER']}; }}
QListWidget {{ background: {pal['FIELD']}; border: 1px solid {pal['BORDER']}; border-radius: 12px;
  padding: 4px; color: {pal['FG']}; }}
QListWidget::item {{ border-radius: 8px; padding: 5px 8px; }}
QListWidget::item:selected {{ background: {pal['ACCENT']}; color: #ffffff; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 4px 2px; }}
QScrollBar::handle:vertical {{ background: {pal['MUTED']}; border-radius: 5px; min-height: 32px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px 4px; }}
QScrollBar::handle:horizontal {{ background: {pal['MUTED']}; border-radius: 5px; min-width: 32px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QProgressBar {{ background: {pal['TRACK']}; border: none; border-radius: 8px; height: 10px; text-align: center; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {pal['PRESSED']}, stop:1 {pal['ACCENT']}); border-radius: 8px; }}
QGroupBox {{ background: {pal['PANEL']}; border: 1px solid {pal['BORDER']}; border-radius: 18px; margin-top: 14px; padding-top: 10px; font-weight: 700; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 14px; top: 2px; color: {pal['MUTED']}; }}
QStatusBar {{ background: {pal['BG']}; color: {pal['MUTED']}; }}
"""


class _Signals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.sig = fn, _Signals()

    def run(self):
        try:
            self._result = self.fn()
        except Exception:
            try:
                self.sig.failed.emit(traceback.format_exc())
            except RuntimeError:
                pass                        # window closed while the job ran
        else:
            # Pass a plain string: delivering arbitrary result objects (a
            # PortraitProject, NB3Result) across threads makes Qt try to
            # pickle them, which silently drops the signal. Callbacks read
            # job._result instead (see run_async).
            try:
                self.sig.done.emit("ok")
            except RuntimeError:
                pass


def run_async(fn, done, failed=None) -> _Job:
    job = _Job(fn)
    job.sig.done.connect(lambda _s, j=job: done(j._result))
    if failed:
        job.sig.failed.connect(failed)
    QThreadPool.globalInstance().start(job)
    return job


class ImageCanvas(QWidget):
    """Pixel-image canvas: checkerboard, nearest-neighbour zoom at cursor,
    drag pan (right/middle/space), click picking, optional grid + masks."""

    picked = Signal(int, int, object)
    hovered = Signal(int, int)
    dragged = Signal(int, int, object)      # left-button drag (pixel strokes)
    released = Signal()
    dropped = Signal(list)                  # list[str] of dropped local file paths

    def __init__(self, interactive: bool = True, parent=None):
        super().__init__(parent)
        self.setMinimumSize(220, 170)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if interactive else Qt.FocusPolicy.NoFocus)
        self.interactive = interactive
        self.placeholder_text = "No image"
        if interactive:
            self.setAcceptDrops(True)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._arr = None
        self._pix = None
        self.zoom, self.ox, self.oy = 4.0, 8.0, 8.0
        self._fit_pending = True
        self.show_grid = True
        self.display_mode = "center"        # center (whole image) | fill (crop to fill)
        self.backdrop = "checker-dark"      # checker-dark | checker-light | white | black
        self._overlay = None                # RGBA array same size, alpha-masked tints
        self._pan = None
        self._space = False
        self._dragging = False

    def set_array(self, arr, fit: bool = False):
        self._arr = None if arr is None else np.ascontiguousarray(arr, dtype=np.uint8)
        if self.interactive:
            self.setCursor(Qt.CursorShape.ArrowCursor if self._arr is not None
                           else Qt.CursorShape.PointingHandCursor)
        self._pix = _pixmap_of(self._arr) if self._arr is not None else None
        if fit:
            self._fit_pending = True
            self.fit()
        self.update()

    def set_overlay(self, rgba):
        self._overlay = rgba
        self.update()

    def fit(self):
        if self._arr is None:
            return
        h, w = self._arr.shape[:2]
        if self.display_mode == "fill":
            self.zoom = max(0.05, max(self.width() / w, self.height() / h))
        else:
            self.zoom = max(0.05, min((self.width() - 16) / w, (self.height() - 16) / h))
        self.ox, self.oy = (self.width() - w * self.zoom) / 2, (self.height() - h * self.zoom) / 2
        self._fit_pending = False
        self.update()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self._fit_pending and self._arr is not None and self.width() > 40:
            self.fit()

    def _to_image(self, pos):
        if self._arr is None:
            return None
        ix = int((pos.x() - self.ox) // self.zoom)
        iy = int((pos.y() - self.oy) // self.zoom)
        h, w = self._arr.shape[:2]
        return (ix, iy) if 0 <= ix < w and 0 <= iy < h else None

    def paintEvent(self, _e):
        pal = THEMES[_current_theme()]
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(pal["CANVAS_BG"]))
        if self._arr is None:
            p.setPen(QColor(pal["MUTED"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder_text)
            return
        h, w = self._arr.shape[:2]
        rect = QRectF(self.ox, self.oy, w * self.zoom, h * self.zoom)
        p.save()
        p.setClipRect(rect)
        if self.backdrop == "solid":
            p.fillRect(rect, QColor(pal["CANVAS_BG"]))
        elif self.backdrop == "white":
            p.fillRect(rect, QColor("#ffffff"))
        elif self.backdrop == "black":
            p.fillRect(rect, QColor("#000000"))
        else:
            a, b = (pal["CHECK_A"], pal["CHECK_B"]) if self.backdrop == "checker-dark" else ((196, 200, 216), (232, 234, 244))
            tile = max(2.0, 8 * self.zoom)
            for row, y in enumerate(np.arange(self.oy, self.oy + h * self.zoom, tile)):
                for col, x in enumerate(np.arange(self.ox, self.ox + w * self.zoom, tile)):
                    p.fillRect(QRectF(x, y, tile, tile), QColor(*(a if (row + col) % 2 == 0 else b)))
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        p.drawPixmap(rect, self._pix, QRectF(self._pix.rect()))
        if self._overlay is not None:
            p.drawPixmap(rect, _pixmap_of(self._overlay), QRectF(0, 0, w, h))
        if self.show_grid and self.zoom >= 1.5:
            p.setPen(QColor(255, 255, 255, 70))
            for gx in range(0, w + 1, 8):
                x = self.ox + gx * self.zoom
                p.drawLine(x, self.oy, x, self.oy + h * self.zoom)
            for gy in range(0, h + 1, 8):
                y = self.oy + gy * self.zoom
                p.drawLine(self.ox, y, self.ox + w * self.zoom, y)
        p.restore()

    def wheelEvent(self, e):
        if self._arr is None:
            return
        steps = e.angleDelta().y() / 120.0
        if steps == 0:
            return
        pos = e.position()
        f = 1.18 ** steps
        self.zoom = float(np.clip(self.zoom * f, 0.05, 64))
        self.ox = pos.x() - (pos.x() - self.ox) * f
        self.oy = pos.y() - (pos.y() - self.oy) * f
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space:
            self._space = True
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key.Key_Space:
            self._space = False
        super().keyReleaseEvent(e)

    def mousePressEvent(self, e):
        self.setFocus()
        if e.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton) or self._space:
            self._pan = (e.position().x(), e.position().y(), self.ox, self.oy)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() == Qt.MouseButton.LeftButton and self.interactive:
            self._dragging = True
            if self._arr is None:           # empty canvas: click means "open a file"
                self.picked.emit(-1, -1, e.modifiers())
                return
            pt = self._to_image(e.position())
            if pt is not None:
                self.picked.emit(pt[0], pt[1], e.modifiers())
                QApplication.processEvents()

    def mouseMoveEvent(self, e):
        if self._dragging and self.interactive and self._pan is None:
            pt = self._to_image(e.position())
            if pt is not None:
                self.dragged.emit(pt[0], pt[1], e.modifiers())
        if self._pan is not None:
            sx, sy, ox, oy = self._pan
            self.ox, self.oy = ox + e.position().x() - sx, oy + e.position().y() - sy
            self.update()
            return
        pt = self._to_image(e.position())
        self.hovered.emit(pt[0], pt[1]) if pt else self.hovered.emit(-1, -1)

    def mouseReleaseEvent(self, _e):
        was_dragging = self._dragging
        self._dragging = False
        self._pan = None
        if was_dragging:
            self.released.emit()
        self.setCursor(Qt.CursorShape.ArrowCursor if self._arr is not None else Qt.CursorShape.PointingHandCursor)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.dropped.emit(paths)
            e.acceptProposedAction()


def _current_theme() -> str:
    return getattr(_current_theme, "_mode", None) or _theme_pref()


class Card(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setFrameShape(QFrame.Shape.NoFrame)


def make_card(parent, title: str | None = None):
    card = Card(parent)
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(8)
    if title:
        t = QLabel(title)
        t.setStyleSheet("font-weight: 700;")
        lay.addWidget(t)
    return card, lay


def add_shadow(widget, theme: str):
    eff = QGraphicsDropShadowEffect(widget)
    eff.setBlurRadius(26)
    eff.setOffset(0, 6)
    eff.setColor(QColor(0, 0, 0, 130 if theme == "dark" else 45))
    widget.setGraphicsEffect(eff)
    return eff


def _source_path(path: str, shape):
    """The original sheet this image was generated from: the linked History
    source, or the file itself when it already is a GBA sheet."""
    try:
        linked = nb3_tab.original_portrait_path(path)
        if linked:
            return linked
    except Exception:
        pass
    if shape[:2] in ((fe_portrait.OUT_H, fe_portrait.OUT_W), (fe_portrait.OUT_W, fe_portrait.OUT_W)):
        return path
    return None


def _automatic_palette(path: str, src):
    """Source palette auto-detected on load (linked sheet, the sheet itself, or
    a pixel-perfect enlargement of one); None for noisy AI renders."""
    source = _source_path(path, src.shape)
    h, w = src.shape[:2]
    scale = w // fe_portrait.OUT_W
    if not source and scale > 1 and w == scale * fe_portrait.OUT_W and h in (w, scale * fe_portrait.OUT_H):
        tiles = src.reshape(h // scale, scale, fe_portrait.OUT_W, scale, 4)
        if np.array_equal(tiles, np.broadcast_to(tiles[:, :1, :, :1], tiles.shape)):
            source = path
    if source:
        try:
            return fe_portrait.read_original_palette(source)
        except (OSError, ValueError):
            pass
    return None


class CleanerPage(QWidget):
    content_changed = Signal()              # result image changed (Preview follows)

    def __init__(self, main):
        super().__init__()
        self.main = main
        self.project = None
        self.src = None
        self.path = ""
        self.lib = None
        self.active = "hair"
        self.source_palette = None
        self._load_reference = None
        self.undo_stack: list = []
        self.redo_stack: list = []
        self._gen = 0
        self._build()

    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 10)
        root.setSpacing(10)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)
        left, left_lay = make_card(self, None)
        add_shadow(left, _current_theme())
        views = QHBoxLayout()
        self.src_canvas = ImageCanvas()
        self.res_canvas = ImageCanvas()
        for title, cv in (("DOWN-SCALED 128×112", self.src_canvas), ("RESULT", self.res_canvas)):
            col = QVBoxLayout()
            col.addWidget(QLabel(title))
            col.addWidget(cv, 1)
            views.addLayout(col, 1)
        view_row = QHBoxLayout()
        self.allmask_cb = QCheckBox("All masks", checked=True)
        self.tint_cb = QCheckBox("Tint regions", checked=True)
        for w in (self.allmask_cb, self.tint_cb):
            w.stateChanged.connect(lambda _s: self.refresh())
            view_row.addWidget(w)
        view_row.addWidget(QLabel("Grid"))
        self.grid_group = QButtonGroup(self)
        self.grid_on_btn = QRadioButton("On")
        self.grid_on_btn.setChecked(True)
        self.grid_off_btn = QRadioButton("Off")
        for w in (self.grid_on_btn, self.grid_off_btn):
            self.grid_group.addButton(w)
            w.toggled.connect(lambda on: on and self.refresh())
            view_row.addWidget(w)
        view_row.addWidget(QLabel("View"))
        self.view_group = QButtonGroup(self)
        self.center_btn = QRadioButton("Center")
        self.center_btn.setChecked(True)
        self.fill_btn = QRadioButton("Fill")
        for w in (self.center_btn, self.fill_btn):
            self.view_group.addButton(w)
            w.toggled.connect(lambda on: on and self._apply_view_mode())
            view_row.addWidget(w)
        view_row.addStretch(1)
        left_lay.addLayout(views, 1)
        self.status = QLabel("Open a square AI portrait render (Ctrl+O). Drop an image anywhere.")
        left_lay.addWidget(self.status)
        self.time_lbl = QLabel("")
        left_lay.addWidget(self.time_lbl)
        splitter.addWidget(left)

        side = QScrollArea()
        side.setWidgetResizable(True)
        side.setFrameShape(QFrame.Shape.NoFrame)
        panel, pl = make_card(side, None)
        add_shadow(panel, _current_theme())
        self.count_lbl = QLabel("Colours used: 2 / 16")
        self.count_lbl.setStyleSheet("font-size: 13pt; font-weight: 700;")
        self.custom_cb = QCheckBox("Custom Engine")
        self.custom_cb.stateChanged.connect(lambda _s: self._on_custom())
        crow = QHBoxLayout()
        crow.addWidget(self.count_lbl)
        crow.addStretch(1)
        crow.addWidget(self.custom_cb)
        pl.addLayout(crow)

        self.set_combo = QComboBox()
        self.set_combo.addItem("Elibe (FE6/7)", "elibe")
        self.set_combo.addItem("Magvel (FE8)", "magvel")
        self.set_combo.currentIndexChanged.connect(lambda _i: self._apply_set())
        srow = QHBoxLayout()
        srow.addWidget(QLabel("Palette set"))
        srow.addWidget(self.set_combo)
        srow.addStretch(1)
        pl.addLayout(srow)

        self.open_btn = QPushButton("Open…")
        self.open_btn.setObjectName("Accent")
        self.open_btn.clicked.connect(self.open_dialog)
        self.main.register_icon(self.open_btn, "folder", accent=True)
        self.save_btn = QPushButton("Save PNG…")
        self.save_btn.clicked.connect(self.save_png)
        self.main.register_icon(self.save_btn, "save")
        self.palette_btn = QPushButton("Save palette…")
        self.palette_btn.clicked.connect(self.save_palette)
        for b in (self.open_btn, self.save_btn, self.palette_btn):
            fit_button(b)
        brow = QHBoxLayout()
        brow.addWidget(self.open_btn)
        brow.addWidget(self.save_btn)
        brow.addWidget(self.palette_btn)
        pl.addLayout(brow)
        pl.addWidget(QLabel("PALETTE"))
        self.pal_empty = QLabel("Open an image to see its palette.")
        pl.addWidget(self.pal_empty)
        self.pal_widget = QWidget()
        self.pal_grid = QGridLayout(self.pal_widget)
        self.pal_grid.setContentsMargins(0, 0, 0, 0)
        self.pal_grid.setHorizontalSpacing(10)
        self.pal_grid.setVerticalSpacing(4)
        pl.addWidget(self.pal_widget)
        self.pal_widget.setVisible(False)
        self.pal_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.pal_empty.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._refresh_palette_grid()

        # pixel editor (paint/erase/pick/fill directly on the Result view)
        self.pixel_cb = QCheckBox("Pixel edit")
        self.pixel_cb.stateChanged.connect(lambda _s: self._toggle_pixel_tools())
        pl.addWidget(self.pixel_cb)
        self.pixel_tools = QWidget()
        ptl = QVBoxLayout(self.pixel_tools)
        ptl.setContentsMargins(0, 2, 0, 2)
        ptl.setSpacing(6)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons = {}
        trow = QHBoxLayout()
        for tool, label in (("paint", "Paint"), ("erase", "Erase"), ("pick", "Pick"), ("fill", "Fill")):
            tb = QToolButton()
            tb.setObjectName("SegBtn")
            tb.setText(label)
            tb.setCheckable(True)
            tb.toggled.connect(lambda on, tl=tool: on and setattr(self, "pixel_tool", tl))
            self.tool_group.addButton(tb)
            self.tool_buttons[tool] = tb
            trow.addWidget(tb)
        self.tool_buttons["paint"].setChecked(True)
        trow.addStretch(1)
        ptl.addLayout(trow)
        brow2 = QHBoxLayout()
        brow2.addWidget(QLabel("Brush"))
        self.brush_combo = QComboBox()
        self.brush_combo.addItems(["1", "2", "4"])
        self.brush_combo.currentTextChanged.connect(lambda txt: setattr(self, "pixel_brush", int(txt)))
        brow2.addWidget(self.brush_combo)
        self.fill_erase_cb = QCheckBox("Fill erases")
        brow2.addWidget(self.fill_erase_cb)
        self.hide_bg0_cb = QCheckBox("Hide pal 0")
        self.hide_bg0_cb.stateChanged.connect(lambda _s: self.refresh())
        brow2.addWidget(self.hide_bg0_cb)
        brow2.addStretch(1)
        ptl.addLayout(brow2)
        crow2 = QHBoxLayout()
        self.paint_swatch = QPushButton()
        self.paint_swatch.setFixedSize(34, 24)
        self.paint_swatch.clicked.connect(self._choose_paint_colour)
        crow2.addWidget(self.paint_swatch)
        self.paint_hex_lbl = QLabel("no colour")
        crow2.addWidget(self.paint_hex_lbl)
        choose_btn = QPushButton("Choose…")
        choose_btn.clicked.connect(self._choose_paint_colour)
        fit_button(choose_btn)
        crow2.addWidget(choose_btn)
        self.pixel_msg = QLabel("")
        crow2.addWidget(self.pixel_msg)
        crow2.addStretch(1)
        clear_btn = QPushButton("Clear edits")
        clear_btn.clicked.connect(self._clear_pixel_edits)
        fit_button(clear_btn)
        crow2.addWidget(clear_btn)
        ptl.addLayout(crow2)
        self.paint_strip = QWidget()
        self.paint_strip_layout = QHBoxLayout(self.paint_strip)
        self.paint_strip_layout.setContentsMargins(0, 0, 0, 0)
        ptl.addWidget(self.paint_strip)
        hint = QLabel("Paints Result cells directly (drag = stroke). Colours snap to the nearest palette colour.")
        hint.setWordWrap(True)
        ptl.addWidget(hint)
        self.pixel_tools.setVisible(False)
        pl.addWidget(self.pixel_tools)
        self.from_png_btn = QPushButton("Original palette from PNG…")
        self.from_png_btn.clicked.connect(lambda: self.choose_palette_png())
        fit_button(self.from_png_btn)
        orow = QHBoxLayout()
        orow.addWidget(self.from_png_btn)
        orow.addStretch(1)
        pl.addLayout(orow)
        # secondary editing options only (view toggles live above the views)
        self.adv_btn = QPushButton("▾  Advanced")
        self.adv_btn.setCheckable(True)
        self.adv_btn.setChecked(True)
        self.adv_btn.clicked.connect(self._toggle_adv)
        pl.addWidget(self.adv_btn)
        adv = QWidget()
        adv_lay = QVBoxLayout(adv)
        self.tol_spin = QSpinBox()
        self.tol_spin.setRange(2, 35)
        self.tol_spin.setValue(12)
        self.tol_lay_row = QHBoxLayout()
        self.tol_lay_row.addWidget(QLabel("Tolerance (×0.01)"))
        self.tol_lay_row.addWidget(self.tol_spin)
        adv_lay.addLayout(self.tol_lay_row)
        self.every_cb = QCheckBox("Same colour in every frame", checked=True)
        adv_lay.addWidget(self.every_cb)
        self.recolor_cb = QCheckBox("Recolour mode (or Alt+click)")
        adv_lay.addWidget(self.recolor_cb)
        self.stray_cb = QComboBox()
        self.stray_cb.addItems(list(fe_portrait.STRAY_MODES))
        self.stray_cb.setCurrentText("Off")
        self.stray_cb.currentTextChanged.connect(self._stray_changed)
        adv_lay.addWidget(QLabel("Stray pixels"))
        adv_lay.addWidget(self.stray_cb)
        adv.setVisible(True)
        self._adv = adv
        pl.addWidget(adv)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.clicked.connect(self.undo)
        self.main.register_icon(self.undo_btn, "undo")
        self.redo_btn = QPushButton("Redo")
        self.redo_btn.clicked.connect(self.redo)
        self.main.register_icon(self.redo_btn, "redo")
        fit_button(self.undo_btn)
        fit_button(self.redo_btn)
        urow = QHBoxLayout()
        urow.addWidget(self.undo_btn)
        urow.addWidget(self.redo_btn)
        urow.addStretch(1)
        fit_btn = QPushButton("Fit views")
        fit_btn.clicked.connect(self.fit_views)
        fit_button(fit_btn)
        urow.addWidget(fit_btn)
        pl.addLayout(urow)

        pl.addStretch(1)
        side.setWidget(panel)
        side.setMinimumWidth(330)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([900, 420])
        for cv in (self.src_canvas, self.res_canvas):
            cv.placeholder_text = "Open an image (Ctrl+O)\nor drop one here"
            cv.hovered.connect(self._on_hover)
            cv.dropped.connect(lambda paths: paths and self.open_path(paths[0]))
        self.src_canvas.picked.connect(self._on_pick)
        self.res_canvas.picked.connect(lambda x, y, m: self._on_pick(x, y, m, from_result=True))
        self.res_canvas.dragged.connect(self._on_pixel_drag)
        self.res_canvas.released.connect(self._pixel_edit_release)
        self.paint_color = None
        self.pixel_tool = "paint"
        self.pixel_brush = 1
        self._edit_stroke = False
        self._edit_changed = False
        self._display_result = None

    def _toggle_adv(self):
        open_ = self.adv_btn.isChecked()
        self._adv.setVisible(open_)
        self.adv_btn.setText("▾  Advanced" if open_ else "▸  Advanced")

    # ---- loading ------------------------------------------------------
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open AI portrait render", "",
                                              "Images (*.png *.jpg *.jpeg *.webp *.gif *.bmp)")
        if path:
            self.open_path(path)

    def open_path(self, path: str):
        path = os.path.abspath(path.strip().strip('"'))
        if not os.path.isfile(path):
            QMessageBox.warning(self, APP_TITLE, f"File not found:\n{path}")
            return
        self._gen += 1
        gen, self.path = self._gen, path
        self._load_t0 = time.perf_counter()
        set_key = self.set_combo.currentData() or "elibe"
        use_refs, custom = True, self.custom_cb.isChecked()
        stray = self.stray_cb.currentText()
        self.status.setText(f"Loading {os.path.basename(path)} — downscaling and guessing a palette…")

        def job():
            src = fe_image.load_image(path)
            src = np.ascontiguousarray(src, dtype=np.uint8)
            if src.ndim == 3 and src.shape[2] == 3:
                src = np.concatenate([src, np.full(src.shape[:2] + (1,), 255, np.uint8)], 2)
            lb = self.lib or fe_library.load_library()
            ref_rgba, ref_name = None, ""
            try:
                rp = nb3_tab.original_portrait_path(path)
                if rp and os.path.abspath(rp) != path and os.path.isfile(rp):
                    ref_rgba, ref_name = fe_image.load_image(rp), os.path.basename(rp)
            except Exception:
                pass
            proj = fe_portrait.PortraitProject(src, set_key=set_key, lib=lb, use_refs=use_refs,
                                               reference_rgba=ref_rgba, reference_name=ref_name)
            for role in proj.roles:
                role.lock = "image"
            proj.auto_guess()
            proj.custom_engine = custom
            proj.stray_mode = stray if stray in fe_portrait.STRAY_MODES else "Off"
            source_palette = _automatic_palette(path, src)
            if source_palette is not None:      # default: the original sheet's colours
                proj.original_palette = source_palette
            return lb, src, proj, source_palette

        def done(res):
            if gen != self._gen:
                return
            self.lib, self.src, self.project, self.source_palette = res
            self._load_reference = ((self.project.reference, self.project.reference_name)
                                    if self.project.reference is not None else None)
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.active = self.project.roles[0].name if self.project.roles else "hair"
            _dt = time.perf_counter() - getattr(self, "_load_t0", time.perf_counter())
            if self.project.original_palette is not None:
                self.status.setText(f"Loaded {os.path.basename(path)} in {_dt:.1f}s — using colours from {self.project.original_palette.name}.")
            else:
                self.status.setText(f"Loaded {os.path.basename(path)} in {_dt:.1f}s — no source palette detected; pick one with From PNG….")
            self.refresh(fit=True)

        def failed(tb):
            self.status.setText("Could not open image.")
            QMessageBox.critical(self, APP_TITLE, "Could not open image:\n" + tb[-800:])

        run_async(job, done, failed)

    # ---- edits --------------------------------------------------------
    def _push_undo(self):
        if self.project is not None:
            self.undo_stack.append(self.project.to_dict())
            self.redo_stack.clear()

    def undo(self):
        if self.project is None or not self.undo_stack:
            return
        self.redo_stack.append(self.project.to_dict())
        self.project = fe_portrait.PortraitProject.from_dict(self.undo_stack.pop(), self.src, self.lib)
        self.refresh()

    def redo(self):
        if self.project is None or not self.redo_stack:
            return
        self.undo_stack.append(self.project.to_dict())
        self.project = fe_portrait.PortraitProject.from_dict(self.redo_stack.pop(), self.src, self.lib)
        self.refresh()

    def choose_palette_png(self, path=None):
        if self.project is None:
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Choose the original portrait for its palette", "",
                                                  "Portrait PNG (*.png)")
        if not path:
            return
        try:
            palette = fe_portrait.read_original_palette(path)
            ref_rgba = fe_image.load_image(path)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, APP_TITLE,
                                 f"{exc}\n\nUse From PNG… to choose another portrait.")
            return
        self._apply_palette(palette, ref_rgba)

    def _apply_palette(self, palette, ref_rgba=None):
        self._push_undo()
        self.project.original_palette = palette
        self.source_palette = palette
        if ref_rgba is not None:
            self.project.set_reference(ref_rgba, palette.name)
        self.refresh()
        self.status.setText(f"Using colours from {palette.name}.")

    # ---- pixel editor ---------------------------------------------------
    def _toggle_pixel_tools(self):
        on = self.pixel_cb.isChecked()
        self.pixel_tools.setVisible(on)
        if on:
            self._draw_paint_swatches()
            self.status.setText("Pixel edit: paint/erase/fill on the Result view. Drag to paint a stroke.")
        else:
            self.status.setText("Pixel edit off — clicks select role regions again.")

    def _set_paint_colour(self, rgb):
        self.paint_color = tuple(int(v) for v in rgb[:3])
        r, g, b = self.paint_color
        pal = THEMES[_current_theme()]
        self.paint_swatch.setStyleSheet(
            f"background: #{r:02x}{g:02x}{b:02x}; border: 1px solid {pal['BORDER']}; border-radius: 6px;")
        self.paint_hex_lbl.setText(f"#{r:02X}{g:02X}{b:02X}")
        self._draw_paint_swatches()

    def _choose_paint_colour(self):
        init = QColor(*self.paint_color) if self.paint_color else QColor("#ff00ff")
        col = QColorDialog.getColor(init, self, "Paint colour")
        if not col.isValid():
            return
        chosen = (col.red(), col.green(), col.blue())
        if self.project is not None:      # snap to the nearest showable palette colour
            pal = self.project.palette()
            labs = fe_portrait._lab(pal)
            chosen = tuple(int(v) for v in pal[int(np.argmin(((labs - fe_portrait._lab([chosen])[0]) ** 2).sum(1)))])
        self._set_paint_colour(chosen)

    def _draw_paint_swatches(self):
        while self.paint_strip_layout.count():
            item = self.paint_strip_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        if self.project is None:
            return
        pal = [tuple(int(v) for v in c[:3]) for c in self.project.palette()]
        shown = pal if len(pal) <= 24 else [pal[i * len(pal) // 24] for i in range(24)]
        border = THEMES[_current_theme()]["BORDER"]
        for col in shown:
            r, g, b = col
            sel = self.paint_color is not None and col == self.paint_color
            btn = QPushButton()
            btn.setFixedSize(22, 20)
            btn.setStyleSheet(f"background: #{r:02x}{g:02x}{b:02x}; border: {'3px solid #ffffff' if sel else f'1px solid {border}'}; border-radius: 5px; padding: 0;")
            btn.clicked.connect(lambda _c=False, cc=col: (self._set_paint_colour(cc), self.tool_buttons["paint"].setChecked(True)))
            self.paint_strip_layout.addWidget(btn)
        self.paint_strip_layout.addStretch(1)

    def _clear_pixel_edits(self):
        if self.project is None or not self.project.pixel_edits:
            return
        self._push_undo()
        self.project.pixel_edits.clear()
        self.pixel_msg.setText("")
        self.refresh()
        self.status.setText("Cleared all pixel edits.")

    def _pixel_edit_click(self, x: int, y: int) -> None:
        p = self.project
        if p is None:
            return
        tool = self.pixel_tool
        if tool == "pick":
            src = self._display_result if self._display_result is not None else p.render()
            if 0 <= y < src.shape[0] and 0 <= x < src.shape[1]:
                self._set_paint_colour(tuple(int(v) for v in src[y, x, :3]))
            self.tool_buttons["paint"].setChecked(True)
            self.status.setText("Picked colour — now paint with it.")
            return
        erasing = tool == "erase" or (tool == "fill" and self.fill_erase_cb.isChecked())
        if not erasing and self.paint_color is None:
            return
        if not self._edit_stroke:
            self._push_undo()
            self._edit_stroke = True
            self._edit_changed = False
            self._display_result = p.render()
        value = None if erasing else self.paint_color
        h, w = self._display_result.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        if tool == "fill":
            from scipy import ndimage
            rgb = self._display_result[..., :3]
            same = np.all(rgb == rgb[y, x], -1)
            lbl, _n = ndimage.label(same)
            cells = np.argwhere(lbl == lbl[y, x])
        else:
            size = int(self.pixel_brush)
            cells = [(yy, xx) for yy in range(max(0, y - size // 2), min(h, y - size // 2 + size))
                     for xx in range(max(0, x - size // 2), min(w, x - size // 2 + size))]
        shown = p.background if value is None else value
        for yy, xx in cells:
            key = (int(yy), int(xx))
            if p.pixel_edits.get(key, False) != value:
                p.pixel_edits[key] = value
                self._edit_changed = True
            self._display_result[yy, xx, :3] = shown
            self._display_result[yy, xx, 3] = 255
        self.pixel_msg.setText(f"{len(p.pixel_edits)} edited")
        self.res_canvas.set_array(self._display_result)

    def _on_pixel_drag(self, x, y, _mods):
        if not self.pixel_cb.isChecked() or not self._edit_stroke:
            return
        if self.pixel_tool in ("pick", "fill"):
            return
        self._pixel_edit_click(int(x), int(y))

    def _pixel_edit_release(self):
        if getattr(self, "_edit_stroke", False):
            self._edit_stroke = False
            changed, self._edit_changed = self._edit_changed, False
            self._display_result = None
            if changed and self.project is not None:
                self.refresh()

    def _on_pick(self, x, y, mods, from_result: bool = False):
        if self.project is None:
            return
        if isinstance(mods, int):
            mods = Qt.KeyboardModifier(mods)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        if self.pixel_cb.isChecked():
            if not from_result:
                self.status.setText("Pixel edit applies to the Result view (right).")
                return
            self._pixel_edit_click(int(x), int(y))
            return
        if self.project.original_palette:
            self.status.setText("Colours come from the original palette — use From PNG… to choose another source.")
            return
        tol = self.tol_spin.value() / 100.0
        every = self.every_cb.isChecked()
        r = self.project.role(self.active)
        if r is None:
            return
        if alt or self.recolor_cb.isChecked():
            self._push_undo()
            self.project.recolor_region(x, y, tol=tol, role=r.name,
                                         mode="remove" if ctrl else "add", everywhere=every)
            self.refresh()
            return
        mode = "remove" if ctrl else ("add" if shift else "add")
        probe = self.project.click_region(x, y, tol, everywhere=every, eyes=(r.name == "eyes"))
        if not probe.any():
            self.status.setText(f"That is background — click the {r.label.lower()} inside the portrait.")
            return
        self._push_undo()
        if r.count == 0 and mode != "remove":
            free = self.project.role_limit - self.project.used_slots()
            if free > 0:
                r.count = min(2, free)
        self.project.region_from_click(x, y, tol=tol, mode=mode, role=r.name, everywhere=every)
        r = self.project.role(r.name)
        best = None
        if r.count > 0 and r.mask is not None and r.mask.any() and not r.lock:
            cands = self.project.match_ramps(r.name, k=1)
            if cands:
                best = cands[0]
                self.project.set_ramp(r.name, best)
        self.refresh()
        self.status.setText(f"{r.label} region {mode}: selected." + (f" Best ramp {self._ramp_label(best)}." if best else ""))

    def _on_hover(self, x, y):
        if self.project is None or x < 0:
            return
        h, w = self.project.small.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            px = self.project.small[y, x]
            self.status.setText(f"x{x} y{y}  #{px[0]:02x}{px[1]:02x}{px[2]:02x}")

    def _ramp_label(self, ramp):
        pid = str(ramp.get("portrait") or ramp.get("id") or "")
        if ramp.get("source") in ("image", "custom") and ramp.get("label"):
            return str(ramp["label"])
        m = re.match(r"([a-z]+)-r(\d+)-c(\d+)", pid)
        return f"{m.group(1).title()} r{int(m.group(2))} c{int(m.group(3))}" if m else (pid or "?")

    def _deferred(self, label: str, work):
        """Repaint with a busy cursor/status first, then run the (slow) work
        on the next event-loop tick so dropdowns apply without a frozen UI."""
        self.status.setText(label)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QTimer.singleShot(0, lambda: self._finish_deferred(work))

    def _finish_deferred(self, work):
        try:
            work()
        finally:
            QApplication.restoreOverrideCursor()

    def _apply_set(self):
        if self.project is None:
            return
        key = self.set_combo.currentData()
        def work():
            self._push_undo()
            try:
                self.project.set_game(key)
            except Exception as e:
                self.status.setText(f"Could not switch palette set: {e}")
                return
            self.refresh()
            self.status.setText(f"Palette set applied ({key}).")
        self._deferred("Applying palette set…", work)

    def _stray_changed(self, text):
        if self.project is None:
            return
        def work():
            self.project.stray_mode = text
            self.refresh()
            self.status.setText(f"Stray pixels: {text}.")
        self._deferred(f"Applying stray pixels: {text}…", work)

    def _on_custom(self):
        if self.project is None:
            return
        self.project.custom_engine = self.custom_cb.isChecked()
        if self.project.custom_engine and self.project.original_palette is None:
            if self.source_palette is None and self.path:
                self.source_palette = _automatic_palette(self.path, self.src)
            self.project.original_palette = self.source_palette
        def _done_custom():
            self.refresh()
            self.status.setText(f"Custom Engine {'on' if self.project.custom_engine else 'off'}.")
        self._deferred("Applying Custom Engine…", _done_custom)

    def _apply_view_mode(self):
        mode = "fill" if self.fill_btn.isChecked() else "center"
        for cv in (self.src_canvas, self.res_canvas):
            cv.display_mode = mode
            cv.fit()

    def fit_views(self):
        self.src_canvas.fit()
        self.res_canvas.fit()

    # ---- rendering / saving -------------------------------------------
    def refresh(self, fit: bool = False):
        if self.project is None:
            return
        _t0 = time.perf_counter()
        self.count_lbl.setText(f"Colours used: {self.project.used_slots()} / {self.project.role_limit}")
        self._refresh_palette_grid()
        self.src_canvas.set_array(self.project.small, fit=fit)
        result = self.project.render()
        if self.hide_bg0_cb.isChecked():
            result = result.copy()
            bg = np.array(self.project.background[:3], np.uint8)
            result[(result[..., :3] == bg).all(-1), 3] = 0
        self.res_canvas.set_array(result, fit=fit)
        if self.paint_color is None and len(self.project.palette()) > 1:
            self._set_paint_colour(self.project.palette()[1])
        self._draw_paint_swatches()
        _grid_on = self.grid_on_btn.isChecked()
        self.src_canvas.show_grid = _grid_on
        self.res_canvas.show_grid = _grid_on
        self.res_canvas.backdrop = "solid" if self.hide_bg0_cb.isChecked() else "checker-dark"
        self._apply_overlays()
        self.undo_btn.setEnabled(bool(self.undo_stack))
        self.redo_btn.setEnabled(bool(self.redo_stack))
        self.content_changed.emit()
        self.time_lbl.setText(f"Rendered in {(time.perf_counter() - _t0) * 1000:.0f} ms")

    def _edit_palette_color(self, i: int, old):
        """Click a palette swatch to replace that entry's colour."""
        if self.project is None:
            return
        col = QColorDialog.getColor(QColor(*old), self, f"Edit Palette #{i}")
        if not col.isValid():
            return
        new = (col.red(), col.green(), col.blue())
        if new == tuple(old):
            return
        if self.project.original_palette is not None:
            op = self.project.original_palette
            colors = list(op.colors)
            if i >= len(colors):
                return
            colors[i] = new
            full = list(op.full_colors)
            if i < len(full):
                full[i] = new
            self._push_undo()
            self.project.original_palette = fe_portrait.OriginalPalette(
                op.name, tuple(colors), op.omitted, tuple(full))
        else:
            # Mirror palette(): [background, outline, then each role's ramp
            # colours in order, duplicates skipped].
            entries = [("bg", None, None), ("outline", None, None)]
            seen = {tuple(self.project.background), tuple(self.project.outline)}
            for r in self.project.roles:
                for idx, c in enumerate((r.ramp or [])[:max(0, r.count)]):
                    c = tuple(int(v) for v in c[:3])
                    if c in seen:
                        continue
                    seen.add(c)
                    entries.append(("role", r.name, idx))
            entries = entries[:self.project.role_limit]
            if i >= len(entries):
                return
            kind, role_name, idx = entries[i]
            self._push_undo()
            if kind == "bg":
                self.project._background = new
            elif kind == "outline":
                self.project.outline = new
            else:
                self.project.set_ramp_color(role_name, idx, new, snap=False)
        self.refresh()
        self.status.setText(f"Palette #{i} set to #{new[0]:02X}{new[1]:02X}{new[2]:02X}.")

    def _refresh_palette_grid(self):
        """Palette readout: swatch + 'Palette #n' + #RRGGBB, two columns (8 rows for 16)."""
        while self.pal_grid.count():
            item = self.pal_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        pal = THEMES[_current_theme()]
        if self.project is None:
            self.pal_empty.setVisible(True)
            self.pal_widget.setVisible(False)
            return
        self.pal_empty.setVisible(False)
        self.pal_widget.setVisible(True)
        entries = [tuple(int(v) for v in c) for c in self.project.palette()]
        for i, (r, g, b) in enumerate(entries):
            cell = QWidget()
            row = QHBoxLayout(cell)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            swatch = QPushButton()
            swatch.setFixedSize(24, 24)
            swatch.setCursor(Qt.CursorShape.PointingHandCursor)
            swatch.setToolTip(f"Edit Palette #{i}")
            swatch.setStyleSheet(f"background: #{r:02x}{g:02x}{b:02x}; border: 1px solid {pal['BORDER']}; border-radius: 6px; padding: 0;")
            swatch.clicked.connect(lambda _c=False, idx=i, old=(r, g, b): self._edit_palette_color(idx, old))
            row.addWidget(swatch)
            texts = QVBoxLayout()
            texts.setSpacing(0)
            name = QLabel(f"Palette #{i}")
            name.setStyleSheet(f"color: {pal['MUTED']}; font-size: 8pt;")
            hex_lbl = QLabel(f"#{r:02X}{g:02X}{b:02X}")
            hex_lbl.setFont(QFont("Courier New", 9, QFont.Weight.Bold))
            texts.addWidget(name)
            texts.addWidget(hex_lbl)
            row.addLayout(texts)
            row.addStretch(1)
            self.pal_grid.addWidget(cell, i // 2, i % 2)

    def _apply_overlays(self):
        # Region tints belong on the SOURCE view (as in the Tk app); the Result
        # must always show true colours, especially under a source palette.
        self.src_canvas.set_overlay(None)
        self.res_canvas.set_overlay(None)
        if (not self.tint_cb.isChecked() or self.project is None
                or self.project.original_palette is not None):
            return
        h, w = self.project.small.shape[:2]
        ov = np.zeros((h, w, 4), np.uint8)
        tints = [(239, 183, 105), (123, 92, 255), (64, 255, 112), (255, 64, 180), (255, 212, 0), (58, 209, 255)]
        for i, r in enumerate(self.project.roles):
            if r.mask is None:
                continue
            if not self.allmask_cb.isChecked() and r.name != self.active:
                continue
            c = tints[i % len(tints)]
            ov[r.mask] = (*c, 80)
        self.src_canvas.set_overlay(ov)

    def save_png(self):
        if self.project is None:
            return
        suffix = "_custom.png" if self.project.custom_engine else "_fe.png"
        stem = os.path.splitext(os.path.basename(self.path or "portrait"))[0]
        path, _ = QFileDialog.getSaveFileName(self, "Save PNG…", stem + suffix, "PNG (*.png)")
        if path:
            try:
                self.project.export_png(path)
                self.status.setText(f"Saved {os.path.basename(path)} (128×112).")
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not save:\n{path}\n\n{e}")

    def save_palette(self):
        if self.project is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save palette…", "palette.hex",
                                              "Palette (*.hex *.gpl)")
        if path:
            try:
                self.project.save_palette(path)
                self.status.setText(f"Saved palette {os.path.basename(path)}.")
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not save palette:\n{e}")

    def result_array(self):
        return None if self.project is None else self.project.render()


class PreviewPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.parts = None
        self.sheet = None
        self.ex = self.ey = self.mx = self.my = 0
        self.seq: list = []
        self.tick = 0
        self._accum = 0.0
        self.playing = True
        self.timer = None
        self._build()

    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 10)
        left, ll = make_card(self, None)
        add_shadow(left, _current_theme())
        ll.addWidget(QLabel("ANIMATION"))
        self.canvas = ImageCanvas(interactive=False)
        self.canvas.placeholder_text = "No sheet loaded"
        self.canvas.setAcceptDrops(True)
        self.canvas.dropped.connect(self._on_drop)
        ll.addWidget(self.canvas, 1)
        self.state_lbl = QLabel("No sheet loaded — open one or use the cleaner's result.")
        ll.addWidget(self.state_lbl)
        root.addWidget(left, 3)

        side, sl = make_card(self, None)
        add_shadow(side, _current_theme())
        self.follow_cb = QCheckBox("Follow Sprite Cleaner", checked=True)
        self.follow_cb.stateChanged.connect(lambda _s: self.auto_update())
        sl.addWidget(self.follow_cb)
        self.open_btn = QPushButton("Open sheet…")
        self.open_btn.clicked.connect(self.open_dialog)
        self.use_btn = QPushButton("Use cleaner result")
        self.use_btn.clicked.connect(self.use_cleaner)
        fit_button(self.open_btn)
        fit_button(self.use_btn)
        sl.addWidget(self.open_btn)
        sl.addWidget(self.use_btn)
        self.eyes_combo = QComboBox()
        self.eyes_combo.addItems([m.capitalize() for m in fe_preview.EYE_MODES])
        self.eyes_combo.setCurrentText("Blink")
        self.mouth_combo = QComboBox()
        self.mouth_combo.addItems([m.capitalize() for m in fe_preview.MOUTH_MODES])
        self.mouth_combo.setCurrentText("Talk")
        self.smile_cb = QCheckBox("Smiling")
        self.cycle_cb = QCheckBox("Cycle all poses", checked=True)
        self.compare_cb = QCheckBox("Compare (hold still on open frame)")
        for w, key in ((self.eyes_combo, "eyes"), (self.mouth_combo, "mouth")):
            w.currentTextChanged.connect(lambda _t: self._rebuild())
        for w in (self.smile_cb, self.cycle_cb, self.compare_cb):
            w.stateChanged.connect(lambda _s: (self._rebuild(), self._draw()))
        sl.addWidget(QLabel("Eyes"))
        sl.addWidget(self.eyes_combo)
        sl.addWidget(QLabel("Mouth"))
        sl.addWidget(self.mouth_combo)
        sl.addWidget(self.smile_cb)
        sl.addWidget(self.cycle_cb)
        sl.addWidget(self.compare_cb)
        self.play_btn = QPushButton("Pause")
        self.play_btn.setObjectName("Accent")
        self.play_btn.clicked.connect(self._toggle_play)
        self.main.register_icon(self.play_btn, "pause", accent=True)
        fit_button(self.play_btn)
        self.prev_btn = QPushButton("‹ Previous")
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.next_btn = QPushButton("Next ›")
        self.next_btn.clicked.connect(lambda: self._step(1))
        fit_button(self.prev_btn)
        fit_button(self.next_btn)
        prow = QHBoxLayout()
        prow.addWidget(self.prev_btn)
        prow.addWidget(self.play_btn)
        prow.addWidget(self.next_btn)
        sl.addLayout(prow)
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(list(fe_preview.SPEEDS))
        self.speed_combo.setCurrentText("1×")
        sl.addWidget(QLabel("Speed"))
        sl.addWidget(self.speed_combo)
        self.zoom_combo = QComboBox()
        self.zoom_combo.addItems(["Fit", "1×", "3×", "8×"])
        self.zoom_combo.currentTextChanged.connect(lambda _t: self._apply_zoom())
        sl.addWidget(QLabel("Zoom"))
        sl.addWidget(self.zoom_combo)
        self.bg_combo = QComboBox()
        self.bg_combo.addItems(["See-through · dark", "See-through · light", "White", "Black"])
        self.bg_combo.currentTextChanged.connect(lambda t: self._apply_bg(t))
        sl.addWidget(QLabel("Background"))
        sl.addWidget(self.bg_combo)
        sl.addStretch(1)
        root.addWidget(side, 1)
        self.timer = self.main._qtimer(self._on_timer)

    def _on_drop(self, paths):
        if paths:
            try:
                self.set_sheet(fe_preview.as_rgba(fe_image.load_image(paths[0])))
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not open sheet:\n{e}")

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open portrait sheet", "",
                                              "Images (*.png *.jpg *.jpeg *.webp *.gif *.bmp)")
        if path:
            try:
                self.set_sheet(fe_preview.as_rgba(fe_image.load_image(path)))
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not open sheet:\n{e}")

    def auto_update(self):
        """Mirror the Sprite Cleaner's current result (keeps the play tick)."""
        if not self.follow_cb.isChecked():
            return
        arr = self.main.cleaner.result_array()
        if arr is None:
            return
        try:
            parts = fe_preview.split_sheet(arr)
        except Exception:
            return
        self.sheet = arr
        self.parts = parts
        boxes = fe_preview.detect_boxes(parts)
        (self.ex, self.ey, _s1, _f1) = boxes["eyes"]
        (self.mx, self.my, _s2, _f2) = boxes["mouth"]
        self._rebuild()
        if self.seq:
            self.tick %= len(self.seq)
        self._draw()

    def use_cleaner(self):
        arr = self.main.cleaner.result_array()
        if arr is None:
            QMessageBox.information(self, APP_TITLE, "Clean a portrait in Sprite Cleaner first.")
            return
        self.set_sheet(arr)

    def set_sheet(self, arr):
        try:
            self.parts = fe_preview.split_sheet(arr)
        except Exception as e:
            QMessageBox.critical(self, APP_TITLE, f"Not a 128×112 sheet:\n{e}")
            return
        self.sheet = arr
        boxes = fe_preview.detect_boxes(self.parts)
        (self.ex, self.ey, _s1, _f1) = boxes["eyes"]
        (self.mx, self.my, _s2, _f2) = boxes["mouth"]
        self._rebuild()
        self.tick = 0
        self.canvas.set_array(self._frame(), fit=True)
        self.state_lbl.setText("Playing.")

    def _rebuild(self):
        if self.parts is None:
            self.seq = []
            return
        self.seq = fe_preview.tick_sequence(
            self.eyes_combo.currentText().lower(), self.mouth_combo.currentText().lower(),
            self.smile_cb.isChecked(), self.cycle_cb.isChecked())

    def _frame(self):
        if self.parts is None:
            return None
        if self.compare_cb.isChecked():
            e, s, m = 0, int(self.smile_cb.isChecked()), 0
        elif self.seq:
            e, s, m = self.seq[self.tick % len(self.seq)]
        else:
            e, s, m = 0, 0, 0
        return fe_preview.composite(self.parts, (self.ex, self.ey), (self.mx, self.my), e, s, m)

    def _draw(self):
        fr = self._frame()
        if fr is not None:
            self.canvas.set_array(fr)
            st = self.seq[self.tick % len(self.seq)] if self.seq else (0, 0, 0)
            self.state_lbl.setText(fe_preview.describe(st))

    def _on_timer(self):
        if not self.playing or self.parts is None or not self.isVisible():
            return
        speed = self.speed_combo.currentText().replace("×", "")
        try:
            mult = float(speed)
        except ValueError:
            mult = 1.0
        self._accum += mult
        steps = int(self._accum)
        if steps:
            self._accum -= steps
            self.tick = (self.tick + steps) % max(1, len(self.seq))
            self._draw()

    def _toggle_play(self):
        self.playing = not self.playing
        self.play_btn.setText("Play" if not self.playing else "Pause")
        self.play_btn.setIcon(_icon_pixmap("play" if not self.playing else "pause", "#ffffff"))
        fit_button(self.play_btn)

    def _step(self, d):
        if not self.seq:
            return
        self.tick = fe_preview.step_tick(self.seq, self.tick, d)
        self._draw()

    def _apply_zoom(self):
        t = self.zoom_combo.currentText()
        if t == "Fit":
            self.canvas.fit()
            return
        z = float(t.rstrip("×"))
        self.canvas.zoom = z
        if self.canvas._arr is not None:
            h, w = self.canvas._arr.shape[:2]
            self.canvas.ox = (self.canvas.width() - w * z) / 2
            self.canvas.oy = (self.canvas.height() - h * z) / 2
            self.canvas.update()

    def _apply_bg(self, text):
        self.canvas.backdrop = {"See-through · dark": "checker-dark", "See-through · light": "checker-light",
                                "White": "white", "Black": "black"}.get(text, "checker-dark")
        self.canvas.update()


class MakerPage(QWidget):
    def __init__(self, main):
        super().__init__()
        self.main = main
        self.portrait_path = ""
        self.reference_path = ""
        self.result_path = ""
        self._gen_sizes = None
        self._gen_t0 = 0.0
        self._build()
        self.refresh_budget()
        self.refresh_history()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 10)
        bar = QHBoxLayout()
        def _field(label, widget):
            col = QVBoxLayout()
            col.setSpacing(3)
            cap = QLabel(label.upper())
            cap.setObjectName("Caption")
            col.addWidget(cap)
            col.addWidget(widget)
            return col

        bar.setSpacing(14)
        self.key_btn = QPushButton("API key…")
        self.key_btn.clicked.connect(self.key_dialog)
        fit_button(self.key_btn)
        self.key_lbl = QLabel("Gemini key required")
        _key_col = QVBoxLayout()
        _key_col.setSpacing(3)
        _cap = QLabel("API KEY")
        _cap.setObjectName("Caption")
        _key_col.addWidget(_cap)
        _key_col.addWidget(self.key_btn)
        _key_col.addWidget(self.key_lbl)
        bar.addLayout(_key_col)
        self.size_combo = QComboBox()
        self.size_combo.addItems(nb3_client.IMAGE_SIZES)
        self.size_combo.currentTextChanged.connect(lambda _t: self.refresh_budget())
        self.size_combo.setFixedWidth(110)
        bar.addLayout(_field("Output", self.size_combo))
        self.aspect_combo = QComboBox()
        self.aspect_combo.addItems(["Match portrait"] + nb3_client.ASPECT_RATIOS)
        self.aspect_combo.setFixedWidth(180)
        bar.addLayout(_field("Aspect", self.aspect_combo))
        self.think_combo = QComboBox()
        self.think_combo.addItems(["default", "minimal", "medium", "high"])
        self.think_combo.setFixedWidth(140)
        bar.addLayout(_field("Thinking", self.think_combo))
        self.gen_btn = QPushButton("Generate  (Ctrl+Enter)")
        self.gen_btn.setObjectName("Accent")
        self.gen_btn.clicked.connect(self.generate)
        self.main.register_icon(self.gen_btn, "wand", accent=True)
        fit_button(self.gen_btn)
        _gen_col = QVBoxLayout()
        _gen_col.setSpacing(3)
        _gen_col.addWidget(QLabel(""))
        _gen_col.addWidget(self.gen_btn)
        self.elapsed_lbl = QLabel("")
        _gen_col.addWidget(self.elapsed_lbl)
        self._gen_timer = QTimer(self)
        self._gen_timer.timeout.connect(self._tick_elapsed)
        bar.addLayout(_gen_col)
        bar.addStretch(1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        bar.addWidget(self.progress)
        root.addLayout(bar)

        body = QHBoxLayout()
        root.addLayout(body, 1)
        left = QVBoxLayout()
        for name, title, hint in (("portrait", "GBA PORTRAIT", "Drop the GBA portrait sheet here (click to open)"),
                                 ("result", "RESULT", "The generated PNG appears here.")):
            card, lay = make_card(self, None)
            add_shadow(card, _current_theme())
            lay.addWidget(QLabel(title))
            cv = ImageCanvas(interactive=(name == "portrait"))
            cv.setMinimumHeight(260)
            lay.addWidget(cv, 1)
            setattr(self, f"{name}_canvas", cv)
            left.addWidget(card, 1)
            if name == "portrait":
                self.portrait_cv = cv
                opts = QHBoxLayout()
                self.upload_combo = QComboBox()
                self.upload_combo.addItems(list(nb3_tab.UPLOAD_SIZES))
                opts.addWidget(QLabel("Upload"))
                opts.addWidget(self.upload_combo)
                self.pad_cb = QCheckBox("Pad to square", checked=True)
                opts.addWidget(self.pad_cb)
                self.custom_cb = QCheckBox("Custom Engine")
                self.custom_cb.stateChanged.connect(lambda _s: self.main.cleaner.custom_cb.setChecked(self.custom_cb.isChecked()))
                opts.addWidget(self.custom_cb)
                lay.addLayout(opts)
                cv.placeholder_text = "Click or drop the GBA portrait\nsheet here"
                cv.picked.connect(lambda *_a: self.open_dialog("portrait"))
                cv.dropped.connect(lambda paths: paths and self.set_input("portrait", paths[0]))
            else:
                arow = QHBoxLayout()
                self.save_res_btn = QPushButton("Save PNG…")
                self.save_res_btn.clicked.connect(self.save_result_dialog)
                self.main.register_icon(self.save_res_btn, "save")
                self.send_btn = QPushButton("Send to Sprite Cleaner ▶")
                self.send_btn.setObjectName("Accent")
                self.send_btn.clicked.connect(self.send_result)
                self.main.register_icon(self.send_btn, "eraser", accent=True)
                fit_button(self.save_res_btn)
                fit_button(self.send_btn)
                arow.addWidget(self.save_res_btn)
                arow.addWidget(self.send_btn)
                lay.addLayout(arow)
        body.addLayout(left, 1)

        mid = QVBoxLayout()
        refcard, refl = make_card(self, None)
        add_shadow(refcard, _current_theme())
        refl.addWidget(QLabel("FULL-BODY REFERENCE"))
        self.reference_canvas = ImageCanvas()
        self.reference_canvas.setMinimumHeight(260)
        self.reference_canvas.placeholder_text = "Click or drop a full-body\nreference here"
        self.reference_canvas.picked.connect(lambda *_a: self.open_dialog("reference"))
        self.reference_canvas.dropped.connect(lambda paths: paths and self.set_input("reference", paths[0]))
        refl.addWidget(self.reference_canvas, 1)
        mid.addWidget(refcard, 1)
        histcard, histl = make_card(self, None)
        add_shadow(histcard, _current_theme())
        histl.addWidget(QLabel("HISTORY"))
        self.hist_list = QListWidget()
        self.hist_list.itemDoubleClicked.connect(self._hist_open)
        histl.addWidget(self.hist_list, 1)
        mid.addWidget(histcard, 1)
        body.addLayout(mid, 1)

        right, rl = make_card(self, None)
        add_shadow(right, _current_theme())
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Reference", "Description", "Expression"])
        self.mode_combo.currentTextChanged.connect(lambda _t: self._mode_changed())
        rl.addWidget(self.mode_combo)
        self.pdesc = QPlainTextEdit()
        self.pdesc.setPlaceholderText("Portrait description")
        self.pdesc.setFixedHeight(52)
        self.rdesc = QPlainTextEdit()
        self.rdesc.setPlaceholderText("Reference description")
        self.rdesc.setFixedHeight(52)
        self.changes_txt = QPlainTextEdit()
        self.changes_txt.setPlaceholderText("Changes (Reference mode)")
        self.changes_txt.setFixedHeight(90)
        self.expr_combo = QComboBox()
        self.expr_combo.addItems(EXPRESSION_NAMES)
        self.expr_combo.setCurrentText(DEFAULT_EXPRESSION)
        self.cues_txt = QPlainTextEdit(cues_text(DEFAULT_EXPRESSION))
        self.cues_txt.setFixedHeight(110)
        self.head_turn = QComboBox(); self.head_turn.addItems(list(HEAD_TURNS))
        self.head_tilt = QComboBox(); self.head_tilt.addItems(list(HEAD_TILTS))
        self.head_pitch = QComboBox(); self.head_pitch.addItems(list(HEAD_PITCHES))
        self.expr_changes = QPlainTextEdit()
        self.expr_changes.setPlaceholderText("Extra changes (optional)")
        self.expr_changes.setFixedHeight(60)
        self.custom_txt = QPlainTextEdit()
        self.custom_txt.setPlaceholderText("Description prompt (Description mode)")
        self.custom_txt.setFixedHeight(130)
        self.template_txt = QPlainTextEdit(nb3_tab.DEFAULT_TEMPLATE)
        self.template_txt.setFixedHeight(190)
        self.expr_template_txt = QPlainTextEdit(nb3_tab.VARIATION_TEMPLATE)
        self.expr_template_txt.setFixedHeight(190)
        for w in (self.pdesc, self.rdesc, self.changes_txt):
            rl.addWidget(w)
        self._expr_labels = [QLabel("Expression"), QLabel("Cues (editable)"), QLabel("Head position")]
        rl.addWidget(self._expr_labels[0])
        rl.addWidget(self.expr_combo)
        rl.addWidget(self._expr_labels[1])
        rl.addWidget(self.cues_txt)
        rl.addWidget(self._expr_labels[2])
        self._head_rows = []
        for label, combo in (("Turn", self.head_turn), ("Tilt", self.head_tilt), ("Chin", self.head_pitch)):
            hrow = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setFixedWidth(44)
            hrow.addWidget(lbl)
            hrow.addWidget(combo, 1)
            rl.addLayout(hrow)
            self._head_rows.append((lbl, combo))
        for w in (self.expr_changes, self.custom_txt, self.template_txt, self.expr_template_txt):
            rl.addWidget(w)
        self.preview_btn = QPushButton("Preview final…")
        self.preview_btn.clicked.connect(self.preview_prompt)
        rl.addWidget(self.preview_btn)
        body.addWidget(right, 1)
        self._mode_changed()

        bottom = QHBoxLayout()
        self.status = QLabel("Drop the GBA portrait sheet and a reference image, then Generate.")
        bottom.addWidget(self.status, 1)
        self.budget_lbl = QLabel("")
        self.budget_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        self.budget_lbl.mousePressEvent = lambda _e: self.budget_dialog()
        bottom.addWidget(self.budget_lbl)
        root.addLayout(bottom)
        self.setAcceptDrops(True)

    def _mode_changed(self):
        mode = self.mode_combo.currentText()
        for w in (self.pdesc, self.rdesc, self.changes_txt):
            w.setVisible(mode == "Reference")
        for w in (self.expr_combo, self.cues_txt, self.head_turn, self.head_tilt, self.head_pitch,
                  self.expr_changes, self.expr_template_txt):
            w.setVisible(mode == "Expression")
        for lbl in getattr(self, "_expr_labels", []):
            lbl.setVisible(mode == "Expression")
        for lbl, _combo in getattr(self, "_head_rows", []):
            lbl.setVisible(mode == "Expression")
        self.custom_txt.setVisible(mode == "Description")
        self.template_txt.setVisible(mode == "Reference")
        self.reference_canvas.setVisible(mode == "Reference")

    # ---- inputs -------------------------------------------------------
    def open_dialog(self, which):
        path, _ = QFileDialog.getOpenFileName(self, f"Open {which} image", "",
                                              "Images (*.png *.jpg *.jpeg *.webp *.gif *.bmp)")
        if path:
            self.set_input(which, path)

    def set_input(self, which, path):
        arr = None
        if path:
            try:
                arr = fe_image.load_image(path)
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not open image:\n{e}")
                return
        if which == "portrait":
            self.portrait_path = path
            self.portrait_canvas.set_array(arr, fit=True)
        else:
            self.reference_path = path
            self.reference_canvas.set_array(arr, fit=True)
        self.status.setText(f"{which.capitalize()}: {os.path.basename(path)}" if path else "Cleared.")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        imgs = [p for p in paths if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))]
        if len(imgs) >= 2:
            self.set_input("portrait", imgs[0])
            self.set_input("reference", imgs[1])
        elif len(imgs) == 1:
            self.set_input("portrait" if not self.portrait_path else "reference", imgs[0])
        e.acceptProposedAction()

    # ---- budget -------------------------------------------------------
    def _sizes(self):
        if self._gen_sizes is None:
            out = nb3_tab.OUT_DIR
            try:
                files = [f for f in os.listdir(out) if f.lower().endswith(".png") and not re.search(r"_alt\d+\.png$", f, re.I)]
            except OSError:
                files = []
            self._gen_sizes = [nb3_tab.read_meta(os.path.join(out, f)).get("size") for f in sorted(files)]
        return self._gen_sizes

    def refresh_budget(self):
        try:
            s = nb3_tab.load_settings()
            est = nb3_tab.estimate_generations(self._sizes(), s.get("gen_budget_usd", 0.0),
                                               self.size_combo.currentText())
            self.budget_lbl.setText(nb3_tab.format_generation_estimate(est))
        except Exception:
            self.budget_lbl.setText("")

    def budget_dialog(self):
        s = nb3_tab.load_settings()
        cur = s.get("gen_budget_usd", 0.0)
        text, ok = QInputDialog.getText(self, "Generation budget",
                                        "Budget in USD (blank/0 = no budget). Click the estimate again to change it:",
                                        text="" if not cur else f"{cur:.2f}")
        if not ok:
            return
        try:
            budget = float(text.strip().lstrip("$").replace(",", "")) if text.strip() else 0.0
            if budget < 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, APP_TITLE, "Enter a dollar amount (or leave blank).")
            return
        s["gen_budget_usd"] = budget
        nb3_tab.save_settings(s)
        self.refresh_budget()

    # ---- generation ---------------------------------------------------
    def _prompt(self):
        mode = self.mode_combo.currentText().lower()
        custom = self.main.cleaner.custom_cb.isChecked()
        if mode == "expression":
            return nb3_tab.compose_prompt(
                self.expr_template_txt.toPlainText(), "", "", self.expr_changes.toPlainText(), custom,
                expression=self.expr_combo.currentText(), cues=self.cues_txt.toPlainText(),
                head=head_text(self.head_turn.currentText(), self.head_tilt.currentText(),
                               self.head_pitch.currentText()))
        if mode == "description":
            return self.custom_txt.toPlainText().strip()
        return nb3_tab.compose_prompt(self.template_txt.toPlainText(),
                                      self.pdesc.toPlainText(), self.rdesc.toPlainText(),
                                      self.changes_txt.toPlainText(), custom)

    def preview_prompt(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("Final prompt")
        lay = QVBoxLayout(dlg)
        txt = QPlainTextEdit(self._prompt())
        txt.setReadOnly(True)
        lay.addWidget(txt)
        copy_btn = QPushButton("Copy prompt")
        copy_btn.clicked.connect(lambda: (QGuiApplication.clipboard().setText(self._prompt()),
                                          self.status.setText("Prompt copied to the clipboard.")))
        lay.addWidget(copy_btn)
        dlg.resize(640, 420)
        dlg.exec()

    def key_dialog(self):
        from PySide6.QtWidgets import QLineEdit as _LE
        text, ok = QInputDialog.getText(self, "Gemini API key", "Paste your Gemini API key (stored on this PC only):",
                                        echo=_LE.EchoMode.Password)
        if ok and text.strip():
            try:
                nb3_client.save_api_key(text)
                self.refresh_key_status()
                self.status.setText("API key saved.")
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not save key:\n{e}")

    def refresh_key_status(self):
        key, _src = nb3_client.load_api_key()
        self.key_lbl.setText(f"Key {nb3_client.mask_key(key)}" if key else "Gemini key required")

    def generate(self):
        key, _src = nb3_client.load_api_key()
        if not key:
            self.status.setText("Set a Gemini API key first (API key…).")
            self.key_dialog()
            return
        mode = self.mode_combo.currentText().lower()
        if not self.portrait_path:
            QMessageBox.information(self, APP_TITLE, "Open the GBA portrait sheet first.")
            return
        prompt = self._prompt()
        if not prompt:
            QMessageBox.information(self, APP_TITLE, "The prompt is empty.")
            return
        size = self.size_combo.currentText()
        aspect = None if self.aspect_combo.currentText() == "Match portrait" else self.aspect_combo.currentText()
        think = None if self.think_combo.currentText() == "default" else self.think_combo.currentText()
        ppath, rpath = self.portrait_path, ("" if mode != "reference" else self.reference_path)
        meta = {"model": nb3_client.MODEL, "prompt": prompt, "portrait": ppath, "reference": rpath,
                "custom_engine": self.main.cleaner.custom_cb.isChecked(), "prompt_mode": mode,
                "size": size, "aspect": aspect or "match", "thinking": think or "default"}

        def job():
            imgs = [(nb3_tab.PORTRAIT_LABEL, *nb3_client.encode_image_file(ppath))]
            if rpath:
                imgs.append((nb3_tab.REFERENCE_LABEL, *nb3_client.encode_image_file(rpath)))
            res = nb3_client.generate(key, prompt, imgs, aspect_ratio=aspect, image_size=size,
                                      thinking_level=think)
            return nb3_tab.save_result(res, meta)

        self.gen_btn.setEnabled(False)
        self.progress.setVisible(True)
        self._gen_t0 = time.perf_counter()
        self.elapsed_lbl.setText("0s")
        self._gen_timer.start(200)
        self.status.setText(f"Generating {nb3_client.MODEL} ({size})… this usually takes 30–90 s.")

        def done(r):
            path, res = r
            self._gen_timer.stop()
            self.elapsed_lbl.setText(f"{time.perf_counter() - self._gen_t0:.0f}s")
            self.gen_btn.setEnabled(True)
            self.progress.setVisible(False)
            self.result_path = path
            try:
                self.result_canvas.set_array(fe_image.load_image(path), fit=True)
            except Exception:
                pass
            self.refresh_history()
            self.refresh_budget()
            self.status.setText(f"Done in {res.elapsed:.0f} s — saved {os.path.basename(path)}")

        def failed(tb):
            self._gen_timer.stop()
            self.elapsed_lbl.setText(f"{time.perf_counter() - self._gen_t0:.0f}s")
            self.gen_btn.setEnabled(True)
            self.progress.setVisible(False)
            first = tb.strip().splitlines()[-1] if tb.strip() else "error"
            self.status.setText(f"Generation failed: {first}")
            QMessageBox.critical(self, APP_TITLE, tb[-1200:])

        run_async(job, done, failed)

    def _tick_elapsed(self):
        self.elapsed_lbl.setText(f"{time.perf_counter() - self._gen_t0:.0f}s")

    def refresh_history(self):
        self._gen_sizes = None
        self.hist_list.clear()
        try:
            files = [os.path.join(nb3_tab.OUT_DIR, f) for f in os.listdir(nb3_tab.OUT_DIR) if f.lower().endswith(".png")]
        except OSError:
            files = []
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        self._hist_files = files[:60]
        for f in self._hist_files:
            self.hist_list.addItem(time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(f))) + "  " + os.path.basename(f))

    def _hist_open(self, item):
        row = self.hist_list.row(item)
        if 0 <= row < len(getattr(self, "_hist_files", [])):
            self.result_path = self._hist_files[row]
            try:
                self.result_canvas.set_array(fe_image.load_image(self.result_path), fit=True)
            except Exception:
                pass

    def save_result_dialog(self):
        if not self.result_path:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save PNG…", os.path.basename(self.result_path), "PNG (*.png)")
        if path and os.path.abspath(path) != os.path.abspath(self.result_path):
            try:
                with open(self.result_path, "rb") as a, open(path, "wb") as b:
                    b.write(a.read())
                self.status.setText(f"Saved {os.path.basename(path)}.")
            except Exception as e:
                QMessageBox.critical(self, APP_TITLE, f"Could not save:\n{e}")

    def send_result(self):
        if not self.result_path:
            QMessageBox.information(self, APP_TITLE, "No result selected yet.")
            return
        self.main.show_page("cleaner")
        self.main.cleaner.open_path(self.result_path)



class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.setMinimumSize(760, 520)
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self._hover_cursor = None
        self._resize_edges = None
        self._resize_start = None
        self._resize_pos = None
        self._move_offset = None
        geo = SETTINGS.value("geometry", None)
        if geo:
            self.restoreGeometry(geo)
        else:
            self.resize(1440, 880)
        self._theme = _theme_pref()
        _current_theme._mode = self._theme
        self._icon_buttons: list = []
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 6)
        root.setSpacing(8)
        header = QHBoxLayout()
        self.title_lbl = QLabel("FE Portrait Maker")
        self.title_lbl.setStyleSheet("font-size: 15pt; font-weight: 800;")
        header.addWidget(self.title_lbl)
        header.addStretch(1)
        # icon tab tiles
        track = QFrame()
        track.setObjectName("Track")
        tl = QHBoxLayout(track)
        tl.setContentsMargins(4, 4, 4, 4)
        tl.setSpacing(4)
        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)
        self.tab_btns = {}
        _tabs = (("portrait", "Portrait Maker", "wand"),
                 ("cleaner", "Sprite Cleaner", "eraser"),
                 ("preview", "Preview", "play"))
        _fm = QFontMetrics(QFont(FONT_FAMILY, 10))
        _tab_w = max(_fm.horizontalAdvance(l) for _k, l, _i in _tabs) + 44
        for key, label, icon in _tabs:
            b = QToolButton()
            b.setObjectName("TabTile")
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setIconSize(QSize(28, 28))
            b.setMinimumWidth(_tab_w)
            b.setMinimumHeight(58)
            b.setText(label)
            b.toggled.connect(lambda on, k=key: on and self.show_page(k))
            self.tab_group.addButton(b)
            self.tab_btns[key] = (b, icon)
            tl.addWidget(b)
        self._tab_track = track
        header.addWidget(track)
        header.addStretch(1)
        # theme segmented
        seg_track = QFrame()
        seg_track.setObjectName("Track")
        sl = QHBoxLayout(seg_track)
        sl.setContentsMargins(4, 4, 4, 4)
        sl.setSpacing(4)
        self.theme_group = QButtonGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_btns = {}
        _seg_w = max(_fm.horizontalAdvance(x) for x in ("Light", "Dark")) + 34
        for mode, label in (("light", "Light"), ("dark", "Dark")):
            b = QToolButton()
            b.setObjectName("SegBtn")
            b.setText(label)
            b.setMinimumWidth(_seg_w)
            b.setCheckable(True)
            b.toggled.connect(lambda on, m=mode: on and self.set_theme(m))
            self.theme_group.addButton(b)
            self.theme_btns[mode] = b
            sl.addWidget(b)
        self._seg_track = seg_track
        header.addWidget(seg_track)
        win_box = QHBoxLayout()
        win_box.setSpacing(4)
        self._win_min_btn = QPushButton()
        self._win_min_btn.setObjectName("WinBtn")
        self._win_min_btn.setFixedSize(46, 36)
        self._win_min_btn.setToolTip("Minimize")
        self._win_min_btn.clicked.connect(self.showMinimized)
        self._win_max_btn = QPushButton()
        self._win_max_btn.setObjectName("WinBtn")
        self._win_max_btn.setFixedSize(46, 36)
        self._win_max_btn.setToolTip("Maximize / restore")
        self._win_max_btn.clicked.connect(self._toggle_max)
        self._win_close_btn = QPushButton()
        self._win_close_btn.setObjectName("WinClose")
        self._win_close_btn.setFixedSize(46, 36)
        self._win_close_btn.setToolTip("Close")
        self._win_close_btn.clicked.connect(self.close)
        for _b in (self._win_min_btn, self._win_max_btn, self._win_close_btn):
            _b.setIconSize(QSize(18, 18))
            win_box.addWidget(_b)
        _fg = THEMES[self._theme]["FG"]
        self._win_min_btn.setIcon(_icon_pixmap("min", _fg))
        self._win_close_btn.setIcon(_icon_pixmap("close", _fg))
        header.addLayout(win_box)
        root.addLayout(header)

        self.stack = QStackedWidget()
        self._timers = []
        self.cleaner = CleanerPage(self)
        self.maker = MakerPage(self)
        self.preview = PreviewPage(self)
        for page in (self.maker, self.cleaner, self.preview):
            self.stack.addWidget(page)
        root.addWidget(self.stack, 1)
        self._pages = {"portrait": self.maker, "cleaner": self.cleaner, "preview": self.preview}
        saved_tab = SETTINGS.value("tab", "portrait" if nb3_client.load_api_key()[0] else "cleaner")
        self.show_page(saved_tab if saved_tab in self._pages else "cleaner")
        self.cleaner.content_changed.connect(self.preview.auto_update)
        self._sync_max_icon()
        QApplication.instance().installEventFilter(self)
        self.set_theme(self._theme, save=False)

    def register_icon(self, btn, kind: str, accent: bool = False):
        """Attach a glyph icon to a button; recoloured on theme change."""
        self._icon_buttons.append((btn, kind, accent))
        pal = THEMES[self._theme]
        btn.setIcon(_icon_pixmap(kind, "#ffffff" if accent else pal["FG"]))
        btn.setIconSize(QSize(18, 18))

    def _sync_max_icon(self):
        kind = "restore" if self.isMaximized() else "max"
        self._win_max_btn.setIcon(_icon_pixmap(kind, THEMES[_current_theme()]["FG"]))

    def _toggle_max(self):
        self.showNormal() if self.isMaximized() else self.showMaximized()

    def _resize_edges_at(self, local):
        w, h = self.frameGeometry().width(), self.frameGeometry().height()
        edges = Qt.Edges(0)
        if local.x() < 10:
            edges |= Qt.Edge.LeftEdge
        elif local.x() >= w - 10:
            edges |= Qt.Edge.RightEdge
        if local.y() < 10:
            edges |= Qt.Edge.TopEdge
        elif local.y() >= h - 10:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _set_hover_cursor(self, shape):
        # App-level override cursor: guarantees the resize affordance shows
        # even over child widgets that set their own cursors.
        if shape == self._hover_cursor:
            return
        if self._hover_cursor is not None:
            QApplication.restoreOverrideCursor()
        self._hover_cursor = shape
        if shape is not None:
            QApplication.setOverrideCursor(shape)

    def _is_drag_widget(self, watched):
        return watched is self.title_lbl or watched is self._tab_track or watched is self._seg_track

    _INTERACTIVE = {"QPushButton", "QToolButton", "QComboBox", "QSpinBox", "QDoubleSpinBox",
                    "QListWidget", "QListView", "QPlainTextEdit", "QTextEdit", "QLineEdit",
                    "QScrollBar", "QSlider", "QTabBar", "QCheckBox", "QRadioButton", "QSplitterHandle"}

    def _header_bottom(self) -> int:
        try:
            return self._tab_track.mapTo(self, self._tab_track.rect().bottomLeft()).y()
        except Exception:
            return 76

    def _in_header_drag_area(self, watched, local) -> bool:
        if type(watched).__name__ in self._INTERACTIVE:
            return False
        return self._is_drag_widget(watched) or local.y() <= self._header_bottom()

    def eventFilter(self, watched, event):
        from PySide6.QtCore import QEvent, QPoint
        if not isinstance(watched, QWidget) or watched.window() is not self:
            return False
        etype = event.type()
        if etype == QEvent.Type.WindowStateChange:
            self._sync_max_icon()
            return False
        if etype == QEvent.Type.Leave:
            self._set_hover_cursor(None)
            return False
        if etype in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease,
                     QEvent.Type.MouseMove, QEvent.Type.MouseButtonDblClick):
            gpos = event.globalPosition().toPoint()
            local = gpos - self.frameGeometry().topLeft()
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                if watched in (self._win_min_btn, self._win_max_btn, self._win_close_btn):
                    return False
                edges = self._resize_edges_at(local)
                if edges and not self.isMaximized():
                    self._set_hover_cursor(None)
                    handle = self.windowHandle()
                    if handle is not None and handle.startSystemResize(edges):
                        return True
                    self._resize_edges = edges
                    self._resize_start = self.geometry()
                    self._resize_pos = gpos
                    return True
                if self._in_header_drag_area(watched, local):
                    handle = self.windowHandle()
                    if handle is not None and handle.startSystemMove():
                        return True
                    self._move_offset = local
                    return True
            elif etype == QEvent.Type.MouseButtonDblClick:
                if self._in_header_drag_area(watched, local):
                    self._toggle_max()
                    return True
            elif etype == QEvent.Type.MouseMove:
                if self._resize_edges is not None and self._resize_start is not None:
                    g = QRect(self._resize_start)
                    d = gpos - self._resize_pos
                    min_w, min_h = self.minimumWidth(), self.minimumHeight()
                    if self._resize_edges & Qt.Edge.LeftEdge:
                        g.setLeft(max(g.right() - min_w + 1, min(g.left() + d.x(), g.right())))
                    if self._resize_edges & Qt.Edge.RightEdge:
                        g.setRight(max(g.left() + min_w - 1, g.right() + d.x()))
                    if self._resize_edges & Qt.Edge.TopEdge:
                        g.setTop(max(g.bottom() - min_h + 1, min(g.top() + d.y(), g.bottom())))
                    if self._resize_edges & Qt.Edge.BottomEdge:
                        g.setBottom(max(g.top() + min_h - 1, g.bottom() + d.y()))
                    self.setGeometry(g)
                    return True
                if self._move_offset is not None:
                    self.move(gpos - self._move_offset)
                    return True
                if event.buttons() == Qt.MouseButton.NoButton and not self.isMaximized():
                    edges = self._resize_edges_at(local)
                    shape = None
                    if edges:
                        horiz = (Qt.Edge.LeftEdge | Qt.Edge.RightEdge)
                        vert = (Qt.Edge.TopEdge | Qt.Edge.BottomEdge)
                        if edges & horiz and edges & vert:
                            shape = (Qt.CursorShape.SizeFDiagCursor
                                     if (edges & Qt.Edge.RightEdge and edges & Qt.Edge.TopEdge)
                                     or (edges & Qt.Edge.LeftEdge and edges & Qt.Edge.BottomEdge)
                                     else Qt.CursorShape.SizeBDiagCursor)
                        elif edges & horiz:
                            shape = Qt.CursorShape.SizeHorCursor
                        else:
                            shape = Qt.CursorShape.SizeVerCursor
                    if shape is None and local.y() <= self._header_bottom() \
                            and type(watched).__name__ not in self._INTERACTIVE:
                        shape = Qt.CursorShape.SizeAllCursor
                    self._set_hover_cursor(shape)
                elif event.buttons() != Qt.MouseButton.NoButton:
                    self._set_hover_cursor(None)
            elif etype == QEvent.Type.MouseButtonRelease:
                if self._resize_edges is not None or self._move_offset is not None:
                    self._resize_edges = self._resize_start = self._resize_pos = self._move_offset = None
                    return True
        return False

    def _qtimer(self, fn):
        from PySide6.QtCore import QTimer
        t = QTimer(self)
        t.timeout.connect(fn)
        t.start(16)
        self._timers.append(t)
        return t

    def show_page(self, key: str):
        page = self._pages[key]
        self.stack.setCurrentWidget(page)
        btn, _icon = self.tab_btns[key]
        btn.setChecked(True)
        SETTINGS.setValue("tab", key)
        if key == "preview":
            self.preview.auto_update()
            self.preview._rebuild()
            self.preview._draw()

    def set_theme(self, mode: str, save: bool = True):
        if mode not in THEMES:
            return
        self._theme = mode
        _current_theme._mode = mode
        pal = THEMES[mode]
        QApplication.instance().setStyleSheet(build_qss(pal))
        cur_key = next((k for k, pg in self._pages.items() if pg is self.stack.currentWidget()), None)
        for key, (btn, icon) in self.tab_btns.items():
            btn.setIcon(_icon_pixmap(icon, pal["FG"] if key == cur_key else pal["MUTED"]))
        for m, b in self.theme_btns.items():
            b.setChecked(m == mode)
        for btn, kind, accent in getattr(self, "_icon_buttons", []):
            btn.setIcon(_icon_pixmap(kind, "#ffffff" if accent else pal["FG"]))
        self._win_min_btn.setIcon(_icon_pixmap("min", pal["FG"]))
        self._win_close_btn.setIcon(_icon_pixmap("close", pal["FG"]))
        self._sync_max_icon()
        for card in self.findChildren(Card):
            add_shadow(card, mode)
        self.maker.refresh_budget()
        if getattr(self, "cleaner", None) is not None:
            self.cleaner._refresh_palette_grid()
        if save:
            _save_theme(mode)

    def closeEvent(self, e):
        SETTINGS.setValue("geometry", self.saveGeometry())
        s = nb3_tab.load_settings()
        s["gen_budget_usd"] = s.get("gen_budget_usd", 0.0)
        super().closeEvent(e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_O and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.cleaner.open_dialog()
            return
        if e.key() == Qt.Key.Key_Return and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.maker.generate()
            return
        if e.key() == Qt.Key.Key_F1:
            QMessageBox.information(self, APP_TITLE,
                                    "Cleaner: open an image, click regions role by role, save PNG.\n"
                                    "Portrait Maker: set an API key, describe the edit, Generate (paid).\n"
                                    "Preview: animated blink/talk check of the cleaned sheet.")
            return
        super().keyPressEvent(e)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        imgs = [p for p in paths if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"))]
        if imgs:
            self.show_page("cleaner")
            self.cleaner.open_path(imgs[0])
        e.acceptProposedAction()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont(FONT_FAMILY, 10))
    win = MainWindow()
    if len(sys.argv) > 1 and sys.argv[1].strip():
        win.show_page("cleaner")
        win.cleaner.open_path(sys.argv[1])
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
