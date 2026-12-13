"""Desktop client. Server address is configured through SERVER_URL, not in the UI."""

import io, os, sys, json, zipfile, uuid, re, time, hashlib
from pathlib import Path
import numpy as np
import cv2
import requests
import math
from PyQt5.QtCore import (
    Qt,
    QThread,
    pyqtSignal,
    QTimer,
    QPointF,
    QRectF,
    QTranslator,
    QLibraryInfo,
)
from PyQt5.QtGui import QPainter, QImage, QColor, QPen, QPolygonF, QKeySequence, QBrush
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QAbstractItemView,
    QMessageBox,
    QFileDialog,
    QSlider,
    QTextEdit,
    QSpinBox,
    QCheckBox,
    QTableWidget,
    QTableWidgetItem,
    QSplitter,
    QInputDialog,
    QStackedWidget,
    QScrollBar,
    QSizePolicy,
    QGridLayout,
    QRadioButton,
    QButtonGroup,
    QGroupBox,
    QShortcut,
    QTreeWidget,
    QTreeWidgetItem,
    QComboBox,
    QFrame,
    QHeaderView,
)

from PyQt5.QtCore import QSize, QEvent
from PyQt5.QtGui import QPixmap, QIcon

SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:8000").strip().rstrip("/")

CLIENT_SESSION = uuid.uuid4().hex

LABELS = ["Печень без опухоли", "Печень с опухолью", "Опухоль", "Доля опухоли"]
KEYS = ["healthy", "total", "tumor", "percent"]


def calc(mask, spacing):
    k = float(np.prod(spacing)) / 1000
    h = np.count_nonzero(mask == 1) * k
    t = np.count_nonzero(mask == 2) * k
    return dict(
        healthy=h,
        total=h + t,
        tumor=t,
        percent=float(t / (h + t) * 100) if h + t else None,
    )


def fmt(x):
    return "–" if x is None else f"{x:.3f}"


def summary(info, mask):
    if not info["has_mask"]:
        return "Маска ещё не получена."
    m = calc(mask, info["metadata"]["spacing"])
    return "\n".join(
        f"{n}: {fmt(m[k])} " + ("%" if k == "percent" else "см³")
        for n, k in zip(LABELS, KEYS)
    )


def unpack(content):
    with np.load(io.BytesIO(content), allow_pickle=False) as z:
        return z["volume"].copy(), z["mask"].copy(), json.loads(str(z["info"].item()))


def http(base, method, path, **kwargs):
    headers = dict(kwargs.pop("headers", {}))
    headers["X-Client-Session"] = CLIENT_SESSION
    kwargs["headers"] = headers
    r = requests.request(
        method,
        base.rstrip("/") + path,
        timeout=kwargs.pop("timeout", (8, 600)),
        **kwargs,
    )
    if not r.ok:
        try:
            msg = r.json().get("detail", r.text)
        except Exception:
            msg = r.text
        raise RuntimeError(f"HTTP {r.status_code}: {msg}")
    return r


def series_base(src: Path):
    """Имя серии: файл КТ без расширения (NIfTI) или имя папки (DICOM)."""
    n = src.name
    if n.lower().endswith(".nii.gz"):
        return n[:-7]
    if n.lower().endswith(".nii"):
        return n[:-4]
    return src.parent.name or "ct_series"


def find_mask(src: Path):
    """Ищет рядом с КТ файл mask_{имя серии}; нет файла – возвращает None."""
    base = series_base(src)
    nifti = src.name.lower().endswith((".nii", ".nii.gz"))
    folders = [src.parent] if nifti else [src.parent, src.parent.parent]
    names = ([f"mask_{src.name}"] if nifti else []) + [
        f"mask_{base}.nii.gz",
        f"mask_{base}.nii",
    ]
    for folder in folders:
        for name in names:
            p = folder / name
            if p.is_file():
                return p
    return None


def mask_part_for(src: Path):
    try:
        seg = find_mask(src)
        return {"mask": (seg.name, seg.read_bytes())} if seg else {}
    except OSError:
        return {}


def collect_dicom_series(selected):
    try:
        import pydicom
    except ImportError as e:
        raise RuntimeError(
            "Для DICOM установите зависимость в окружении клиента: python -m pip install pydicom"
        ) from e
    tags = [
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "ImagePositionPatient",
        "ImageOrientationPatient",
        "NumberOfFrames",
    ]
    try:
        chosen = pydicom.dcmread(
            str(selected), stop_before_pixels=True, specific_tags=tags
        )
    except Exception as e:
        raise ValueError(
            "Выбранный файл не распознан как DICOM. Для NIfTI используйте .nii или .nii.gz."
        ) from e
    uid = str(getattr(chosen, "SeriesInstanceUID", ""))
    if not uid:
        raise ValueError("В выбранном файле отсутствует SeriesInstanceUID.")
    if int(getattr(chosen, "NumberOfFrames", 1)) != 1:
        raise ValueError("Multiframe DICOM пока не поддерживается сервером.")
    matching = []
    seen = set()
    for file in sorted(selected.parent.iterdir()):
        if not file.is_file():
            continue
        try:
            d = pydicom.dcmread(str(file), stop_before_pixels=True, specific_tags=tags)
        except Exception:
            continue
        if str(getattr(d, "SeriesInstanceUID", "")) != uid:
            continue
        if int(getattr(d, "NumberOfFrames", 1)) != 1:
            raise ValueError(
                "В серии есть multiframe DICOM; формат пока не поддерживается."
            )
        if not hasattr(d, "ImagePositionPatient") or not hasattr(
            d, "ImageOrientationPatient"
        ):
            continue
        sop = str(getattr(d, "SOPInstanceUID", ""))
        if sop and sop in seen:
            raise ValueError(
                "В папке есть дубликаты SOPInstanceUID. Удалите дубликаты из папки серии."
            )
        if sop:
            seen.add(sop)
        matching.append(file)
    if len(matching) < 2:
        raise ValueError(
            "В этой папке не найдена обычная DICOM-серия из двух и более срезов. Файлы серии должны лежать в одной папке."
        )
    return matching


class Task(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.result.emit(self.fn())
        except Exception as e:
            self.error.emit(str(e))


class Orientation:
    """Only lossless in-plane flips/transposition. Never applied to model input."""

    def __init__(self, meta):
        d = np.array(meta["direction"]).reshape(3, 3)
        target = np.zeros((3, 3))
        dominant = np.argmax(abs(d), axis=0)
        for i, j in enumerate(dominant):
            target[j, i] = np.sign(d[j, i])
        self.known = (
            len(set(dominant)) == 3
            and np.allclose(d, target, atol=1e-4)
            and dominant[2] == 2
        )
        self.transpose = False
        self.fx = False
        self.fy = False
        sp = meta["spacing"]
        self.px = sp[0]
        self.py = sp[1]
        if self.known:
            self.transpose = dominant[0] == 1
            ix = 1 if self.transpose else 0
            iy = 0 if self.transpose else 1
            self.fx = d[0, ix] < 0
            self.fy = d[1, iy] < 0
            self.px = sp[ix]
            self.py = sp[iy]

    def forward(self, a):
        if self.transpose:
            a = a.T
        if self.fx:
            a = a[:, ::-1]
        if self.fy:
            a = a[::-1, :]
        return np.ascontiguousarray(a)

    def inverse(self, a):
        if self.fy:
            a = a[::-1, :]
        if self.fx:
            a = a[:, ::-1]
        if self.transpose:
            a = a.T
        return np.ascontiguousarray(a)


class Canvas(QWidget):
    navigation = pyqtSignal(object)

    def __init__(self, panel, overlay):
        super().__init__()
        self.panel = panel
        self.overlay = overlay
        self.setMinimumSize(230, 230)
        self.zoom = 1.0
        self.pan = QPointF()
        self.last = None
        self.active = False
        self.point = None
        self.cursor_position = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.scroller = None

    def mapping(self):
        p = self.panel
        a = p.orientation.forward(p.volume[p.index])
        h, w = a.shape
        px = p.orientation.px
        py = p.orientation.py
        fit = min(
            max(1, self.width() - 6) / (w * px), max(1, self.height() - 30) / (h * py)
        )
        sx = fit * self.zoom * px
        sy = fit * self.zoom * py
        return (
            QPointF((self.width() - w * sx) / 2, (self.height() - h * sy) / 2)
            + self.pan,
            sx,
            sy,
            w,
            h,
        )

    def image_pos(self, pos):
        o, sx, sy, w, h = self.mapping()
        return QPointF((pos.x() - o.x()) / sx, (pos.y() - o.y()) / sy)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        panel = self.panel
        a = panel.orientation.forward(panel.volume[panel.index])
        gray = (np.clip((a + 150) / 400, 0, 1) * 255).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        if self.overlay and panel.visible_mask and panel.info["has_mask"]:
            m = panel.orientation.forward(panel.mask[panel.index])
            for cls, color in [(1, [0, 255, 0]), (2, [255, 0, 0])]:
                sel = m == cls
                rgb[sel] = (0.55 * rgb[sel] + 0.45 * np.array(color)).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb)
        h, w = gray.shape
        img = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        o, sx, sy, _, _ = self.mapping()
        p.drawImage(QRectF(o.x(), o.y(), w * sx, h * sy), img)
        if panel.editor and panel.editor.points is not None:
            pts = panel.editor.points
            poly = QPolygonF([QPointF(o.x() + x * sx, o.y() + y * sy) for x, y in pts])
            p.setPen(QPen(QColor("yellow"), 2))
            if panel.editor.polygon_closed:
                p.drawPolygon(poly)
            else:
                p.drawPolyline(poly)
            for pt in poly:
                p.drawEllipse(pt, 4, 4)
        if (
            panel.editor
            and panel.editor.tool_index() == 0
            and self.cursor_position is not None
        ):
            x, y = self.cursor_position.x(), self.cursor_position.y()
            if 0 <= x < w and 0 <= y < h:
                center = QPointF(o.x() + x * sx, o.y() + y * sy)
                radius = panel.editor.radius.value()
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(0, 0, 0, 210), 3))
                p.drawEllipse(center, radius * sx, radius * sy)
                p.setPen(QPen(QColor(255, 255, 255, 230), 1))
                p.drawEllipse(center, radius * sx, radius * sy)
        p.setPen(Qt.white)
        if panel.orientation.known:
            p.drawText(self.width() // 2, 16, "A")
            p.drawText(self.width() // 2, self.height() - 5, "P")
            p.drawText(4, self.height() // 2, "R")
            p.drawText(self.width() - 15, self.height() // 2, "L")
        else:
            p.drawText(8, 18, "Исходная плоскость: ориентация НЕ стандартизована")
        p.end()

    def mousePressEvent(self, e):
        self.setFocus(Qt.MouseFocusReason)
        if self.panel.editor and self.panel.editor.tool_index() == 0:
            self.cursor_position = self.image_pos(e.pos())
            self.update()
        if e.button() == Qt.RightButton:
            self.last = e.globalPos()
            self.setCursor(Qt.ClosedHandCursor)
            e.accept()
            return
        editor = self.panel.editor
        if e.button() != Qt.LeftButton or not editor:
            return
        position = self.image_pos(e.pos())
        x, y = position.x(), position.y()
        h, w = editor.display_mask().shape
        if not (0 <= x < w and 0 <= y < h):
            return
        if editor.tool_index() == 1:
            if not editor.polygon_closed:
                editor.add_vertex(x, y)
            elif editor.points is not None:
                origin, sx, sy, _, _ = self.mapping()
                screen = np.array(
                    [
                        [origin.x() + p[0] * sx, origin.y() + p[1] * sy]
                        for p in editor.points
                    ]
                )
                distance = np.linalg.norm(
                    screen - np.array([e.pos().x(), e.pos().y()]), axis=1
                )
                index = int(distance.argmin())
                if distance[index] <= 14:
                    self.point = index
                    editor.begin_gesture()
        else:
            editor.clear_selection()
            editor.begin_gesture()
            self.active = True
            self.last_point = (int(x), int(y))
            editor.stroke(self.last_point, self.last_point)
        e.accept()

    def mouseMoveEvent(self, e):
        editor = self.panel.editor
        if editor and editor.tool_index() == 0:
            self.cursor_position = self.image_pos(e.pos())
            self.update()
        elif self.cursor_position is not None:
            self.cursor_position = None
            self.update()
        if e.buttons() & Qt.RightButton:
            position = e.globalPos()
            if self.last is not None:
                delta = position - self.last
                self.scroll_by(delta.x(), delta.y())
            self.last = position
            e.accept()
            return
        if not editor or not (e.buttons() & Qt.LeftButton):
            return
        position = self.image_pos(e.pos())
        h, w = editor.display_mask().shape
        x = float(np.clip(position.x(), 0, w - 1))
        y = float(np.clip(position.y(), 0, h - 1))
        if (
            self.point is not None
            and editor.points is not None
            and editor.polygon_closed
        ):
            editor.points[self.point] = [x, y]
            self.update()
        elif self.active:
            point = (int(x), int(y))
            editor.stroke(self.last_point, point)
            self.last_point = point
        e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.RightButton:
            self.last = None
            self.unsetCursor()
            e.accept()
            return
        if e.button() == Qt.LeftButton:
            if self.panel.editor:
                self.panel.editor.end_gesture()
            self.active = False
            self.point = None
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def leaveEvent(self, event):
        if self.cursor_position is not None:
            self.cursor_position = None
            self.update()
        super().leaveEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.scroller:
            QTimer.singleShot(0, self.scroller.update_bars)

    def scroll_by(self, dx, dy):
        self.pan += QPointF(dx, dy)
        self.navigation.emit((self.zoom, QPointF(self.pan)))

    def keyPressEvent(self, event):
        step = 40
        offsets = {
            Qt.Key_Left: (step, 0),
            Qt.Key_Right: (-step, 0),
            Qt.Key_Up: (0, step),
            Qt.Key_Down: (0, -step),
        }
        if event.key() in offsets:
            self.scroll_by(*offsets[event.key()])
            event.accept()
        else:
            super().keyPressEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta:
            delta = event.pixelDelta().y() * 2
        if delta:
            self.panel.zoom_at(self, event.pos(), delta / 120)
        event.accept()


class ScrollCanvas(QWidget):
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        canvas.scroller = self
        self.horizontal = QScrollBar(Qt.Horizontal)
        self.vertical = QScrollBar(Qt.Vertical)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.addWidget(canvas, 0, 0)
        grid.addWidget(self.vertical, 0, 1)
        grid.addWidget(self.horizontal, 1, 0)
        grid.setRowStretch(0, 1)
        grid.setColumnStretch(0, 1)
        for bar in (self.horizontal, self.vertical):
            policy = bar.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            bar.setSizePolicy(policy)
            bar.setSingleStep(40)
            bar.hide()
        self.horizontal.valueChanged.connect(self.scrolled)
        self.vertical.valueChanged.connect(self.scrolled)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def limits(self):
        c = self.canvas
        _, sx, sy, w, h = c.mapping()
        return max(0, math.ceil(w * sx - c.width())), max(
            0, math.ceil(h * sy - c.height())
        )

    def update_bars(self):
        c = self.canvas
        hx, vy = self.limits()
        c.pan = QPointF(
            float(np.clip(c.pan.x(), -hx / 2, hx / 2)),
            float(np.clip(c.pan.y(), -vy / 2, vy / 2)),
        )
        for bar, limit, value, page in [
            (self.horizontal, hx, hx / 2 - c.pan.x(), c.width()),
            (self.vertical, vy, vy / 2 - c.pan.y(), c.height()),
        ]:
            bar.blockSignals(True)
            bar.setRange(0, limit)
            bar.setPageStep(page)
            bar.setValue(round(value))
            bar.setVisible(limit > 0)
            bar.blockSignals(False)
        c.update()

    def scrolled(self):
        hx, vy = self.limits()
        c = self.canvas
        c.pan = QPointF(
            hx / 2 - self.horizontal.value(), vy / 2 - self.vertical.value()
        )
        c.navigation.emit((c.zoom, QPointF(c.pan)))


_ICONS = {}


def slice_icon(liver, tumor):
    """Точки у среза: зелёная – есть печень, красная – есть опухоль."""
    key = (bool(liver), bool(tumor))
    if key not in _ICONS:
        pm = QPixmap(30, 14)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        if liver:
            p.setBrush(QColor(80, 200, 80))
            p.drawEllipse(1, 2, 10, 10)
        if tumor:
            p.setBrush(QColor(200, 70, 70))
            p.drawEllipse(16, 2, 10, 10)
        p.end()
        _ICONS[key] = QIcon(pm)
    return _ICONS[key]


def mask_hash(mask):
    """Отпечаток маски: по нему понимаем, изменилась ли разметка и нужно ли перестраивать 3D."""
    return hashlib.blake2b(np.ascontiguousarray(mask), digest_size=16).hexdigest()


def unpack_mesh(content):
    with np.load(io.BytesIO(content), allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


class Viewer3D(QWidget):
    """3D в основном окне. Готовые сетки приходят с сервера (печень + каждый очаг отдельно).
    Наведение на очаг – объём в строке состояния, клик по модели – переход на срез."""

    BASE = (0.85, 0.27, 0.27)
    HOT = (1.0, 0.85, 0.2)

    @staticmethod
    def _poly(pv, pts, faces):
        f = np.hstack([np.full((len(faces), 1), 3, np.int64), faces.astype(np.int64)])
        return pv.PolyData(np.asarray(pts, np.float32), f.ravel())

    def __init__(self, data, direction, on_hover, on_click, parent=None):
        import pyvista as pv
        from pyvistaqt import QtInteractor

        super().__init__(parent)
        self.on_hover = on_hover
        self.on_click = on_click
        self.spacing = [float(v) for v in data["spacing"]]
        self.volumes = [float(v) for v in data["vol"]]
        self.ranges = data["zrange"]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.pl = QtInteractor(self)
        layout.addWidget(self.pl.interactor)
        self.pl.set_background("black")
        liver = self._poly(pv, data["liver_pts"], data["liver_faces"])
        self.liver_actor = self.pl.add_mesh(
            liver,
            color="#76e776",  # светло-зелёный, как на 2D
            opacity=0.40,
            smooth_shading=True,
            ambient=0.3,
            diffuse=0.7,
            specular=0.0,
        )
        self.lesion_actors = []
        for k in range(len(self.volumes)):
            if len(data[f"l{k}_faces"]) == 0:
                self.lesion_actors.append(None)
                continue
            mesh = self._poly(pv, data[f"l{k}_pts"], data[f"l{k}_faces"])
            self.lesion_actors.append(
                self.pl.add_mesh(
                    mesh,
                    color=self.BASE,
                    opacity=1.0,
                    smooth_shading=True,
                    ambient=0.4,
                    diffuse=0.7,
                    specular=0.0,
                )
            )
        self.pl.enable_depth_peeling(8)
        try:
            self.pl.enable_custom_trackball_style(
                left="rotate", right="pan", middle="pan"
            )
        except Exception:
            self.pl.enable_trackball_style()
        self.add_orientation(liver, direction)
        self.setup_picking()

    def setup_picking(self):
        # Два «пикера»: сначала ищем очаги (они внутри печени), потом саму печень.
        try:
            from vtkmodules.vtkRenderingCore import vtkCellPicker
        except ImportError:
            from vtk import vtkCellPicker

        def make(actors):
            picker = vtkCellPicker()
            picker.SetTolerance(0.001)
            picker.PickFromListOn()
            for actor in actors:
                picker.AddPickList(actor)
            return picker

        live = [x for x in self.lesion_actors if x is not None]
        self.lesion_picker = make(live)
        self.liver_picker = make([self.liver_actor])
        self.index = {id(x): k for k, x in enumerate(self.lesion_actors) if x}
        self.hot = None
        self._last = 0.0
        self._press = None
        widget = self.pl.interactor
        widget.setMouseTracking(True)
        widget.installEventFilter(self)

    def pick(self, picker, pos):
        widget = self.pl.interactor
        ratio = widget.devicePixelRatioF()
        if picker.Pick(
            pos.x() * ratio, (widget.height() - 1 - pos.y()) * ratio, 0, self.pl.renderer
        ):
            return picker.GetActor(), picker.GetPickPosition()
        return None, None

    def eventFilter(self, obj, ev):
        if obj is self.pl.interactor:
            t = ev.type()
            if t == QEvent.MouseMove and ev.buttons() == Qt.NoButton:
                self.hover(ev.pos())
            elif t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
                self._press = ev.pos()
            elif t == QEvent.MouseButtonRelease and ev.button() == Qt.LeftButton:
                if self._press is not None and (ev.pos() - self._press).manhattanLength() <= 4:
                    self.click(ev.pos())
                self._press = None
            elif t == QEvent.Leave:
                self.set_hot(None)
        return False  # события не съедаем: вращение/зум работают как раньше

    def hover(self, pos):
        now = time.monotonic()
        if now - self._last < 0.05:
            return
        self._last = now
        actor, _ = self.pick(self.lesion_picker, pos)
        self.set_hot(self.index.get(id(actor)) if actor is not None else None)

    def set_hot(self, k):
        if k == self.hot:
            return
        if self.hot is not None:
            self.lesion_actors[self.hot].GetProperty().SetColor(*self.BASE)
        if k is not None:
            self.lesion_actors[k].GetProperty().SetColor(*self.HOT)
        self.hot = k
        self.pl.render()
        if self.on_hover:
            if k is None:
                self.on_hover("")
            else:
                z0, z1 = (int(v) + 1 for v in self.ranges[k])
                self.on_hover(
                    f"Метастаз №{k + 1}: объём {self.volumes[k]:.3f} см³ (срезы {z0}–{z1})"
                )

    def click(self, pos):
        actor, point = self.pick(self.lesion_picker, pos)
        if actor is None:
            actor, point = self.pick(self.liver_picker, pos)
        if point is None:
            return
        z = int(round(point[2] / self.spacing[2]))
        QTimer.singleShot(0, lambda: self.on_click(z))  # не ломаем виджет внутри его же события

    def add_orientation(self, liver, direction):
        # Оси сетки -> анатомические стороны (LPS): координаты сетки = D^T * вектор в мире.
        D = np.array(direction, float).reshape(3, 3)
        bounds = np.array(liver.bounds).reshape(3, 2)
        center = bounds.mean(1)
        radius = 0.9 * np.ptp(bounds, axis=1).max()
        sides = {
            "L": (1, 0, 0),
            "R": (-1, 0, 0),
            "P": (0, 1, 0),
            "A": (0, -1, 0),
            "S": (0, 0, 1),
            "I": (0, 0, -1),
        }
        vec = {k: D.T @ np.array(v, float) for k, v in sides.items()}
        points = np.array([center + radius * vec[k] for k in sides])
        self.pl.add_point_labels(
            points,
            list(sides),
            font_size=18,
            text_color="white",
            bold=False,
            shape=None,
            show_points=False,
            always_visible=False,
        )
        # Старт: вид спереди, как на 2D (правая сторона пациента слева на экране).
        self.pl.camera_position = [
            tuple(center + 3.2 * radius * vec["A"]),
            tuple(center),
            tuple(vec["S"]),
        ]
        self.pl.reset_camera()

    def dispose(self):
        try:
            self.pl.close()
        except Exception:
            pass


class SlicePanel(QWidget):
    def __init__(self, volume, mask, info):
        super().__init__()
        self.volume = volume
        self.mask = mask
        self.info = info
        self.orientation = Orientation(info["metadata"])
        self.index = len(volume) // 2
        self.visible_mask = True
        self.editor = None
        self.on_slice = None
        self.on_marks = None
        self.on_mode = None
        self.viewer = None
        self.mode3d = False
        self.on_hover = None
        self.mesh_cache = None  # (отпечаток маски, данные сетки)
        self.server_hash = None  # отпечаток маски, для которой на сервере есть 3D
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        self.title = QLabel(info["name"])
        layout.addWidget(self.title)
        self.views = []
        view = Canvas(self, True)
        view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.views.append(view)
        view.navigation.connect(self.sync)
        self.stack = QStackedWidget()
        self.stack.addWidget(ScrollCanvas(view))
        layout.addWidget(self.stack, 1)

        controls = QWidget()
        grid = QGridLayout(controls)
        grid.setContentsMargins(18, 2, 18, 2)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(3, 1)

        def step_buttons(minus_fn, plus_fn, minus_tip, plus_tip):
            minus = QPushButton("−")
            plus = QPushButton("+")
            for button, fn, tip in (
                (minus, minus_fn, minus_tip),
                (plus, plus_fn, plus_tip),
            ):
                button.setFixedWidth(30)
                button.setToolTip(tip)
                button.clicked.connect(fn)
            return minus, plus

        self.slice_label = QLabel()
        self.slice_label.setMinimumWidth(110)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, len(volume) - 1)
        self.slider.setValue(self.index)
        self.slider.valueChanged.connect(self.change_slice)
        slice_minus, slice_plus = step_buttons(
            lambda: self.slider.setValue(self.slider.value() - 1),
            lambda: self.slider.setValue(self.slider.value() + 1),
            "Предыдущий срез",
            "Следующий срез",
        )
        grid.addWidget(self.slice_label, 0, 0)
        grid.addWidget(slice_minus, 0, 1)
        grid.addWidget(slice_plus, 0, 2)
        grid.addWidget(self.slider, 0, 3)

        self.zoom = QSlider(Qt.Horizontal)
        self.zoom.setRange(25, 600)
        self.zoom.setValue(100)
        self.zoom.setSingleStep(5)
        self.zoom.setPageStep(10)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(40)
        zoom_minus, zoom_plus = step_buttons(
            lambda: self.zoom.setValue(max(25, round(self.zoom.value() / 1.1))),
            lambda: self.zoom.setValue(min(600, round(self.zoom.value() * 1.1))),
            "Уменьшить масштаб",
            "Увеличить масштаб",
        )
        fit = QPushButton("Вписать")
        fit.clicked.connect(self.fit_image)
        zoom_bar = QWidget()
        self.zoom_bar = zoom_bar
        zoom_layout = QHBoxLayout(zoom_bar)
        zoom_layout.setContentsMargins(18, 2, 18, 2)
        zoom_layout.setSpacing(6)
        zoom_layout.addWidget(QLabel("Масштаб"))
        zoom_layout.addWidget(zoom_minus)
        zoom_layout.addWidget(zoom_plus)
        zoom_layout.addWidget(self.zoom, 1)
        zoom_layout.addWidget(self.zoom_label)
        zoom_layout.addWidget(fit)
        layout.insertWidget(1, zoom_bar)
        self.zoom_label.setToolTip("100% – весь срез вписан в окно")
        self.zoom.setToolTip(
            "Масштаб 25–600%. Колесо мыши меняет масштаб относительно курсора."
        )
        self.zoom.valueChanged.connect(self.set_zoom)
        layout.addWidget(controls)
        self.numbers = QLabel()
        self.numbers.setWordWrap(True)
        self.numbers.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.numbers.setContentsMargins(18, 0, 18, 0)
        layout.addWidget(self.numbers)
        self._numbers_base = ""
        self._hover = ""
        self.refresh()

    def _notify(self, state):
        if self.on_mode:
            self.on_mode(state)

    def enter_3d(self, data):
        self.viewer = Viewer3D(
            data,
            self.info["metadata"]["direction"],
            self.set_hover,
            self.go_to_slice,
            self,
        )
        self.stack.addWidget(self.viewer)
        self.stack.setCurrentWidget(self.viewer)
        self.zoom_bar.setEnabled(False)
        self.mode3d = True
        self._notify("3d")

    def go_to_slice(self, z):
        z = int(np.clip(z, 0, len(self.volume) - 1))
        self.leave_3d()
        self.slider.setValue(z)

    def _show_numbers(self):
        text = self._numbers_base
        if self._hover:
            text += "    |    " + self._hover
        self.numbers.setText(text)

    def set_hover(self, text):
        self._hover = text
        self._show_numbers()

    def leave_3d(self):
        if self.viewer is not None:
            self.stack.removeWidget(self.viewer)
            self.viewer.dispose()
            self.viewer.deleteLater()
            self.viewer = None
        self.stack.setCurrentIndex(0)
        self.zoom_bar.setEnabled(True)
        self.mode3d = False
        self.set_hover("")
        self._notify("2d")

    def sync(self, state):
        zoom, pan = state
        for view in self.views:
            view.zoom = zoom
            view.pan = QPointF(pan)
            view.scroller.update_bars()

    def set_zoom(self, value):
        self.zoom_label.setText(f"{value}%")
        self.sync((value / 100, self.views[0].pan))

    def zoom_at(self, view, position, steps):
        image_point = view.image_pos(position)
        value = self.zoom.value()
        new_value = int(np.clip(round(value * (1.1**steps)), 25, 600))
        if new_value == value:
            return
        self.zoom.setValue(new_value)
        origin, sx, sy, _, _ = view.mapping()
        view.pan += QPointF(
            position.x() - origin.x() - image_point.x() * sx,
            position.y() - origin.y() - image_point.y() * sy,
        )
        self.sync((new_value / 100, view.pan))

    def fit_image(self):
        self.zoom.setValue(100)
        self.sync((1.0, QPointF()))

    def change_slice(self, value):
        if self.editor:
            self.editor.clear_selection()
        self.index = value
        self.refresh(False)
        if self.on_slice:
            self.on_slice(value)

    def refresh(self, numbers=True):
        self.slice_label.setText(f"Срез {self.index+1} / {len(self.volume)}")
        if numbers:
            self._numbers_base = summary(self.info, self.mask).replace(
                "\n", "    |    "
            )
            self._show_numbers()
        for view in self.views:
            view.update()
        if self.on_marks:
            self.on_marks(self.index)


class Editor(QWidget):
    """Правая колонка: модель, разметка, сохранение. Рисует прямо в owner.panel."""

    def __init__(self, owner, panel):
        super().__init__(owner)
        self.owner = owner
        self.panel = panel
        panel.editor = self
        self.points = None
        self.polygon_closed = False
        self.undo_stack = []
        self.redo_stack = []
        self.gesture_before = None
        self.setFixedWidth(225)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.buttons = {}

        def group(title, items):
            box = QGroupBox(title)
            box_layout = QVBoxLayout(box)
            box_layout.setSpacing(3)
            for item in items:
                if isinstance(item, QWidget):
                    box_layout.addWidget(item)
                else:
                    text, fn = item
                    button = QPushButton(text)
                    button.clicked.connect(fn)
                    box_layout.addWidget(button)
                    self.buttons[text] = button
            layout.addWidget(box)

        self.model = QComboBox()
        self.set_models(owner.models)
        group(
            "Автоматическая разметка",
            [
                self.model,
                ("Разметить срез", owner.predict_slice),
                ("Разметить всю серию", owner.predict_series),
            ],
        )
        group("Отображение", [("Скрыть маску", self.toggle)])
        self.cls = QButtonGroup(self)
        classes = QGroupBox("Класс разметки")
        classes_layout = QVBoxLayout(classes)
        classes_layout.setSpacing(2)
        for index, text in enumerate(["Фон", "Печень", "Опухоль"]):
            button = QRadioButton(text)
            self.cls.addButton(button, index)
            classes_layout.addWidget(button)
        self.cls.button(1).setChecked(True)
        layout.addWidget(classes)
        brush = QGroupBox("Размер кисти")
        brush_layout = QVBoxLayout(brush)
        brush_layout.setSpacing(3)
        self.radius = QSpinBox()
        self.radius.setRange(1, 100)
        self.radius.setValue(8)
        self.radius.setSuffix(" пикс.")
        self.radius.setToolTip("Радиус 1–100 пикселей. Клавиши [ и ] меняют размер.")
        self.radius_slider = QSlider(Qt.Horizontal)
        self.radius_slider.setRange(1, 100)
        self.radius_slider.setValue(8)
        self.radius_slider.valueChanged.connect(self.radius.setValue)
        self.radius.valueChanged.connect(self.radius_slider.setValue)
        brush_layout.addWidget(self.radius_slider)
        brush_layout.addWidget(self.radius)
        layout.addWidget(brush)
        group(
            "История", [("Отмена действия", self.undo), ("Повтор действия", self.redo)]
        )
        group(
            "Изменения",
            [
                ("Сохранить изменения", self.accept),
                ("Отменить изменения", self.reject),
                ("Сохранить исследование", self.save_study),
            ],
        )
        group(
            "Заключение",
            [
                ("Создать заключение", owner.generate),
                ("Информация", owner.show_metadata),
            ],
        )
        self.hint = QLabel("ЛКМ – рисование, ПКМ – перемещение, колесо – масштаб.")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        layout.addStretch()
        self.buttons["Отмена действия"].setToolTip("Ctrl+Z")
        self.buttons["Повтор действия"].setToolTip("Ctrl+Y или Ctrl+Shift+Z")
        self.shortcuts = []
        for sequence, callback in [
            ("Ctrl+Z", self.undo),
            ("Ctrl+Y", self.redo),
            ("Ctrl+Shift+Z", self.redo),
            ("[", lambda: self.radius.setValue(max(1, self.radius.value() - 1))),
            ("]", lambda: self.radius.setValue(min(100, self.radius.value() + 1))),
        ]:
            shortcut = QShortcut(QKeySequence(sequence), owner)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(callback)
            self.shortcuts.append(shortcut)
        self.update_hint()

    def set_models(self, models):
        current = self.model.currentData()
        self.model.blockSignals(True)
        self.model.clear()
        for item in models:
            self.model.addItem(item["name"], item["id"])
        index = self.model.findData(current)
        if index >= 0:
            self.model.setCurrentIndex(index)
        self.model.blockSignals(False)

    def dispose(self):
        for shortcut in self.shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self.shortcuts = []

    def tool_index(self):
        return 0

    def class_index(self):
        return self.cls.checkedId()

    def update_hint(self):
        self.buttons["Отмена действия"].setEnabled(bool(self.undo_stack))
        self.buttons["Повтор действия"].setEnabled(bool(self.redo_stack))

    def clear_selection(self, *args):
        self.gesture_before = None
        for view in self.panel.views:
            view.point = None
            view.active = False
            view.update()

    def display_mask(self):
        return self.panel.orientation.forward(self.panel.mask[self.panel.index])

    def write(self, a):
        self.panel.mask[self.panel.index] = self.panel.orientation.inverse(a)
        self.panel.info["has_mask"] = True
        self.panel.refresh(False)

    def capture(self, z=None):
        z = self.panel.index if z is None else z
        return dict(
            z=z, mask=self.panel.mask[z].copy(), has_mask=self.panel.info["has_mask"]
        )

    def commit(self, before):
        after = self.capture(before["z"])
        if (
            np.array_equal(before["mask"], after["mask"])
            and before["has_mask"] == after["has_mask"]
        ):
            self.update_hint()
            return
        self.undo_stack.append((before, after))
        self.undo_stack = self.undo_stack[-50:]
        self.redo_stack.clear()
        self.update_hint()

    def begin_gesture(self):
        self.gesture_before = self.capture()

    def end_gesture(self):
        if self.gesture_before is not None:
            before = self.gesture_before
            self.gesture_before = None
            self.commit(before)

    def stroke(self, start, end):
        a = self.display_mask()
        region = np.zeros(a.shape, np.uint8)
        cv2.line(region, start, end, 1, 2 * self.radius.value())
        cv2.circle(region, end, self.radius.value(), 1, -1)
        a[region > 0] = self.class_index()
        self.write(a)

    def restore(self, state):
        z = state["z"]
        self.panel.mask[z] = state["mask"].copy()
        self.panel.info["has_mask"] = state["has_mask"]
        self.panel.slider.blockSignals(True)
        self.panel.slider.setValue(z)
        self.panel.slider.blockSignals(False)
        self.panel.index = z
        if self.panel.on_slice:
            self.panel.on_slice(z)
        self.gesture_before = None
        for view in self.panel.views:
            view.point = None
            view.active = False
        self.panel.refresh()
        self.update_hint()

    def undo(self):
        self.end_gesture()
        if not self.undo_stack:
            return
        before, after = self.undo_stack.pop()
        self.redo_stack.append((before, after))
        self.restore(before)

    def redo(self):
        if not self.redo_stack:
            return
        before, after = self.redo_stack.pop()
        self.undo_stack.append((before, after))
        self.restore(after)

    def toggle(self):
        self.panel.visible_mask = not self.panel.visible_mask
        self.buttons["Скрыть маску"].setText(
            "Показать маску" if not self.panel.visible_mask else "Скрыть маску"
        )
        self.panel.refresh(False)

    def has_unsaved(self):
        return not np.array_equal(self.panel.mask, self.owner.saved_mask)

    def accept(self, checked=False, after=None):
        self.end_gesture()
        self.owner.save_edit(self, after)

    def reject(self):
        self.end_gesture()
        if self.has_unsaved():
            if (
                QMessageBox.question(
                    self,
                    "Отмена изменений",
                    "Вернуть разметку к последней сохранённой версии?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        self.owner.revert_edit(self)

    def save_study(self):
        self.end_gesture()
        self.owner.save()


class Comparison(QWidget):
    """Сравнение «было → стало» прямо в центре главного окна."""

    def __init__(self, owner, bundles):
        super().__init__(owner)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(
            QLabel(
                "Слева – было, справа – стало. Срезы независимы. Принадлежность одному пациенту не проверяется."
            ),
            1,
        )
        close = QPushButton("Закрыть сравнение")
        close.clicked.connect(owner.close_compare)
        top.addWidget(close)
        layout.addLayout(top)
        row = QHBoxLayout()
        vals = []
        for caption, (v, m, info) in zip(("БЫЛО", "СТАЛО"), bundles):
            column = QVBoxLayout()
            column.addWidget(QLabel(caption))
            column.addWidget(SlicePanel(v, m, info), 1)
            row.addLayout(column, 1)
            vals.append(
                calc(m, info["metadata"]["spacing"]) if info["has_mask"] else None
            )
        layout.addLayout(row, 1)
        rows = [
            ("Объём печени без опухоли", "healthy", "см³"),
            ("Общий объём печени (с опухолью)", "total", "см³"),
            ("Объём опухоли", "tumor", "см³"),
            ("Доля опухоли в объёме печени", "percent", "%"),
        ]
        table = QTableWidget(len(rows), 5)
        table.setHorizontalHeaderLabels(
            [
                "Показатель",
                "Было",
                "Стало",
                "Абсолютное изменение",
                "Относительное изменение",
            ]
        )
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.verticalHeader().hide()
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for i, (name, key, unit) in enumerate(rows):
            a = vals[0][key] if vals[0] else None
            b = vals[1][key] if vals[1] else None
            unit_text = " " + unit
            change = relative = "нет данных"
            if a is not None and b is not None:
                d = b - a
                word = (
                    "без изменений"
                    if abs(d) < 1e-9
                    else ("увеличение" if d > 0 else "уменьшение")
                )
                pp = " п. п." if key == "percent" else unit_text
                change = (
                    word if word == "без изменений" else f"{word} на {abs(d):.3f}{pp}"
                )
                if a != 0:
                    r = 100 * d / a
                    relative = (
                        "без изменений"
                        if abs(r) < 1e-9
                        else f"{'+' if r > 0 else '−'}{abs(r):.1f} % от значения «было»"
                    )
                else:
                    relative = "нельзя посчитать: в «было» значение 0"
            cells = [
                name,
                "–" if a is None else f"{a:.3f}{unit_text}",
                "–" if b is None else f"{b:.3f}{unit_text}",
                change,
                relative,
            ]
            for j, text in enumerate(cells):
                table.setItem(i, j, QTableWidgetItem(text))
        table.setWordWrap(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        row_h = table.fontMetrics().height() + 14
        table.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        table.verticalHeader().setDefaultSectionSize(row_h)
        header.setFixedHeight(row_h)
        table.setFixedHeight(row_h * (len(rows) + 1) + 2 * table.frameWidth() + 2)
        layout.addWidget(table)


class ReportDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.owner = owner
        self.generated = False
        self.setWindowTitle("Заключение")
        self.resize(850, 650)
        layout = QVBoxLayout(self)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.text = QTextEdit()
        layout.addWidget(self.text, 1)
        existing = owner.report.toPlainText()
        if existing:
            self.text.setPlainText(existing)
        else:
            self.text.setPlainText(owner.report_template())
            self.generated = True
        self.update_note()
        row = QHBoxLayout()
        for title, fn in [
            ("Обновить шаблон", self.regenerate),
            ("Сохранить TXT", self.export_txt),
            ("Применить", self.accept),
            ("Закрыть", self.reject),
        ]:
            button = QPushButton(title)
            button.clicked.connect(fn)
            row.addWidget(button)
        layout.addLayout(row)

    def update_note(self):
        stale = self.owner.report_stale and not self.generated
        self.note.setText(
            "Маска менялась: проверьте численные данные в тексте. Обновление шаблона заменит текст целиком."
            if stale
            else "Применение сохраняет текст в открытом исследовании. Для записи на сервер нажмите «Сохранить исследование»."
        )

    def regenerate(self):
        if self.text.toPlainText().strip():
            if (
                QMessageBox.question(
                    self,
                    "Обновление",
                    "Заменить весь текст новым шаблоном? Ручные комментарии будут удалены.",
                    QMessageBox.Yes | QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        self.text.setPlainText(self.owner.report_template())
        self.generated = True
        self.update_note()

    def apply_text(self):
        value = self.text.toPlainText()
        if value != self.owner.report.toPlainText():
            self.owner.report.setPlainText(value)
        if self.generated:
            self.owner.report_stale = False

    def export_txt(self):
        if self.owner.report_stale and not self.generated:
            if (
                QMessageBox.question(
                    self,
                    "Проверка текста",
                    "Маска менялась. Сохранить этот текст в TXT без автоматического обновления чисел?",
                    QMessageBox.Yes | QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        name = Path(self.owner.panel.info["name"]).name
        if name.lower().endswith(".nii.gz"):
            name = name[:-7]
        else:
            name = Path(name).stem
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить заключение", name + "_заключение.txt", "Текст (*.txt)"
        )
        if not path:
            return
        if not path.lower().endswith(".txt"):
            path += ".txt"
        try:
            Path(path).write_text(self.text.toPlainText(), encoding="utf-8")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка сохранения", str(e))
            return
        self.apply_text()
        QMessageBox.information(
            self,
            "Готово",
            "TXT сохранён. Текст также применён к открытому исследованию; серверное сохранение выполняется отдельно.",
        )

    def accept(self):
        self.apply_text()
        super().accept()

    def reject(self):
        if self.text.toPlainText() != self.owner.report.toPlainText():
            answer = QMessageBox.question(
                self,
                "Изменения текста",
                "Применить изменения к открытому исследованию?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
                QMessageBox.Save,
            )
            if answer == QMessageBox.Cancel:
                return
            if answer == QMessageBox.Save:
                self.apply_text()
        super().reject()


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("КТ печени – исследовательский прототип")
        self.resize(1450, 950)
        self.panel = None
        self.editor = None
        self.comparison = None
        self.saved_mask = None
        self.saved_has_mask = False
        self.models = []
        self.job_slice = None
        self.dirty = False
        self.report_stale = False
        self.busy = False
        self.tasks = []
        self.job_id = None
        self.polling = False
        self.server_url = SERVER_URL
        self._close_authorized = False
        self._closing = False
        self._session_has_uploads = False
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)
        history_column = QWidget()
        history_column.setFixedWidth(260)
        column = QVBoxLayout(history_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(QLabel("История исследований"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Поиск по названию – Enter")
        column.addWidget(self.search)
        self.history = QTreeWidget()
        self.history.setHeaderHidden(True)
        self.history.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.history.setUniformRowHeights(False)
        self.history.setIndentation(14)
        self.history.setIconSize(QSize(30, 14))
        self.history.setTextElideMode(Qt.ElideRight)
        self.history.itemClicked.connect(self.history_clicked)
        column.addWidget(self.history, 1)
        self._slice_item = None
        hint = QLabel(
            "Нажмите на исследование, чтобы открыть его и увидеть срезы. Для сравнения выберите два с Ctrl."
        )
        hint.setWordWrap(True)
        column.addWidget(hint)
        for text, fn in [
            ("Загрузить КТ с компьютера", self.new),
            ("Сравнение динамики", self.compare),
        ]:
            button = QPushButton(text)
            button.clicked.connect(fn)
            column.addWidget(button)
        self.btn_3d = QPushButton("Показать 3D")
        self.btn_3d.clicked.connect(self.toggle_3d)
        column.addWidget(self.btn_3d)
        root.addWidget(history_column)
        root.addWidget(self.make_separator())
        self.center = QStackedWidget()
        self.blank_panel = SlicePanel(
            np.full((1, 64, 64), -1000, np.float32),
            np.zeros((1, 64, 64), np.uint8),
            dict(
                id="",
                name="",
                has_mask=False,
                metadata=dict(
                    spacing=[1.0, 1.0, 1.0],
                    direction=[1, 0, 0, 0, 1, 0, 0, 0, 1],
                ),
            ),
        )
        self.blank_panel.numbers.setText("")
        self.blank_panel.setEnabled(False)
        self.center.addWidget(self.blank_panel)
        root.addWidget(self.center, 1)
        root.addWidget(self.make_separator())
        self.right_holder = QWidget()
        self.right_holder.setFixedWidth(225)
        self.right_layout = QVBoxLayout(self.right_holder)
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.right_holder)
        self.blank_editor = Editor(self, self.blank_panel)
        self.blank_editor.dispose()
        self.blank_editor.setEnabled(False)
        self.right_layout.addWidget(self.blank_editor)
        self.report = QTextEdit(self)
        self.report.hide()
        self.report.textChanged.connect(self.report_changed)
        self.status = self.statusBar()
        self.status.showMessage("Готово")
        self.health_label = QLabel("● Не подключён")
        self.status.addPermanentWidget(self.health_label)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(1500)
        self.health_timer = QTimer(self)
        self.health_timer.timeout.connect(self.check_health)
        self.health_timer.start(6000)
        self.search.returnPressed.connect(self.refresh_history)
        QTimer.singleShot(0, self.check_health)
        QTimer.singleShot(200, self.refresh_history)

    def make_separator(self):
        line = QFrame()
        line.setFixedWidth(4)
        line.setStyleSheet("background-color: rgba(0, 0, 0, 45);")
        return line

    def base(self):
        return self.server_url

    def toggle_3d(self):
        p = self.panel
        if not p or self.comparison:
            QMessageBox.information(self, "3D", "Откройте одно исследование с маской.")
            return
        if p.mode3d:
            p.leave_3d()
            return
        if self.busy:
            return
        if not p.info.get("has_mask") or not (p.mask > 0).any():
            QMessageBox.information(self, "3D", "Нет маски печени для построения.")
            return
        key = mask_hash(p.mask)  # флаг «разметка менялась»: отпечаток не совпал – сетка устарела
        if p.mesh_cache and p.mesh_cache[0] == key:
            self.show_mesh(p, p.mesh_cache[1])
            return
        sid = p.info["id"]
        base = self.base()
        if key == p.server_hash:  # разметка как на сервере – берём готовую сетку из кэша
            fetch = lambda: http(base, "GET", f"/studies/{sid}/mesh").content
        else:  # правки ещё не сохранены – сервер считает сетку «на лету», на диск не пишет
            buffer = io.BytesIO()
            np.save(buffer, p.mask, allow_pickle=False)
            payload = buffer.getvalue()
            fetch = lambda: http(
                base, "POST", f"/studies/{sid}/mesh", files={"mask": ("mask.npy", payload)}
            ).content

        def work():
            try:
                return unpack_mesh(fetch())
            except Exception as e:
                return e

        def done(value):
            if self.panel is not p:
                return
            if isinstance(value, Exception):
                p._notify("2d")
                QMessageBox.warning(self, "3D", f"Не удалось получить 3D: {value}")
                return
            p.mesh_cache = (key, value)
            self.show_mesh(p, value)

        p._notify("building")
        self.run(work, done, "Построение 3D...", block_ui=False)

    def show_mesh(self, p, data):
        try:
            p.enter_3d(data)
        except Exception as e:
            p._notify("2d")
            QMessageBox.warning(
                self,
                "3D",
                f"Не удалось показать 3D: {e}\nБиблиотеки клиента: python -m pip install pyvista pyvistaqt",
            )

    def prefetch_mesh(self, p):
        """Готовую сетку с сервера тихо подгружаем сразу после открытия исследования."""
        base, sid, key = self.base(), p.info["id"], p.server_hash
        task = Task(
            lambda: unpack_mesh(
                http(base, "GET", f"/studies/{sid}/mesh", timeout=(5, 120)).content
            )
        )
        self.tasks.append(task)

        def ok(data):
            if self.panel is p and p.mesh_cache is None:
                p.mesh_cache = (key, data)

        def finish():
            self.tasks.remove(task)
            task.deleteLater()

        task.result.connect(ok)
        task.error.connect(lambda msg: None)
        task.finished.connect(finish)
        task.start()

    def show_hover(self, text):
        self.status.showMessage(text)

    def update_3d_button(self, state):
        self.btn_3d.setText(
            {"2d": "Показать 3D", "building": "Построение 3D...", "3d": "Показать 2D"}[
                state
            ]
        )
        self.btn_3d.setEnabled(state != "building")

    def update_slice_marks(self, z=None):
        item = self.study_item()
        if item is None or not self.panel:
            return
        m = self.panel.mask
        if z is None:
            liver = (m > 0).any(axis=(1, 2))
            tumor = (m == 2).any(axis=(1, 2))
            for k in range(min(item.childCount(), len(m))):
                item.child(k).setIcon(0, slice_icon(liver[k], tumor[k]))
        elif z < item.childCount():
            item.child(z).setIcon(0, slice_icon((m[z] > 0).any(), (m[z] == 2).any()))

    def show_metadata(self):
        if not self.panel:
            return
        dialog = QDialog(self)
        dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        dialog.setWindowTitle("Информация об исследовании")
        dialog.resize(650, 500)
        layout = QVBoxLayout(dialog)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText(
            json.dumps(self.panel.info["metadata"], ensure_ascii=False, indent=2)
        )
        layout.addWidget(text)
        close = QPushButton("Закрыть")
        close.clicked.connect(dialog.accept)
        layout.addWidget(close)
        dialog.exec_()

    def run(self, fn, done, label="Запрос...", block_ui=True):
        if self.busy:
            return
        self.busy = True
        if block_ui:
            self.centralWidget().setEnabled(False)
        if label:
            self.status.showMessage(label)
        task = Task(fn)
        self.tasks.append(task)

        def complete(value):
            self.busy = False
            if block_ui:
                self.centralWidget().setEnabled(True)
            if label:
                self.status.showMessage("Готово")
            try:
                done(value)
            except Exception as e:
                QMessageBox.critical(self, "Ошибка интерфейса", str(e))

        def failed(msg):
            self.busy = False
            if block_ui:
                self.centralWidget().setEnabled(True)
            self.status.showMessage("Ошибка запроса")
            QMessageBox.critical(self, "Ошибка запроса", msg)

        task.result.connect(complete)
        task.error.connect(failed)

        def cleanup():
            self.tasks.remove(task)
            task.deleteLater()

        task.finished.connect(cleanup)
        task.start()

    def check_health(self):
        if self._closing:
            return
        if self.busy or getattr(self, "checking", False):
            return
        self.checking = True
        base = self.base()
        task = Task(lambda: http(base, "GET", "/health", timeout=(2, 3)).json())
        self.tasks.append(task)

        def ok(value):
            self.models = value.get("models") or []
            for item in (self.editor, self.blank_editor):
                if item:
                    item.set_models(self.models)
            self.health_label.setText("● Подключён")
            self.health_label.setStyleSheet("color: #247a36;")
            self.health_label.setToolTip(
                (
                    "Модель готова"
                    if value.get("model_ready")
                    else "Модель не загружена: " + str(value.get("model_error") or "")
                )
                if value.get("storage_api") == 2
                else "Нужен обновлённый server.py: старый сервер не поддерживает временные исследования."
            )

        def error(message):
            self.health_label.setText("● Не подключён")
            self.health_label.setStyleSheet("color: #a52828;")
            self.health_label.setToolTip(message)

        task.result.connect(ok)
        task.error.connect(error)

        def finish():
            self.checking = False
            self.tasks.remove(task)
            task.deleteLater()

        task.finished.connect(finish)
        task.start()

    def refresh_history(self):
        if self._closing:
            return
        base = self.base()
        q = self.search.text()

        def done(rows):
            self.history.clear()
            for r in rows:
                item = QTreeWidgetItem(
                    [f'{r["name"]}\n{r["updated"][:19]} | v{r["revision"]}']
                )
                item.setData(0, Qt.UserRole, r["id"])
                self.history.addTopLevelItem(item)
            self.sync_slice_tree()

        self.run(lambda: http(base, "GET", "/studies", params={"q": q}).json(), done)

    def report_changed(self):
        if self.panel:
            self.dirty = True

    def guard(self, continuation):
        if self.busy:
            return
        if self.editor and self.editor.has_unsaved():
            self.dirty = True
        if self.job_id:
            QMessageBox.information(
                self,
                "Обработка",
                "Дождитесь завершения обработки перед сменой исследования.",
            )
            return
        if not self.dirty:
            if self.is_draft():
                self.discard_current(continuation)
            else:
                continuation()
            return
        message = QMessageBox(self)
        message.setWindowTitle("Изменения")
        message.setIcon(QMessageBox.Question)
        message.setText(
            "Сохранить исследование на сервере?"
            if self.is_draft()
            else "Сохранить изменения на сервере?"
        )
        message.setInformativeText(
            "При отказе временная загрузка будет удалена."
            if self.is_draft()
            else "Сохранённые ранее версии останутся без изменений."
        )
        message.setStandardButtons(
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
        )
        message.button(QMessageBox.Save).setText("Сохранить")
        message.button(QMessageBox.Discard).setText("Не сохранять")
        message.button(QMessageBox.Cancel).setText("Отмена")
        message.setDefaultButton(QMessageBox.Save)
        message.setEscapeButton(QMessageBox.Cancel)
        answer = message.exec_()
        if answer == QMessageBox.Save:
            self.save(after=continuation)
        elif answer == QMessageBox.Discard:
            self.discard_current(continuation)

    def is_draft(self):
        return self.panel is not None and not bool(
            self.panel.info.get("saved", int(self.panel.info.get("revision", 0)) > 0)
        )

    def discard_current(self, continuation):
        if not self.panel:
            continuation()
            return
        base = self.base()
        sid = self.panel.info["id"]
        draft = self.is_draft()
        route = f"/studies/{sid}/draft" if draft else f"/studies/{sid}/working"

        def request():
            try:
                http(base, "DELETE", route, timeout=(3, 8))
                return None
            except Exception as e:
                return str(e)

        def done(error):
            if error:
                answer = QMessageBox.question(
                    self,
                    "Очистка не подтверждена",
                    "Не удалось подтвердить удаление временных файлов:\n"
                    + error
                    + "\n\nПродолжить? Просроченные черновики удаляются сервером автоматически; старые серверные версии не поддерживают эту очистку.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return
            self.dirty = False
            continuation()

        self.run(request, done, "Удаление временных данных...")

    def selected_studies(self):
        return [i for i in self.history.selectedItems() if i.parent() is None]

    def history_clicked(self, item, column):
        parent = item.parent()
        if parent is not None:
            if self.panel and parent.data(0, Qt.UserRole) == self.panel.info["id"]:
                self.panel.slider.setValue(item.data(0, Qt.UserRole + 1))
            return
        if QApplication.keyboardModifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            return
        if self.panel and item.data(0, Qt.UserRole) == self.panel.info["id"]:
            item.setExpanded(not item.isExpanded())
            return
        self.open_selected()

    def study_item(self):
        sid = self.panel.info["id"] if self.panel else None
        for i in range(self.history.topLevelItemCount()):
            item = self.history.topLevelItem(i)
            if item.data(0, Qt.UserRole) == sid:
                return item
        return None

    def sync_slice_tree(self):
        self._slice_item = None
        for i in range(self.history.topLevelItemCount()):
            item = self.history.topLevelItem(i)
            item.takeChildren()
            font = item.font(0)
            font.setBold(False)
            item.setFont(0, font)
        if not self.panel:
            return
        item = self.study_item()
        if item is None:
            item = QTreeWidgetItem([f'{self.panel.info["name"]}\n(не сохранено)'])
            item.setData(0, Qt.UserRole, self.panel.info["id"])
            self.history.insertTopLevelItem(0, item)
        font = item.font(0)
        font.setBold(True)
        item.setFont(0, font)
        for z in range(len(self.panel.volume)):
            child = QTreeWidgetItem([f"Срез {z + 1}"])
            child.setData(0, Qt.UserRole + 1, z)
            item.addChild(child)
        item.setExpanded(True)
        self.panel.on_marks = self.update_slice_marks
        self.update_slice_marks()
        self.panel.on_slice = self.highlight_slice
        self.highlight_slice(self.panel.index)

    def highlight_slice(self, z):
        item = self.study_item()
        if item is None or z >= item.childCount():
            return
        if self._slice_item is not None:
            try:
                self._slice_item.setBackground(0, QBrush())
            except RuntimeError:
                pass
        child = item.child(z)
        child.setBackground(0, QBrush(QColor(200, 225, 255)))
        self._slice_item = child
        self.history.scrollToItem(child)

    def clear_study(self):
        self.close_compare()
        if self.editor:
            self.editor.dispose()
            self.right_layout.removeWidget(self.editor)
            self.editor.hide()
            self.editor.deleteLater()
            self.editor = None
        if self.panel:
            self.panel.leave_3d()
            self.center.removeWidget(self.panel)
            self.panel.deleteLater()
            self.panel = None
        self.center.setCurrentWidget(self.blank_panel)
        self.blank_editor.show()
        self.sync_slice_tree()

    def install(self, bundle):
        volume, mask, info = bundle
        self.clear_study()
        self.panel = SlicePanel(volume, mask, info)
        self.panel.on_mode = self.update_3d_button
        self.update_3d_button("2d")
        if info["has_mask"]:
            self.panel.server_hash = mask_hash(mask)
            if info.get("mesh_ready"):
                self.prefetch_mesh(self.panel)
        self.saved_mask = mask.copy()
        self.saved_has_mask = bool(info["has_mask"])
        self.editor = Editor(self, self.panel)
        self.center.addWidget(self.panel)
        self.center.setCurrentWidget(self.panel)
        self.blank_editor.hide()
        self.right_layout.addWidget(self.editor)
        self.report.blockSignals(True)
        self.report.setPlainText(info.get("report") or "")
        self.report.blockSignals(False)
        self.dirty = False
        self.report_stale = False
        QTimer.singleShot(0, self.panel.fit_image)
        self.sync_slice_tree()
        if not self.panel.orientation.known:
            QMessageBox.warning(
                self,
                "Ориентация",
                "Автоматически ориентируются только осевые серии без косого наклона. Показана исходная плоскость без меток A/P/R/L.",
            )

    def close_compare(self):
        if not self.comparison:
            return
        self.center.removeWidget(self.comparison)
        self.comparison.deleteLater()
        self.comparison = None
        self.center.setCurrentWidget(self.panel or self.blank_panel)
        self.right_holder.setEnabled(True)

    def new(self):
        self.guard(self.choose_new)

    def choose_new(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Выберите NIfTI или любой DICOM-файл нужной серии",
            "",
            "КТ-изображения (*.nii *.nii.gz *.dcm *.DCM);;Все файлы (*)",
        )
        if not path:
            return
        self._session_has_uploads = True
        base = self.base()
        source = Path(path)
        nifti = source.name.lower().endswith((".nii", ".nii.gz"))

        def upload_and_open():
            sid = None
            series = series_base(source)
            mask_part = mask_part_for(source)
            try:
                if nifti:
                    with source.open("rb") as file:
                        sid = http(
                            base,
                            "POST",
                            "/studies",
                            files={"file": (source.name, file), **mask_part},
                            data={"series": series},
                        ).json()["id"]
                else:
                    files = collect_dicom_series(source)
                    with io.BytesIO() as buffer:
                        with zipfile.ZipFile(
                            buffer, "w", zipfile.ZIP_DEFLATED
                        ) as archive:
                            for index, file in enumerate(files):
                                archive.write(file, f"{index:06d}.dcm")
                        buffer.seek(0)
                        sid = http(
                            base,
                            "POST",
                            "/studies",
                            files={
                                "file": (series + "_series.zip", buffer),
                                **mask_part,
                            },
                            data={"series": series},
                        ).json()["id"]
                return unpack(http(base, "GET", f"/studies/{sid}/bundle").content)
            except Exception:
                if sid:
                    try:
                        http(base, "DELETE", f"/studies/{sid}/draft", timeout=(3, 5))
                    except Exception:
                        pass
                raise

        def done(bundle):
            self.install(bundle)
            self.dirty = True

        self.run(upload_and_open, done, "Загрузка КТ во временное хранилище...")

    def open_selected(self):
        items = self.selected_studies()
        if len(items) != 1:
            QMessageBox.information(self, "Выбор", "Выберите одно исследование.")
            return
        sid = items[0].data(0, Qt.UserRole)
        base = self.base()
        self.guard(
            lambda: self.run(
                lambda: unpack(http(base, "GET", f"/studies/{sid}/bundle").content),
                self.install,
            )
        )

    def poll(self):
        if not self.job_id or self.busy:
            return
        base = self.base()
        jid = self.job_id
        sid = self.panel.info["id"]

        def fn():
            j = http(base, "GET", f"/jobs/{jid}").json()
            if j["status"] == "done":
                j["bundle"] = unpack(
                    http(
                        base,
                        "GET",
                        f"/studies/{sid}/bundle",
                        params={"automatic": True},
                    ).content
                )
            return j

        def done(j):
            state = {
                "queued": "В очереди",
                "running": "Обработка",
                "done": "Обработка завершена",
                "error": "Ошибка",
                "connection_error": "Нет связи с сервером",
            }.get(j["status"], j["status"])
            self.status.showMessage(
                f'{state}: {j["progress"]}%'
                + (
                    " – " + j.get("error", "")
                    if j["status"] == "connection_error"
                    else ""
                )
            )
            if j["status"] == "error":
                self.job_id = None
                self.job_slice = None
                QMessageBox.critical(self, "Сегментация", j.get("error", "Ошибка"))
            elif j["status"] == "done":
                self.job_id = None
                _, mask, info = j["bundle"]
                z = self.job_slice
                self.job_slice = None
                if z is None:
                    self.panel.mask = mask
                    self.editor.undo_stack.clear()
                    self.editor.redo_stack.clear()
                else:
                    before = self.editor.capture(z)
                    self.panel.mask[z] = mask[z]
                    self.panel.info["has_mask"] = True
                    self.editor.commit(before)
                self.panel.info.update(has_mask=True, model=info["model"])
                self.panel.leave_3d()
                self.panel.refresh()
                self.update_slice_marks()
                self.mark_mask_changed()

        def query():
            try:
                return fn()
            except Exception as e:
                if "HTTP 404" in str(e):
                    return {"status": "error", "progress": 0, "error": str(e)}
                return {"status": "connection_error", "progress": 0, "error": str(e)}

        self.run(query, done, label=None, block_ui=False)

    def mark_mask_changed(self):
        self.dirty = True
        self.report_stale = bool(self.report.toPlainText().strip())
        if self.report_stale:
            self.status.showMessage(
                "Маска изменена. Числа в заключении требуют проверки/обновления."
            )

    def predict_series(self, checked=False):
        self.start_prediction(None)

    def predict_slice(self, checked=False):
        if self.panel:
            self.start_prediction(self.panel.index)

    def start_prediction(self, z):
        if not self.panel or self.job_id or self.busy:
            return
        if z is None and self.panel.info["has_mask"]:
            if (
                QMessageBox.question(
                    self,
                    "Повторная обработка",
                    "Заменить текущую маску всей серии новым предсказанием? Отменить можно кнопкой «Отменить изменения».",
                    QMessageBox.Yes | QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        sid = self.panel.info["id"]
        base = self.base()
        params = {"model": self.editor.model.currentData() or ""}
        if z is not None:
            params["slice_index"] = z

        def done(v):
            self._session_has_uploads = True
            self.job_id = v["job_id"]
            self.job_slice = z
            self.status.showMessage("Задача отправлена")

        self.run(
            lambda: http(base, "POST", f"/studies/{sid}/predict", params=params).json(),
            done,
        )

    def save_edit(self, editor, after=None):
        if editor is not self.editor or self.busy or self.job_id:
            return
        self.saved_mask = self.panel.mask.copy()
        self.saved_has_mask = bool(self.panel.info["has_mask"])
        self.panel.refresh()
        self.mark_mask_changed()
        editor.undo_stack.clear()
        editor.redo_stack.clear()
        editor.update_hint()
        self.status.showMessage(
            "Изменения применены. Для записи на сервер нажмите «Сохранить исследование»."
        )
        if after:
            after()

    def revert_edit(self, editor):
        if editor is not self.editor:
            return
        self.panel.mask = self.saved_mask.copy()
        self.panel.info["has_mask"] = self.saved_has_mask
        editor.undo_stack.clear()
        editor.redo_stack.clear()
        editor.clear_selection()
        self.panel.leave_3d()
        self.panel.refresh()
        self.update_slice_marks()
        editor.update_hint()
        self.status.showMessage(
            "Изменения отменены: восстановлена последняя сохранённая версия."
        )

    def generate(self):
        if not self.panel:
            return
        if self.job_id:
            QMessageBox.information(
                self,
                "Обработка",
                "Дождитесь завершения обработки перед формированием заключения.",
            )
            return
        dialog = ReportDialog(self)
        dialog.exec_()

    def report_template(self):
        info = self.panel.info
        meta = info["metadata"]
        lines = [f'Исследование: {info["name"]}']
        for key, label in [
            ("PatientID", "Идентификатор пациента"),
            ("StudyDate", "Дата исследования"),
            ("Modality", "Модальность"),
            ("Manufacturer", "Производитель"),
        ]:
            if meta.get(key):
                lines.append(f"{label}: {meta[key]}")
        lines.extend(
            [
                "",
                summary(info, self.panel.mask),
                "",
                "Показатели рассчитаны по текущей маске и требуют проверки специалистом.",
                "",
                "Комментарий специалиста:",
                "",
            ]
        )
        return "\n".join(lines)

    def save(self, checked=False, after=None):
        if not self.panel or self.job_id or self.busy:
            return
        if self.report_stale:
            if (
                QMessageBox.question(
                    self,
                    "Заключение",
                    "Маска менялась после создания текста. Сохранить без автоматического обновления заключения?",
                    QMessageBox.Yes | QMessageBox.No,
                )
                != QMessageBox.Yes
            ):
                return
        info = self.panel.info
        draft = self.is_draft()
        folder_name = ""
        if draft:
            original = info.get("original_name") or info["name"]
            stem = (
                original[:-7]
                if original.lower().endswith(".nii.gz")
                else Path(original).stem
            )
            suggested = (
                re.sub(r"[^A-Za-z0-9_-]", "_", stem).strip("_-")[:64] or "study_001"
            )
            suggested = info.get("_proposed_name", suggested)
            while True:
                name, ok = QInputDialog.getText(
                    self,
                    "Первое сохранение",
                    "Название папки исследования (латиница, цифры, _ и -; до 64 символов):",
                    text=suggested,
                )
                if not ok:
                    return
                name = name.strip()
                suggested = name
                reserved = {"CON", "PRN", "AUX", "NUL"} | {
                    f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)
                }
                if (
                    re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name)
                    and name.upper() not in reserved
                ):
                    folder_name = name
                    info["_proposed_name"] = name
                    break
                QMessageBox.warning(
                    self,
                    "Название папки",
                    "Используйте латинские буквы, цифры, _ и -. Начните с буквы или цифры; зарезервированные имена Windows не допускаются.",
                )
        sid = info["id"]
        base = self.base()
        buffer = io.BytesIO()
        np.save(buffer, self.panel.mask, allow_pickle=False)
        payload = buffer.getvalue()
        payload_mask = self.panel.mask.copy()
        data = dict(
            report=self.report.toPlainText(),
            model=info.get("model") or "",
            has_mask=str(info["has_mask"]).lower(),
            base_revision=str(info["revision"]),
            folder_name=folder_name,
        )

        def done(value):
            info.update(
                revision=value["revision"],
                metrics=value["metrics"],
                saved=True,
                name=value.get("name", info["name"]),
                storage_name=value.get("storage_name"),
            )
            self.panel.title.setText(info["name"])
            self.dirty = False
            self.saved_mask = payload_mask
            self.saved_has_mask = bool(info["has_mask"])
            if info["has_mask"]:
                self.panel.server_hash = mask_hash(payload_mask)
            if self.editor:
                self.editor.undo_stack.clear()
                self.editor.redo_stack.clear()
                self.editor.update_hint()
            if after:
                after()
            else:
                self.refresh_history()

        self.run(
            lambda: http(
                base,
                "POST",
                f"/studies/{sid}/save",
                files={"mask": ("mask.npy", payload)},
                data=data,
            ).json(),
            done,
            "Сохранение исследования...",
        )

    def compare(self):
        items = self.selected_studies()
        if len(items) != 2:
            QMessageBox.information(self, "Выбор", "Выберите два исследования с Ctrl.")
            return
        names = [i.text(0) for i in items]
        first, ok = QInputDialog.getItem(
            self, "Порядок", "Какое исследование считать «было»?", names, 0, False
        )
        if not ok:
            return
        k = names.index(first)
        ids = [items[k].data(0, Qt.UserRole), items[1 - k].data(0, Qt.UserRole)]
        base = self.base()

        def done(bundles):
            self.close_compare()
            self.comparison = Comparison(self, bundles)
            self.center.addWidget(self.comparison)
            self.center.setCurrentWidget(self.comparison)
            self.right_holder.setEnabled(False)
            self.status.showMessage(
                "Сравнение открыто. Для возврата нажмите «Закрыть сравнение»."
            )

        self.run(
            lambda: [
                unpack(http(base, "GET", f"/studies/{sid}/bundle").content)
                for sid in ids
            ],
            done,
            "Загрузка сравнения...",
        )

    def closeEvent(self, event):
        if self._close_authorized:
            self._finish_close(event)
            return
        if self.busy or self.job_id:
            QMessageBox.information(
                self, "Занято", "Дождитесь завершения текущей задачи."
            )
            event.ignore()
            return
        if self.editor and self.editor.has_unsaved():
            self.dirty = True
        if not self.dirty:
            event.ignore()
            self.cleanup_before_exit()
            return
        message = QMessageBox(self)
        message.setWindowTitle("Изменения")
        message.setIcon(QMessageBox.Question)
        message.setText(
            "Сохранить исследование на сервере перед выходом?"
            if self.is_draft()
            else "Сохранить изменения на сервере перед выходом?"
        )
        message.setInformativeText(
            "Несохранённое новое исследование будет удалено из временного хранилища."
            if self.is_draft()
            else "Уже сохранённое исследование не будет удалено."
        )
        message.setStandardButtons(
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
        )
        message.button(QMessageBox.Save).setText("Сохранить")
        message.button(QMessageBox.Discard).setText("Не сохранять")
        message.button(QMessageBox.Cancel).setText("Отмена")
        message.setDefaultButton(QMessageBox.Save)
        message.setEscapeButton(QMessageBox.Cancel)
        answer = message.exec_()
        event.ignore()
        if answer == QMessageBox.Cancel:
            return
        if answer == QMessageBox.Discard:
            self.cleanup_before_exit()
            return
        self.save(after=self.cleanup_before_exit)

    def cleanup_before_exit(self):
        if self.busy:
            return
        if not self._session_has_uploads:
            self.dirty = False
            self._close_authorized = True
            QTimer.singleShot(0, self.close)
            return
        base = self.base()

        def request():
            try:
                http(base, "DELETE", "/session/temporary", timeout=(3, 8))
                return None
            except Exception as e:
                return str(e)

        def done(error):
            if error:
                answer = QMessageBox.question(
                    self,
                    "Очистка не подтверждена",
                    "Сервер не подтвердил очистку временных данных:\n"
                    + error
                    + "\n\nЗакрыть приложение? При новой версии сервера остатки удалит автоматическая очистка после истечения срока хранения.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer != QMessageBox.Yes:
                    return
            self.dirty = False
            self._close_authorized = True
            QTimer.singleShot(0, self.close)

        self.run(request, done, "Очистка временных файлов перед выходом...")

    def _close_after_save(self):
        self.cleanup_before_exit()

    def _finish_close(self, event):
        self._closing = True
        self.timer.stop()
        self.health_timer.stop()
        if any(task.isRunning() for task in self.tasks):
            # Keep QThread owners alive until background requests finish.
            event.ignore()
            self.hide()
            QTimer.singleShot(100, self.close)
            return
        event.accept()


if __name__ == "__main__":
    if hasattr(Qt, "AA_DisableWindowContextHelpButton"):
        QApplication.setAttribute(Qt.AA_DisableWindowContextHelpButton, True)
    app = QApplication(sys.argv)

    translator = QTranslator(app)

    translations_path = QLibraryInfo.location(QLibraryInfo.TranslationsPath)

    if translator.load("qtbase_ru", translations_path):
        app.installTranslator(translator)
    else:
        print(
            "Не найден перевод Qt: qtbase_ru.qm. "
            f"Папка переводов: {translations_path}"
        )

    window = Main()
    window.showMaximized()
    sys.exit(app.exec_())