import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QGraphicsScene, QGraphicsView


def to_pixmap(bgr: np.ndarray) -> QPixmap:
    h, w = bgr.shape[:2]
    data = np.ascontiguousarray(bgr)
    return QPixmap.fromImage(QImage(data.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy())


class ImageViewer(QGraphicsView):
    """Wheel to zoom, drag to pan, double-click to fit."""
    clicked = pyqtSignal(float, float)
    roi_changed = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = self.scene().addPixmap(QPixmap())
        self._fitted = True
        self._press = None
        self._roi_mode = False
        self._roi_start = None
        self._roi_item = None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setAcceptDrops(False)  # let the page receive dropped files
        self.setMinimumSize(200, 200)

    def set_image(self, bgr):
        if bgr is None:
            self._item.setPixmap(QPixmap())
            self.scene().setSceneRect(0, 0, 1, 1)
            return
        old = self._item.pixmap().size()
        self._item.setPixmap(to_pixmap(bgr))
        self.scene().setSceneRect(self._item.boundingRect())
        if old != self._item.pixmap().size() or self._fitted:
            self.fit()

    def fit(self):
        self._fitted = True
        if not self._item.pixmap().isNull():
            self.fitInView(self._item, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom(self, factor):
        scale = self.transform().m11() * factor
        if 0.02 <= scale <= 50:
            self._fitted = False
            self.scale(factor, factor)

    def set_roi_mode(self, enabled):
        self._roi_mode = bool(enabled)
        self.setDragMode(QGraphicsView.DragMode.NoDrag if enabled
                         else QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if enabled
                                  else Qt.CursorShape.ArrowCursor)

    def clear_roi(self):
        if self._roi_item is not None:
            self.scene().removeItem(self._roi_item)
            self._roi_item = None
        self.roi_changed.emit(None)

    def _bounded_point(self, point):
        rect = self._item.sceneBoundingRect()
        return QPointF(min(max(point.x(), rect.left()), rect.right()),
                       min(max(point.y(), rect.top()), rect.bottom()))

    def mouseMoveEvent(self, event):
        if self._roi_mode and self._roi_start is not None:
            end = self._bounded_point(self.mapToScene(event.position().toPoint()))
            rect = QRectF(self._roi_start, end).normalized()
            if self._roi_item is not None:
                self._roi_item.setRect(rect)
            return
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if (self._roi_mode and event.button() == Qt.MouseButton.LeftButton
                and not self._item.pixmap().isNull()):
            point = self._bounded_point(self.mapToScene(event.position().toPoint()))
            self._roi_start = point
            if self._roi_item is not None:
                self.scene().removeItem(self._roi_item)
            pen = QPen(QColor(0, 220, 255), 2, Qt.PenStyle.DashLine)
            self._roi_item = self.scene().addRect(QRectF(point, point), pen)
            return
        self._press = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._roi_mode and self._roi_start is not None and event.button() == Qt.MouseButton.LeftButton:
            end = self._bounded_point(self.mapToScene(event.position().toPoint()))
            rect = QRectF(self._roi_start, end).normalized().intersected(self._item.sceneBoundingRect())
            self._roi_start = None
            if rect.width() < 2 or rect.height() < 2:
                self.clear_roi()
            else:
                self._roi_item.setRect(rect)
                self.roi_changed.emit((rect.left(), rect.top(), rect.right(), rect.bottom()))
            return
        super().mouseReleaseEvent(event)
        if self._press is not None and (event.position() - self._press).manhattanLength() < 4:
            p: QPointF = self.mapToScene(event.position().toPoint())
            self.clicked.emit(p.x(), p.y())
        self._press = None

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def mouseDoubleClickEvent(self, event):
        self.fit()

