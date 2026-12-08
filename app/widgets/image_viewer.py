import numpy as np
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPainter, QPixmap
from PyQt6.QtWidgets import QGraphicsScene, QGraphicsView


def to_pixmap(bgr: np.ndarray) -> QPixmap:
    h, w = bgr.shape[:2]
    data = np.ascontiguousarray(bgr)
    return QPixmap.fromImage(QImage(data.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy())


class ImageViewer(QGraphicsView):
    """Wheel to zoom, drag to pan, double-click to fit."""
    clicked = pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self._item = self.scene().addPixmap(QPixmap())
        self._fitted = True
        self._press = None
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

    def wheelEvent(self, event):
        self.zoom(1.2 if event.angleDelta().y() > 0 else 1 / 1.2)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def mouseDoubleClickEvent(self, event):
        self.fit()

    def mousePressEvent(self, event):
        self._press = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self._press is not None and (event.position() - self._press).manhattanLength() < 4:
            p: QPointF = self.mapToScene(event.position().toPoint())
            self.clicked.emit(p.x(), p.y())
        self._press = None
