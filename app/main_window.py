from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QListWidget, QMainWindow,
                             QScrollArea, QSizePolicy, QStackedWidget, QToolBar, QWidget)

from app.pages.dashboard import DashboardPage
from app.pages.image_testing import ImageTestingPage
from app.pages.live_testing import LiveTestingPage
from app.pages.model_evaluation import ModelEvaluationPage
from app.pages.settings_page import SettingsPage
from app.pages.test_history import TestHistoryPage
from app.styles import stylesheet
from app.widgets.common import button, label
from app.widgets.model_selector import AddModelDialog, ModelManagerDialog

NAMES = ["Dashboard", "Image Testing", "Live Testing", "Model Evaluation", "Test History", "Settings"]


class MainWindow(QMainWindow):
    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle("embsys_vision_testbench")
        self.resize(1400, 860)
        self.apply_theme()

        bar = QToolBar()
        bar.setMovable(False)
        self.addToolBar(bar)
        bar.addWidget(label("  embsys_vision_testbench   ", "title"))
        bar.addWidget(button("Load model…", self.load_model))
        bar.addWidget(button("Model manager", lambda: ModelManagerDialog(ctx, self).exec()))
        self.model_label = label()
        bar.addWidget(self.model_label)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        logo_path = Path(__file__).resolve().parent / "assets" / "embsys_logo.png"
        if logo_path.exists():
            logo_label = QLabel()
            pix = QPixmap(str(logo_path)).scaledToHeight(32, Qt.TransformationMode.SmoothTransformation)
            logo_label.setPixmap(pix)
            logo_label.setContentsMargins(0, 0, 8, 0)
            bar.addWidget(logo_label)

        self.dashboard = DashboardPage(ctx, {
            "Load Model": self.load_model, "Start Image Test": lambda: self.go(1),
            "Start Live Test": lambda: self.go(2), "Open Previous Session": self.open_previous})
        self.image_page = ImageTestingPage(ctx)
        self.live_page = LiveTestingPage(ctx)
        self.eval_page = ModelEvaluationPage(ctx)
        self.history_page = TestHistoryPage(ctx)
        self.settings_page = SettingsPage(ctx)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.addItems(NAMES)
        self.nav.setFixedWidth(180)
        self.stack = QStackedWidget()
        for page in (self.dashboard, self.image_page, self.live_page, self.eval_page,
                     self.history_page, self.settings_page):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(page)
            self.stack.addWidget(area)
        layout.addWidget(self.nav)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        ctx.status.connect(lambda m: self.statusBar().showMessage(m))
        ctx.model_changed.connect(self.update_model)
        ctx.sessions_changed.connect(self.sessions_changed)
        ctx.models_changed.connect(self.dashboard.refresh)
        ctx.settings_changed.connect(self.apply_theme)
        ctx.settings_changed.connect(self.dashboard.refresh)
        self.nav.currentRowChanged.connect(self.show_page)
        self.nav.setCurrentRow(0)
        self.update_model()
        self.statusBar().showMessage(f"Ready · data folder: {ctx.data_dir}")

    def apply_theme(self):
        QApplication.instance().setStyleSheet(stylesheet(self.ctx.settings["theme"]))

    def go(self, index):
        self.nav.setCurrentRow(index)

    def show_page(self, index):
        self.stack.setCurrentIndex(index)
        page = [self.dashboard, self.image_page, self.live_page, self.eval_page,
                self.history_page, self.settings_page][index]
        if hasattr(page, "refresh") and index in (0, 3, 4):
            page.refresh()

    def sessions_changed(self):
        index = self.stack.currentIndex()
        if index == 0:
            self.dashboard.refresh()
        elif index == 4:
            self.history_page.refresh()

    def load_model(self):
        AddModelDialog(self.ctx, self).exec()

    def open_previous(self):
        self.go(4)
        sessions = self.ctx.repo.sessions()
        if sessions:
            self.history_page.sessions.selectRow(0)
            self.history_page.open_selected()
        else:
            self.statusBar().showMessage("There are no previous sessions yet")

    def update_model(self):
        model = self.ctx.engine.model
        if model and self.ctx.manager.active_id:
            row = self.ctx.repo.model(self.ctx.manager.active_id)
            self.model_label.setText(f"   Active model: {row['model_name']} · {model.task} · {model.device.upper()}")
        else:
            self.model_label.setText("   No model loaded")

    def closeEvent(self, event):
        self.statusBar().showMessage("Closing: releasing camera and workers…")
        self.live_page.shutdown()
        self.ctx.shutdown()
        super().closeEvent(event)
