import logging
import os
import sys

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
# On Windows, PyTorch must be imported before PyQt6 or its DLLs can fail to initialise.
try:
    import torch  # noqa: F401
except Exception:
    logging.getLogger(__name__).warning("PyTorch unavailable: .pt models cannot be loaded", exc_info=True)

from PyQt6.QtWidgets import QApplication, QMessageBox

from app.context import AppContext
from app.main_window import MainWindow
from app.settings_manager import Settings


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("embsys_vision_testbench")
    try:
        ctx = AppContext(Settings())
    except Exception as exc:
        logging.exception("Start-up failed")
        QMessageBox.critical(None, "Vision TestBench cannot start",
                             f"{exc}\n\nCheck the data folder setting in config.yaml.")
        return 1

    def hook(kind, value, tb):
        logging.getLogger("unhandled").error("Unhandled error", exc_info=(kind, value, tb))
        QMessageBox.critical(None, "Unexpected error", f"{kind.__name__}: {value}\n\nDetails are in the log.")

    sys.excepthook = hook
    window = MainWindow(ctx)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
