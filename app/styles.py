DARK = dict(bg="#14171c", panel="#1c2128", alt="#232a33", border="#303845", text="#e4e8ee",
            muted="#8d98a7", accent="#3d8bfd", accent2="#2f6fd0")
LIGHT = dict(bg="#f4f6f9", panel="#ffffff", alt="#eef1f6", border="#d4dae3", text="#1d2430",
             muted="#5f6b7a", accent="#2563eb", accent2="#1d4ed8")

TEMPLATE = """
QWidget {{ background: {bg}; color: {text}; font-size: 13px; }}
QLabel, QCheckBox {{ background: transparent; }}
QFrame#card, QGroupBox {{ background: {panel}; border: 1px solid {border}; border-radius: 8px; }}
QGroupBox {{ margin-top: 18px; padding: 8px; font-weight: 600; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; top: 2px; }}
QLabel#muted {{ color: {muted}; }}
QLabel#title {{ font-size: 20px; font-weight: 700; }}
QLabel#value {{ font-size: 22px; font-weight: 700; }}
QPushButton {{ background: {alt}; border: 1px solid {border}; border-radius: 6px; padding: 6px 12px; }}
QPushButton:hover {{ border-color: {accent}; }}
QPushButton:disabled {{ color: {muted}; border-color: {border}; }}
QPushButton#primary {{ background: {accent}; color: white; border: none; font-weight: 600; }}
QPushButton#primary:hover {{ background: {accent2}; }}
QPushButton#primary:disabled {{ background: {alt}; color: {muted}; }}
QListWidget#nav {{ background: {panel}; border: none; border-right: 1px solid {border}; font-size: 14px; }}
QListWidget#nav::item {{ padding: 12px 16px; }}
QListWidget#nav::item:selected {{ background: {alt}; color: {accent}; border-left: 3px solid {accent}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{ background: {alt}; border: 1px solid {border}; border-radius: 5px; padding: 4px 6px; }}
QTableWidget, QListWidget, QTreeWidget, QGraphicsView {{ background: {panel}; border: 1px solid {border}; alternate-background-color: {alt}; }}
QTableWidget::item:selected, QListWidget::item:selected {{ background: {accent}; color: white; }}
QHeaderView::section {{ background: {alt}; border: none; border-right: 1px solid {border}; padding: 5px; }}
QToolBar {{ background: {panel}; border-bottom: 1px solid {border}; spacing: 8px; padding: 6px; }}
QStatusBar {{ background: {panel}; border-top: 1px solid {border}; }}
QProgressBar {{ background: {alt}; border: 1px solid {border}; border-radius: 5px; text-align: center; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}
QTabBar::tab {{ background: {alt}; padding: 7px 16px; border: 1px solid {border}; }}
QTabBar::tab:selected {{ background: {accent}; color: white; }}
QSplitter::handle {{ background: {border}; }}
"""


def palette(theme):
    return LIGHT if theme == "light" else DARK


def stylesheet(theme):
    return TEMPLATE.format(**palette(theme))
