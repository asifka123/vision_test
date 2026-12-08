import sys

import cv2


def open_capture(source, width: int = 0, height: int = 0) -> cv2.VideoCapture:
    """source is a camera index (int) or a video file / stream URL (str)."""
    if isinstance(source, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
    else:
        cap = cv2.VideoCapture(source)
    if isinstance(source, int) and width and height:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras(max_index: int = 5) -> list[int]:
    found = []
    for i in range(max_index):
        cap = open_capture(i)
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(i)
        finally:
            cap.release()
    return found


def parse_source(text: str):
    text = text.strip()
    if text.lower().startswith("camera "):
        text = text.split()[1]
    return int(text) if text.isdigit() else text
