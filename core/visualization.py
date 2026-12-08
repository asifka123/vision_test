import cv2
import numpy as np


def class_color(class_id: int) -> tuple:
    hue = (class_id * 47 + 10) % 180
    bgr = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in bgr)


def draw_predictions(image, predictions, hidden=(), highlight=None, mask_alpha=0.45):
    """Return an annotated copy. `highlight` is an index into `predictions`."""
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(1, round(min(h, w) / 400))
    font = max(0.4, min(h, w) / 1300)
    visible = [(i, p) for i, p in enumerate(predictions) if p.class_id not in hidden]
    for i, p in visible:
        m = p.segmentation_mask
        if m is not None and tuple(m.full_shape) == (h, w):
            mh, mw = m.data.shape
            region = out[m.y:m.y + mh, m.x:m.x + mw]
            sel = m.data[:region.shape[0], :region.shape[1]]
            alpha = 0.7 if i == highlight else mask_alpha
            region[sel] = (region[sel] * (1 - alpha) + np.array(class_color(p.class_id)) * alpha).astype(np.uint8)
    for i, p in visible:
        color = class_color(p.class_id)
        x0, y0, x1, y1 = (int(round(v)) for v in p.bbox_xyxy)
        if i == highlight:
            cv2.rectangle(out, (x0, y0), (x1, y1), (255, 255, 255), thick * 4)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thick * (2 if i == highlight else 1))
        label = f"{p.class_name} {p.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        ty = y0 - th - base if y0 - th - base >= 0 else y0
        cv2.rectangle(out, (x0, ty), (x0 + tw + 2, ty + th + base), color, -1)
        cv2.putText(out, label, (x0 + 1, ty + th), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0),
                    thick, cv2.LINE_AA)
    return out
