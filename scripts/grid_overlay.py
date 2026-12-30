"""Draw a numbered grid for hallucination localization."""

import math

import cv2
import numpy as np


def get_grid_cell_size(H: int, W: int, rows: int = 16, cols: int = 16) -> tuple[int, int]:
    """Round cell dimensions up to cover the image."""
    cell_h = math.ceil(H / rows)
    cell_w = math.ceil(W / cols)
    return cell_h, cell_w


def draw_grid_and_labels(
    img: np.ndarray,
    rows: int = 16,
    cols: int = 16,
    line_color: tuple[int, int, int] = (255, 255, 255),
    line_thickness: int = 1,
    label_bg_color: tuple[int, int, int] = (0, 0, 0),
    label_text_color: tuple[int, int, int] = (255, 255, 255),
    label_alpha: float = 0.75,
) -> np.ndarray:
    """Return a copy with cells numbered from one in row-major order."""
    H, W = img.shape[:2]
    cell_h, cell_w = get_grid_cell_size(H, W, rows, cols)
    out = img.copy()
    overlay = out.copy()

    for i in range(rows + 1):
        y = min(i * cell_h, H - 1)
        cv2.line(out, (0, y), (W - 1, y), line_color, line_thickness)

    for j in range(cols + 1):
        x = min(j * cell_w, W - 1)
        cv2.line(out, (x, 0), (x, H - 1), line_color, line_thickness)

    # Fit the largest cell number within the target label height.
    target_h = max(cell_h // 3, 8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    lo, hi = 0.05, 4.0
    for _ in range(20):
        mid = (lo + hi) / 2
        (_tw, th), bl = cv2.getTextSize("256", font, mid, 1)
        if th + bl <= target_h * 0.85:
            lo = mid
        else:
            hi = mid
    auto_scale = lo
    pad = max(round(target_h * 0.1), 1)

    label_rects: list[tuple[int, int, int, int]] = []

    for i in range(rows):
        for j in range(cols):
            cell_number = i * cols + j + 1
            text = str(cell_number)

            (text_w, text_h), baseline = cv2.getTextSize(text, font, auto_scale, 1)

            cx = j * cell_w + cell_w // 2
            cy = i * cell_h + cell_h // 2

            bg_w = text_w + pad * 2
            bg_h = text_h + baseline + pad * 2
            bg_x1 = cx - bg_w // 2
            bg_y1 = cy - bg_h // 2
            bg_x2 = bg_x1 + bg_w
            bg_y2 = bg_y1 + bg_h

            bg_x1 = max(bg_x1, 0)
            bg_y1 = max(bg_y1, 0)
            bg_x2 = min(bg_x2, W - 1)
            bg_y2 = min(bg_y2, H - 1)

            label_rects.append((bg_x1, bg_y1, bg_x2, bg_y2))

            if bg_x2 > bg_x1 and bg_y2 > bg_y1:
                cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), label_bg_color, -1)

            text_x = bg_x1 + pad
            text_y = bg_y2 - baseline - pad
            cv2.putText(
                out, text, (text_x, text_y), font, auto_scale, label_text_color, 1, cv2.LINE_AA
            )
            cv2.putText(
                overlay, text, (text_x, text_y), font, auto_scale, label_text_color, 1, cv2.LINE_AA
            )

    # Blend only the label backgrounds to keep the numbers legible.
    alpha_mask = np.zeros((H, W), dtype=np.float32)
    for bg_x1, bg_y1, bg_x2, bg_y2 in label_rects:
        if bg_x2 > bg_x1 and bg_y2 > bg_y1:
            alpha_mask[bg_y1:bg_y2, bg_x1:bg_x2] = label_alpha

    alpha_3ch = np.stack([alpha_mask] * 3, axis=-1)
    result = (overlay * alpha_3ch + out * (1 - alpha_3ch)).astype(np.uint8)

    return result
