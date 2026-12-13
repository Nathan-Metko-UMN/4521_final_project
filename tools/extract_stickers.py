"""Cut armor stickers out of rendered manual pages and save them as RGBA textures.

Usage: python extract_stickers.py <pages_dir> <out_dir>

<pages_dir> holds page_1.png, page_2.png, ... rendered from the appendix of the
RoboMaster Robot Specification Manual (two sticker figures per page).
Output PNGs: black sticker, white symbol, transparent outside the outline and
inside the four screw holes.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

# (page number, figure index on that page from the top, output name)
WANTED = [
    (1, 0, "large_1"),
    (2, 0, "small_3"),
    (3, 0, "small_sentry"),
]


def find_figures(gray):
    """Return bounding boxes (x0, y0, x1, y1) of the big dark sticker blobs."""
    dark = (gray < 110).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w > gray.shape[1] * 0.3 and h > gray.shape[0] * 0.15:
            boxes.append((x, y, x + w, y + h))
    return sorted(boxes, key=lambda b: b[1])


def cut(gray, box):
    x0, y0, x1, y1 = box
    crop = gray[y0:y1, x0:x1]
    h, w = crop.shape
    white = (crop >= 110).astype(np.uint8)

    # Anything white that is connected to the crop border lies outside the sticker.
    padded = cv2.copyMakeBorder(white, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
    outside = labels == labels[0, 0]

    # Screw holes: small, round white blobs.
    holes = np.zeros_like(outside)
    for i in range(1, n):
        if i == labels[0, 0]:
            continue
        bx, by, bw, bh, area = stats[i]
        round_ = 0.8 < bw / bh < 1.25 and area > 0.7 * bw * bh
        small = 0.02 * w < bw < 0.12 * w  # ignore single-pixel specks on glyph edges
        if round_ and small:
            holes |= labels == i

    alpha = np.where(outside | holes, 0, 255).astype(np.uint8)[1:-1, 1:-1]
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.8)  # soften the cut edge slightly
    rgba = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGRA)
    rgba[..., 3] = alpha
    return rgba, int(holes.any())


def main(pages_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for page, idx, name in WANTED:
        gray = cv2.imread(str(Path(pages_dir) / f"page_{page}.png"), cv2.IMREAD_GRAYSCALE)
        boxes = find_figures(gray)
        rgba, has_holes = cut(gray, boxes[idx])
        cv2.imwrite(str(out / f"{name}.png"), rgba)
        print(name, "size", rgba.shape[1], "x", rgba.shape[0],
              "figures on page", len(boxes), "holes found", bool(has_holes))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
