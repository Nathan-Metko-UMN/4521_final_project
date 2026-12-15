"""Look at a synthetic data version: whole training images with their labels, and its unlit plates.

Usage (from the project root):
    python tools/show_synth.py [version]          # default 10 -> figures/synth10/{overview,unlit}.jpg

overview.jpg: 12 training images picked at random (seed 0): 8 from the main set, 2 from the dark set,
2 from the black set. Each labelled plate has its light-bar box drawn in its colour (blue, red, or
white for unlit). Yellow marks an unlit plate the generator dropped from the labels because it is too
faint to read. Plates with no outline are ones the labels leave out on purpose (numbers we do not
detect, and plates that are cut off or too small).

unlit.jpg: close-ups, 3.5 plate widths across, with nothing drawn on them. Top: unlit plates kept in
the labels. Bottom: unlit plates dropped as unreadable. The caption gives the contrast inside the
plate (95th minus 5th percentile of grey, the generator's measure; plates under 30 are dropped) and
the width between the light bars in pixels.

Only synthetic images are used, so these sheets may be shared.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from image_generation import plate_contrast  # noqa: E402

COLOURS = {"blue": (230, 120, 30), "red": (40, 40, 230), "off": (255, 255, 255)}
DROPPED = (0, 230, 255)
SIDE = 400                 # size of one whole image on the overview sheet
CELL, COLS, ROWS = 150, 9, 3


def entries(folder):
    return json.loads((folder / "labels.json").read_text())


def caption(img, text, h=22):
    cap = np.full((h, img.shape[1], 3), 255, np.uint8)
    cv2.putText(cap, text, (4, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    return np.vstack([img, cap])


def header(width, text):
    head = np.full((36, width, 3), 255, np.uint8)
    cv2.putText(head, text, (6, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return head


def whole(folder, e, name):
    img = cv2.imread(str(folder / e["file"]))
    s = SIDE / img.shape[1]
    img = cv2.resize(img, (SIDE, round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    dropped = [p for p in e.get("unlabelled", []) if p.get("unreadable")]
    for p in e["plates"]:
        q = (np.float32(p["lightbar_tl_bl_br_tr"]) * s).round().astype(np.int32)
        cv2.polylines(img, [q], True, COLOURS[p["color"]], 2, cv2.LINE_AA)
    for p in dropped:
        q = (np.float32(p["lightbar_tl_bl_br_tr"]) * s).round().astype(np.int32)
        cv2.polylines(img, [q], True, DROPPED, 2, cv2.LINE_AA)
    n = {c: sum(p["color"] == c for p in e["plates"]) for c in COLOURS}
    text = f"{name}  blue {n['blue']}  red {n['red']}  unlit {n['off']}"
    if dropped:
        text += f"  dropped {len(dropped)}"
    return cv2.copyMakeBorder(caption(img, text), 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def close_up(path, q):
    img = cv2.imread(str(path))
    width = float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    r = max(24.0, 1.75 * width)
    c = q.mean(0)
    s = CELL / (2 * r)
    m = np.float32([[s, 0, CELL / 2 - s * c[0]], [0, s, CELL / 2 - s * c[1]]])
    tile = cv2.warpAffine(img, m, (CELL, CELL), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128))
    con = plate_contrast(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), q)
    cell = caption(tile, f"contrast {con:.0f}, {width:.0f} px", 18)
    return cv2.copyMakeBorder(cell, 0, 4, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def grid(cells, cols, blank):
    cells = cells + [blank] * (-len(cells) % cols)
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])


def main():
    v = sys.argv[1] if len(sys.argv) > 1 else "10"
    sets = [(f"synth{v}", "main", 8), (f"synth{v}_dark", "dark", 2), (f"synth{v}_black", "black", 2)]
    rng = random.Random(0)
    out_dir = ROOT / "figures" / f"synth{v}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cells, kept, dropped = [], [], []
    for folder, name, k in sets:
        d = ROOT / "data" / folder / "train"
        es = entries(d)
        cells += [whole(d, e, name) for e in rng.sample(es, k)]
        for e in es:
            path = d / e["file"]
            kept += [(path, p) for p in e["plates"] if p["color"] == "off"]
            dropped += [(path, p) for p in e.get("unlabelled", []) if p.get("unreadable")]
    sheet = grid(cells, 4, np.full_like(cells[0], 255))
    title = (f"Version {v} training images, 12 at random (8 main, 2 dark, 2 black).  "
             "Outline = label: blue, red, white = unlit; yellow = unlit dropped as unreadable")
    cv2.imwrite(str(out_dir / "overview.jpg"), np.vstack([header(sheet.shape[1], title), sheet]),
                [cv2.IMWRITE_JPEG_QUALITY, 90])

    n = COLS * ROWS
    blocks = []
    for label, items in [("KEPT in the labels", kept), ("DROPPED as unreadable (contrast under 30)", dropped)]:
        pick = rng.sample(items, min(n, len(items)))
        tiles = [close_up(p, np.float32(e["lightbar_tl_bl_br_tr"])) for p, e in pick]
        g = grid(tiles, COLS, np.full_like(tiles[0], 255))
        blocks += [header(g.shape[1], f"Unlit plates {label}: {len(pick)} of {len(items)}, all three sets"), g]
    cv2.imwrite(str(out_dir / "unlit.jpg"), np.vstack(blocks), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"unlit kept {len(kept)}, dropped {len(dropped)}; wrote figures/synth{v}/overview.jpg and unlit.jpg")


if __name__ == "__main__":
    main()
