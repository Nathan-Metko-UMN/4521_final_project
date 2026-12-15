"""Unlit plates side by side: synthetic training data (top) and real development footage (bottom).

Usage (from the project root):
    python tools/compare_unlit.py [synth sets ...]     # default: synth9 synth9_dark synth9_black
    -> figures/examples/unlit_synth_vs_real.jpg

Real frames come from the development footage only (taber_outside1, taber_inside1, taber_inside2,
mixed_seen), every unlit plate there (any number). Each cut-out is centred on one plate and 3.5 plate
widths across, with no outline drawn on it; the caption gives the plate's width in pixels once the
frame is scaled to 416 (what the model sees). Random picks, seed 0. The sheet shows real frames:
do not publish or commit it.
"""
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEV = ["taber_outside1", "taber_inside1", "taber_inside2", "mixed_seen"]
CELL, COLS, ROWS = 150, 9, 4


def unlit(folder):
    """(image path, quad) for every unlit plate (colour 2) labelled in folder/labels."""
    out = []
    for lf in sorted((folder / "labels").glob("*.txt")):
        for line in lf.read_text().splitlines():
            v = line.split()
            if len(v) == 10 and v[0] == "2":
                out.append((folder / "images" / f"{lf.stem}.jpg", np.float32(v[2:]).reshape(4, 2)))
    return out


def cut(path, q):
    img = cv2.imread(str(path))
    if img is None:
        img = cv2.imread(str(path.with_suffix(".png")))
    width = float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    r = max(24.0, 1.75 * width)
    c = q.mean(0)
    s = CELL / (2 * r)
    m = np.float32([[s, 0, CELL / 2 - s * c[0]], [0, s, CELL / 2 - s * c[1]]])
    tile = cv2.warpAffine(img, m, (CELL, CELL), flags=cv2.INTER_CUBIC, borderValue=(128, 128, 128))
    cap = np.full((18, CELL, 3), 255, np.uint8)
    cv2.putText(cap, f"{width * 416 / max(img.shape[:2]):.0f} px at 416", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (60, 60, 60), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([tile, cap]), 0, 4, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def block(title, items):
    cells = [cut(p, q) for p, q in items]
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLS)
    grid = np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)])
    head = np.full((34, grid.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([head, grid])


def main():
    sets = sys.argv[1:] or ["synth9", "synth9_dark", "synth9_black"]
    rng = random.Random(0)
    n = COLS * ROWS
    synth = [x for s in sets for x in unlit(ROOT / "data" / s / "train")]
    real = [x for g in DEV for x in unlit(ROOT / "data/real/robot_cameras" / g)]
    print(f"unlit plates: synthetic {len(synth)} ({', '.join(sets)}), real development {len(real)}")
    out = np.vstack([block(f"SYNTHETIC training data ({' + '.join(sets)}), {n} of {len(synth)} unlit plates",
                           rng.sample(synth, n)),
                     np.full((16, COLS * (CELL + 4), 3), 255, np.uint8),
                     block(f"REAL development footage, {min(n, len(real))} of {len(real)} unlit plates",
                           rng.sample(real, min(n, len(real))))])
    dest = ROOT / "figures/examples/unlit_synth_vs_real.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
