"""Sheets of the proposed version 11 generator, synthetic images only (safe to share).

Usage (from the project root):
    python image_generation.py --out data/synth11_try --n 300 --seed 7 --workers 12 --features v11
    python tools/show_v11_idea.py              # -> figures/synth11_try/near.jpg, blue.jpg

near.jpg: 8 images, each shown plain and marked up: green = labelled plates, magenta = the new
"near" distractors with their kind (bar, pair, dots, glint, edge).
blue.jpg: close-ups of blue plates, version 10 (top) against the version 11 trial (bottom).
"""
import json
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TRY, OLD = ROOT / "data/synth11_try", ROOT / "data/synth10/train"
OUT = ROOT / "figures/synth11_try"
T = 300


def title(img, text):
    head = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(head, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, img])


def near_sheet(records):
    picks = [r for r in records if r.get("near") and any(p["gap_px"] >= 25 for p in r["plates"])]
    random.Random(1).shuffle(picks)
    tiles = []
    for r in picks[:8]:
        img = cv2.imread(str(TRY / r["file"]))
        marked = img.copy()
        for p in r["plates"]:
            cv2.polylines(marked, [np.int32(p["lightbar_tl_bl_br_tr"])], True, (0, 255, 0), 1, cv2.LINE_AA)
        for n in r["near"]:
            (x0, y0), (x1, y1) = n["box"]
            cv2.rectangle(marked, (int(x0) - 2, int(y0) - 2), (int(x1) + 2, int(y1) + 2), (255, 0, 255), 1)
            cv2.putText(marked, n["kind"], (int(x0), max(10, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 0, 255), 1, cv2.LINE_AA)
        a = title(cv2.resize(img, (T, T)), Path(r["file"]).name)
        b = title(cv2.resize(marked, (T, T)), "green plate, magenta new distractor")
        tiles.append(np.hstack([a, np.full((T + 22, 4, 3), 255, np.uint8), b]))
    rows = [np.hstack([tiles[i], np.full((T + 22, 16, 3), 255, np.uint8), tiles[i + 1]]) for i in range(0, len(tiles) - 1, 2)]
    sheet = np.vstack([np.vstack([r, np.full((8, r.shape[1], 3), 255, np.uint8)]) for r in rows])
    cv2.imwrite(str(OUT / "near.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])


def crops(folder, records, n, seed):
    out = []
    rs = list(records)
    random.Random(seed).shuffle(rs)
    for r in rs:
        for p in r["plates"]:
            if p["color"] == "blue" and 20 <= p["gap_px"] <= 120:
                img = cv2.imread(str(folder / r["file"]))
                q = np.float32(p["lightbar_tl_bl_br_tr"])
                c, s = q.mean(0), 1.6 * np.ptp(q, 0).max()
                x0, y0 = (c - s / 2).astype(int)
                pad = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT)
                crop = pad[y0 + 200:y0 + 200 + int(s), x0 + 200:x0 + 200 + int(s)]
                out.append(cv2.resize(crop, (110, 110)))
                break
        if len(out) == n:
            break
    return np.hstack([np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255) for c in out])


def blue_sheet(records):
    old = json.loads((OLD / "labels.json").read_text())
    top = title(crops(OLD, old, 12, 0), "version 10 (synth10): blue plates, random")
    bottom = title(crops(TRY, records, 12, 0), "version 11 trial: blue LEDs blue, not violet; blown-out bars keep a blue halo")
    w = max(top.shape[1], bottom.shape[1])
    cv2.imwrite(str(OUT / "blue.jpg"), np.vstack([top, np.full((10, w, 3), 255, np.uint8), bottom]), [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = json.loads((TRY / "labels.json").read_text())
    near_sheet(records)
    blue_sheet(records)
    print("wrote", OUT / "near.jpg", "and", OUT / "blue.jpg")


if __name__ == "__main__":
    main()
