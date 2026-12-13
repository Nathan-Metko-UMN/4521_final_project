"""Measure how armor plates look, from four light-bar corner labels.

Usage:
    python tools/measure_plates.py real   <dataset_dir> [--min-width 40]
    python tools/measure_plates.py render <renders_dir>

"real" expects <dataset_dir>/images/*.jpg and labels/*.txt in the four-point
format "class x1 y1 x2 y2 x3 y3 x4 y4" (normalised; top-left, bottom-left,
bottom-right, top-right of the light bars).
"render" expects the output of tools/render_plates.py or tools/add_glow.py.

Reported per colour (medians):
    LED core RGB     brightest part of the light bars
    plate black      10th percentile brightness between the bars (0-255)
    symbol           95th percentile brightness between the bars (0-255)
    bar width/len    apparent bar thickness divided by bar length
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def lum(bgr):
    return 0.114 * bgr[..., 0] + 0.587 * bgr[..., 1] + 0.299 * bgr[..., 2]


def measure(img, quad, valid=None):
    """img: BGR uint8. quad: 4x2 pixels (tl, bl, br, tr of the light bars)."""
    tl, bl, br, tr = quad.astype(np.float32)
    bar_len = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    width = np.linalg.norm((tr + br) / 2 - (tl + bl) / 2)
    if bar_len < 6 or width < 12:
        return None

    # Rectify so the bars sit at x = 0.2 and 0.8 of a 200 x 200 patch, bar
    # ends at y = 0.3 and 0.7 (the plate is taller than the bars).
    S = 200
    dst = np.float32([[0.2, 0.3], [0.2, 0.7], [0.8, 0.7], [0.8, 0.3]]) * S
    M = cv2.getPerspectiveTransform(np.float32([tl, bl, br, tr]), dst)
    patch = cv2.warpPerspective(img, M, (S, S), flags=cv2.INTER_LINEAR).astype(np.float32)
    L = lum(patch)
    ok = np.ones((S, S), bool)
    if valid is not None:
        ok = cv2.warpPerspective(valid.astype(np.uint8), M, (S, S)) > 0

    cores, ratios = [], []
    for x in (0.2, 0.8):
        strip = patch[int(0.32 * S):int(0.68 * S), int((x - 0.1) * S):int((x + 0.1) * S)]
        sl = lum(strip)
        cores.append(strip[sl >= np.percentile(sl, 90)].mean(0))
        # Thickness: width of the profile across the bar at half its peak.
        prof = sl.mean(0)
        half = (prof.max() + np.percentile(prof, 10)) / 2
        px_wide = (prof >= half).sum() / S * width   # back to image pixels
        ratios.append(px_wide / bar_len)
    core = np.mean(cores, 0)[::-1]

    mid = np.zeros((S, S), bool)
    mid[int(0.1 * S):int(0.9 * S), int(0.32 * S):int(0.68 * S)] = True
    vals = L[mid & ok]
    if vals.size < 50:
        return None
    return dict(core=core, black=np.percentile(vals, 10), symbol=np.percentile(vals, 95),
                ratio=float(np.mean(ratios)), red=bool(core[0] > core[2]))


def report(name, rows):
    for label, sel in (("red", True), ("blue", False)):
        r = [x for x in rows if x["red"] == sel]
        if not r:
            continue
        core = np.median([x["core"] for x in r], 0).round().astype(int)
        q = lambda k: np.percentile([x[k] for x in r], [25, 50, 75])
        b, s, t = q("black"), q("symbol"), q("ratio")
        print(f"{name:14s} {label:4s} n={len(r):3d}  LED core RGB {tuple(core)}  "
              f"plate black {b[1]:.0f} ({b[0]:.0f}-{b[2]:.0f})  "
              f"symbol {s[1]:.0f} ({s[0]:.0f}-{s[2]:.0f})  "
              f"bar width/len {t[1]:.2f} ({t[0]:.2f}-{t[2]:.2f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["real", "render"])
    p.add_argument("path")
    p.add_argument("--min-width", type=float, default=40)
    args = p.parse_args()
    root = Path(args.path)
    rows = []

    if args.kind == "real":
        for lf in sorted((root / "labels").glob("*.txt")):
            img = cv2.imread(str(root / "images" / (lf.stem + ".jpg")))
            if img is None:
                continue
            h, w = img.shape[:2]
            for line in lf.read_text().splitlines():
                v = line.split()
                if len(v) < 9:
                    continue
                quad = np.array(v[1:9], np.float32).reshape(4, 2) * [w, h]
                if np.linalg.norm(quad[3] - quad[0]) < args.min_width:
                    continue
                m = measure(img, quad)
                if m:
                    rows.append(m)
    else:
        for e in json.loads((root / "labels.json").read_text()):
            if e["color"] == "off" or abs(e["yaw"]) > 45:
                continue
            rgba = cv2.imread(str(root / e["file"]), cv2.IMREAD_UNCHANGED)
            m = measure(rgba[..., :3], np.array(e["lightbar_tl_bl_br_tr"], np.float32),
                        valid=rgba[..., 3] > 200)
            if m:
                rows.append(m)
    report(root.name, rows)


if __name__ == "__main__":
    main()
