"""Paste a few plate renders onto real backgrounds so a render batch can be judged.

Usage: python tools/make_review_sheet.py <renders_dir> <out.jpg> [--title TEXT]

Top row: plates about 200 px wide. Bottom row: the same plates about 48 px wide
(a typical mid-range size), shown magnified 3x without smoothing.
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PICKS = ["3_red/y+00_p+00", "3_blue/y+30_p+15", "sentry_red/y-45_p+00",
         "sentry_blue/y+60_p-15", "1_red/y+30_p+15", "1_blue/y+00_p+00"]
TILE = 300


def background(rng, paths, size):
    while True:
        img = cv2.imread(str(rng.choice(paths)))
        if img is None or min(img.shape[:2]) < size:
            continue
        y = rng.randint(0, img.shape[0] - size)
        x = rng.randint(0, img.shape[1] - size)
        return img[y:y + size, x:x + size].copy()


def darken(img, gain):
    out = np.clip(((img.astype(np.float32) / 255) ** 2.2) * gain, 0, 1) ** (1 / 2.2)
    return (out * 255).astype(np.uint8)


def paste(bg, rgba, plate_px):
    """Alpha-paste the render, centred, scaled so the plate is plate_px wide."""
    solid = (rgba[..., 3] > 200).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(solid)
    pad = int(0.6 * max(w, h))  # keep the glow that extends past the plate
    x0, y0 = max(0, x - pad), max(0, y - pad)
    crop = rgba[y0:y + h + pad, x0:x + w + pad].astype(np.float32) / 255
    crop[..., :3] *= crop[..., 3:4]  # premultiply before resizing
    scale = plate_px / w
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ch, cw = crop.shape[:2]
    oy, ox = (bg.shape[0] - ch) // 2, (bg.shape[1] - cw) // 2
    ys, xs = max(0, -oy), max(0, -ox)
    oy, ox = max(0, oy), max(0, ox)
    crop = crop[ys:ys + bg.shape[0] - oy, xs:xs + bg.shape[1] - ox]
    region = bg[oy:oy + crop.shape[0], ox:ox + crop.shape[1]].astype(np.float32) / 255
    out = crop[..., :3] + region * (1 - crop[..., 3:4])
    bg[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = np.clip(out * 255, 0, 255).astype(np.uint8)
    return bg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("renders_dir")
    p.add_argument("out")
    p.add_argument("--title", default="")
    p.add_argument("--bg-exposure", type=float, default=1.0,
                   help="darken the backgrounds the same way add_glow.py darkens the plate")
    args = p.parse_args()

    rng = random.Random(0)  # same backgrounds for every sheet, so sheets are comparable
    paths = sorted((ROOT / "data/backgrounds/indoor67").glob("*.jpg"))[::40]
    big, small = [], []
    for name in PICKS:
        rgba = cv2.imread(str(Path(args.renders_dir) / (name + ".png")), cv2.IMREAD_UNCHANGED)
        big.append(paste(darken(background(rng, paths, TILE), args.bg_exposure), rgba, 200))
        tiny = paste(darken(background(rng, paths, TILE // 3), args.bg_exposure), rgba, 48)
        small.append(cv2.resize(tiny, (TILE, TILE), interpolation=cv2.INTER_NEAREST))
    sheet = np.vstack([np.hstack(big), np.hstack(small)])
    if args.title:
        bar = np.full((34, sheet.shape[1], 3), 25, np.uint8)
        cv2.putText(bar, args.title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        sheet = np.vstack([bar, sheet])
    cv2.imwrite(args.out, sheet)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
