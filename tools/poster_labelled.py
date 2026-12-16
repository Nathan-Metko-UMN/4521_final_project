"""Poster figure: a grid of synthetic training-style pictures with their labels drawn on.

Usage (from the project root):
    .venv/Scripts/python.exe tools/poster_labelled.py                 # version 10 data (the poster's version), 5 x 2 pictures
    .venv/Scripts/python.exe tools/poster_labelled.py v8              # data/synth8
    .venv/Scripts/python.exe tools/poster_labelled.py v10 6 2         # 6 across, 2 down
    .venv/Scripts/python.exe tools/poster_labelled.py v10 4 4 820 labelled_grid_4x4.png   # 820 pt wide, under another name
Writes Report_Poster/figures/labelled_grid.png, drawn at its printed size: 900 pt (12.5 in) wide at 200 dpi.
5 x 2 pictures come out 900 x 356 pt on the poster (layouts B and C); 4 x 4 at 820 pt fills the square space on slide 1.

What is drawn on each picture, for every labelled plate:
    outline   the four labelled corners (the corners of the light bars: top-left, bottom-left, bottom-right, top-right),
              in the label's colour: blue, red, or light grey for unlit
    dots      the four corners themselves
    text      the label's colour and type, e.g. "red 3"
Plates in the picture with no outline are the distractors: other plate types the generator adds on purpose
and leaves unlabelled, so the network learns not to fire on them.

Only SYNTHETIC validation pictures are used, so this figure may be shared.
The pictures are picked for variety, not at random, and nothing is scored:
    1. keep pictures with 1 to 3 labelled plates, every one between 16 and 150 px wide (so each label can be seen)
    2. shuffle them with a fixed seed
    3. take, one at a time, the picture that adds the most colour + type pairs not shown yet
The pictures chosen are printed, so the figure can be traced back to the files.
"""
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v10"
COLS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
DATA = ROOT / f"data/synth{VERSION[1:]}/val"
WIDTH_PT = int(sys.argv[4]) if len(sys.argv) > 4 else 900                     # printed width of the grid
OUT = ROOT / "Report_Poster/figures" / (sys.argv[5] if len(sys.argv) > 5 else "labelled_grid.png")

DPI = 200
GAP_PT = 8                                   # printed gap between pictures
TEXT_PT = 15                                 # printed size of the label text
SEED = 0
LINE = {"blue": (58, 160, 255), "red": (255, 75, 75), "unlit": (230, 230, 230)}     # RGB, the same as the walk-through figures
NAME = {"off": "unlit", "grey": "unlit"}     # the data calls unlit plates off; the poster says unlit


def font(px):
    """Aptos Bold (the poster's font) if Office has it cached, else Pillow's default."""
    for f in Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\FontCache\4\CloudFonts\Aptos")).glob("*.ttf"):
        t = ImageFont.truetype(str(f), px)
        if t.getname()[1] == "Bold":
            return t
    return ImageFont.load_default(px)


def width(c):
    """mean of the top and bottom edge lengths; corners are top-left, bottom-left, bottom-right, top-right"""
    c = np.asarray(c, float)
    return float(np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2


def pick(records, n):
    """n pictures, chosen as the docstring says"""
    ok = [r for r in records if 1 <= len(r["plates"]) <= 3 and all(16 <= width(p["lightbar_tl_bl_br_tr"]) <= 150 for p in r["plates"])]
    random.Random(SEED).shuffle(ok)
    seen, chosen = set(), []
    while len(chosen) < n and ok:
        best = max(ok, key=lambda r: len({(p["color"], p["type"]) for p in r["plates"]} - seen))    # the first of equals, so the shuffle decides
        ok.remove(best)
        chosen.append(best)
        seen |= {(p["color"], p["type"]) for p in best["plates"]}
    return chosen


def tile(rec, side):
    """one picture, side x side pixels, labels drawn on"""
    img = cv2.cvtColor(cv2.imread(str(DATA / rec["file"])), cv2.COLOR_BGR2RGB)
    k = side / img.shape[0]
    img = cv2.resize(img, (side, side), interpolation=cv2.INTER_CUBIC)
    lw = max(2, round(side / 160))
    for p in rec["plates"]:
        c = np.round(np.array(p["lightbar_tl_bl_br_tr"]) * k).astype(np.int32)
        colour = LINE[NAME.get(p["color"], p["color"])]
        t = lw if width(c) >= 60 else max(1, lw - 1)                 # thinner marks on small plates, so the plate stays visible
        cv2.polylines(img, [c], True, (0, 0, 0), t + 3, cv2.LINE_AA)
        cv2.polylines(img, [c], True, colour, t, cv2.LINE_AA)
        for x, y in c:
            cv2.circle(img, (int(x), int(y)), t + 3, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), t + 1, (255, 255, 255), -1, cv2.LINE_AA)
    # text: above the plate if there is room, else below; moved off any text already placed
    pil = Image.fromarray(img)
    draw, f, used = ImageDraw.Draw(pil), font(round(TEXT_PT * DPI / 72)), []
    for p in sorted(rec["plates"], key=lambda p: min(y for _, y in p["lightbar_tl_bl_br_tr"])):
        c = np.array(p["lightbar_tl_bl_br_tr"]) * k
        text = f"{NAME.get(p['color'], p['color'])} {p['type']}"
        x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=f)
        w, h, pad = x1 - x0, y1 - y0, 3 * lw
        x = float(np.clip(c[:, 0].mean() - w / 2, pad, side - w - pad))
        spots = [y for y in (c[:, 1].min() - h - 2 * pad, c[:, 1].max() + 2 * pad) if pad <= y <= side - h - pad]     # above, below
        hit = lambda y, m: any(x - 2 * m < u[2] and u[0] < x + w + 2 * m and y - m < u[3] and u[1] < y + h + m for u in used)
        # first choice: clear of other texts by a margin; then just not overlapping; then above the plate whatever is there
        y = next((y for m in (pad, 0) for y in spots if not hit(y, m)), spots[0] if spots else pad)
        box = (x, y, x + w, y + h)
        used.append(box)
        draw.text((x - x0, y - y0), text, font=f, fill=LINE[NAME.get(p["color"], p["color"])], stroke_width=lw + 1, stroke_fill=(0, 0, 0))
    return np.asarray(pil)


def main():
    records = json.loads((DATA / "labels.json").read_text())
    gap = round(GAP_PT * DPI / 72)
    side = (round(WIDTH_PT * DPI / 72) - (COLS - 1) * gap) // COLS
    chosen = pick(records, COLS * ROWS)
    grid = np.full((ROWS * side + (ROWS - 1) * gap, COLS * side + (COLS - 1) * gap, 3), 255, np.uint8)
    for i, rec in enumerate(chosen):
        y, x = (i // COLS) * (side + gap), (i % COLS) * (side + gap)
        grid[y:y + side, x:x + side] = tile(rec, side)
        said = ", ".join(f"{NAME.get(p['color'], p['color'])} {p['type']} ({width(p['lightbar_tl_bl_br_tr']):.0f} px)" for p in rec["plates"])
        print(f"{i + 1:2}  {DATA.relative_to(ROOT).as_posix()}/{rec['file']}  labelled: {said}  unlabelled distractors: {len(rec.get('unlabelled', []))}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(OUT, dpi=(DPI, DPI))
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}: {grid.shape[1]} x {grid.shape[0]} px = {grid.shape[1] * 72 / DPI:.0f} x {grid.shape[0] * 72 / DPI:.0f} pt on the poster")


if __name__ == "__main__":
    main()
