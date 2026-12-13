"""Measure the brightness profile across armor-plate light bars (the bloom).

Usage:
    python tools/measure_bloom.py real <dataset_dir> [<dataset_dir> ...] [--save out.json]

Each <dataset_dir> holds images/*.jpg and labels/*.txt. Label lines are either
"class x1 y1 x2 y2 x3 y3 x4 y4" or "class cx cy w h x1 y1 ... x4 y4 ..."
(normalised; top-left, bottom-left, bottom-right, top-right of the light bars).

For every lit bar the image is sampled along the line perpendicular to the bar,
through its middle half, from 0.6 bar lengths outside the plate to 0.6 bar
lengths inside it. Everything is in units of the bar length, so plates at
different distances can be averaged. Reported per colour (medians):
    w50, w25, w10  width of the bar's glow at 50 / 25 / 10 % of its peak, in bar lengths
                   (brightest channel, after subtracting the surroundings)
    white          width of the part where all three channels are above 200
    in15, in30     glow level 0.15 / 0.30 bar lengths inside the bar, as a fraction of the peak
    core RGB     colour at the bar centre
    rim RGB      colour 0.12 bar lengths from the centre
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

N = 121          # samples across the bar
SPAN = 0.6       # half-width of the profile, in bar lengths
OFFS = np.linspace(-SPAN, SPAN, N)   # negative = outside the plate, positive = inside


def bar_profile(img, top, bot, inward):
    """Mean BGR profile across one bar. Returns (N x 3 float array, bar length px)."""
    top, bot = np.float32(top), np.float32(bot)
    axis = bot - top
    L = float(np.linalg.norm(axis))
    perp = np.float32([-axis[1], axis[0]]) / L
    if np.dot(perp, np.float32(inward) - (top + bot) / 2) < 0:
        perp = -perp
    ts = np.linspace(0.25, 0.75, 11, dtype=np.float32)
    pts = (top + ts[:, None] * axis)[:, None, :] + (OFFS[None, :, None] * L) * perp[None, None, :]
    pts = pts.astype(np.float32)
    h, w = img.shape[:2]
    if pts[..., 0].min() < 0 or pts[..., 1].min() < 0 or pts[..., 0].max() > w - 1 or pts[..., 1].max() > h - 1:
        return None, L
    samp = cv2.remap(img, pts[..., 0], pts[..., 1], cv2.INTER_LINEAR)
    return samp.astype(np.float32).mean(0), L


def plate_profiles(img, quad, min_len=18):
    """quad: 4x2 px (tl, bl, br, tr). Returns a list of dicts, one per usable lit bar."""
    tl, bl, br, tr = np.float32(quad)
    out = []
    for top, bot, other in ((tl, bl, (tr + br) / 2), (tr, br, (tl + bl) / 2)):
        if np.linalg.norm(bot - top) < min_len:
            continue
        prof, L = bar_profile(img, top, bot, other)
        if prof is None:
            continue
        c = N // 2
        if prof.max(1)[c - 3:c + 4].max() < 200:      # unlit or mislabelled
            continue
        # Colour from the fringe of the bar: the core is often clipped to white.
        fringe = (prof[c - 14:c - 6].mean(0) + prof[c + 7:c + 15].mean(0)) / 2
        out.append(dict(prof=prof, L=L, red=bool(fringe[2] > fringe[0])))
    return out


def excess(prof):
    """Brightest-channel profile above the surroundings (plate / background)."""
    return (prof - np.percentile(prof, 10, axis=0)).max(1)


def width_above(e, level):
    """Width (bar lengths) of the run through the peak that stays above level."""
    c = N // 2 - 4 + int(np.argmax(e[N // 2 - 4:N // 2 + 5]))
    if e[c] < level:
        return 0.0
    a = c
    while a > 0 and e[a - 1] >= level:
        a -= 1
    b = c
    while b < N - 1 and e[b + 1] >= level:
        b += 1
    return (b - a + 1) * (2 * SPAN / (N - 1))


def at(prof, off):
    return prof[int(round((off + SPAN) / (2 * SPAN) * (N - 1)))]


KEYS = ("w50", "w25", "w10", "white", "in15", "in30")


def stats(prof):
    """prof: N x 3 BGR. Widths are in bar lengths, levels are fractions of the peak."""
    e = excess(prof)
    peak = e[N // 2 - 4:N // 2 + 5].max()
    rim = (at(prof, 0.12) + at(prof, -0.12)) / 2
    return dict(w50=width_above(e, 0.5 * peak), w25=width_above(e, 0.25 * peak), w10=width_above(e, 0.1 * peak),
                white=width_above(prof.min(1), 200.0),
                in15=float(at(e, 0.15) / peak), in30=float(at(e, 0.30) / peak),
                core=prof[N // 2 - 2:N // 2 + 3].mean(0)[::-1].tolist(), rim=rim[::-1].tolist())


def summarise(bars):
    """Median features and median profile over a list of bar dicts."""
    rows = [stats(b["prof"]) for b in bars]
    med = {k: float(np.median([r[k] for r in rows])) for k in KEYS}
    med["core"] = np.median([r["core"] for r in rows], 0).round().tolist()
    med["rim"] = np.median([r["rim"] for r in rows], 0).round().tolist()
    med["q"] = {k: np.percentile([r[k] for r in rows], [10, 25, 75, 90]).round(3).tolist() for k in KEYS}
    med["n"] = len(bars)
    med["L"] = float(np.median([b["L"] for b in bars]))
    med["profile"] = np.median([b["prof"] for b in bars], 0).round(1).tolist()
    return med


def fmt(name, label, m):
    c, r = [int(x) for x in m["core"]], [int(x) for x in m["rim"]]
    q = m["q"]["w50"]
    return (f"{name:16s} {label:4s} n={m['n']:4d} L={m['L']:5.1f}px  w50 {m['w50']:.2f} ({q[1]:.2f}-{q[2]:.2f})  "
            f"w25 {m['w25']:.2f}  w10 {m['w10']:.2f}  white {m['white']:.2f}  in15 {m['in15']:.2f}  in30 {m['in30']:.2f}  "
            f"core {tuple(c)}  rim {tuple(r)}")


def read_quads(label_file, w, h):
    for line in label_file.read_text().splitlines():
        v = line.split()
        if len(v) >= 13:
            pts = v[5:13]
        elif len(v) == 9:
            pts = v[1:9]
        else:
            continue
        yield int(float(v[0])), np.array(pts, np.float32).reshape(4, 2) * [w, h]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["real"])
    p.add_argument("paths", nargs="+")
    p.add_argument("--min-len", type=float, default=18)
    p.add_argument("--save")
    args = p.parse_args()

    result, everything = {}, []
    for path in args.paths:
        root = Path(path)
        bars = []
        for lf in sorted((root / "labels").glob("*.txt")):
            img = cv2.imread(str(root / "images" / (lf.stem + ".jpg")))
            if img is None:
                continue
            h, w = img.shape[:2]
            for cls, quad in read_quads(lf, w, h):
                for b in plate_profiles(img, quad, args.min_len):
                    bars.append(dict(b, cls=cls))
        # A class id is one colour, so let each class vote on it.
        for cls in {b["cls"] for b in bars}:
            sub = [b for b in bars if b["cls"] == cls]
            if len(sub) >= 5:
                red = sum(b["red"] for b in sub) * 2 > len(sub)
                for b in sub:
                    b["red"] = red
        everything += bars
        for label, sel in (("red", True), ("blue", False)):
            sub = [b for b in bars if b["red"] == sel]
            if len(sub) >= 5:
                result[f"{root.name}/{label}"] = summarise(sub)
                print(fmt(root.name, label, result[f"{root.name}/{label}"]))
    for label, sel in (("red", True), ("blue", False)):
        sub = [b for b in everything if b["red"] == sel]
        if sub:
            result[f"all/{label}"] = summarise(sub)
            print(fmt("ALL", label, result[f"all/{label}"]))
    if args.save:
        Path(args.save).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
