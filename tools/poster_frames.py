"""Real frames for the poster with both models' predictions drawn on (section 5: "On real footage").

Development footage only (dev + dev_mixed, the same images as the charts). The tiles are real
frames: they stay on this computer, in Report_Poster/figures/real_frames (ignored by git).

Usage (from the project root):
    .venv/Scripts/python.exe tools/poster_frames.py find  [version]   # -> runs/poster_frames.json
    .venv/Scripts/python.exe tools/poster_frames.py sheet [version]   # contact sheets of candidates, to choose from
    .venv/Scripts/python.exe tools/poster_frames.py tiles [version]   # the 9 tiles listed in PICKS

version defaults to v7: Model 1 = runs/<version>, Model 2 = runs/<version>_model2 (seed 0 of each).

`find` lists every tested plate of every development frame (only images where every labelled plate
is a sentry, 1 or 3, as in the scores) with: width, whether each model found it (confidence > 0.5,
box IoU >= 0.5), corner error, sharpness (variance of the Laplacian of the plate area, low = blurred)
and glare (share of near-white pixels around the plate).
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
VERSION = sys.argv[2] if len(sys.argv) > 2 else "v7"
RUNS = {"Model 1": VERSION, "Model 2": f"{VERSION}_model2"}
FILE = ROOT / "runs/poster_frames.json"
OUT = ROOT / "Report_Poster/figures/real_frames"
SHEETS = ROOT / "runs/poster_frame_sheets"            # candidates, for choosing only (runs/ is ignored by git)
TILE = 811                                            # 292 pt at 200 dpi
DRAW = {"Model 1": (241, 171, 106), "Model 2": (95, 154, 245)}   # BGR of #6aabf1 and #f59a5f (light, for dark frames)
COLOR_NAMES, TYPE_NAMES = ["blue", "red", "unlit"], ["sentry", "1", "3"]


def frames():
    """(group, stem, image path, labels in 416 space, scale, (left, top)) for every development frame used."""
    import eval_real as ev
    shared, _ = ev.load_version("regular")
    for split in ("dev", "dev_mixed"):
        for g in ev.SPLITS[split]:
            ds = shared.ArmorDataset(str(ev.REAL / g))
            for i, path in enumerate(ds.images):
                x, gt = ds[i]
                if not ev.only_ours(gt):
                    continue
                img = cv2.imread(path)
                h, w = img.shape[:2]
                s = min(416 / h, 416 / w)
                yield g, Path(path).stem, path, x, gt, s, ((416 - round(w * s)) // 2, (416 - round(h * s)) // 2)


def to_image(c, s, off):
    """corners (..., 2) from the 416 input back to the original frame."""
    c = np.asarray(c, np.float32).reshape(-1, 2)
    return (c - np.array(off, np.float32)) / s


def width(c):
    c = np.asarray(c).reshape(4, 2)
    return float(np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2


def find():
    import torch
    import eval_real as ev
    shared, classes = ev.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for m, run in RUNS.items():
        name = ev.trained_model(run)
        models[m] = ev.load_model(classes[name], run, name, device)
    out = []
    for g, stem, path, x, gt, s, off in frames():
        with torch.no_grad():
            dets = {m: model.decode(model(x[None].to(device)), 0.5)[0] for m, model in models.items()}
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        gc = gt[:, 2:].reshape(-1, 4, 2)
        rec = dict(group=g, stem=stem, path=str(Path(path).relative_to(ROOT)), scale=s, offset=off, plates=[], dets={})
        for m, det in dets.items():
            rec["dets"][m] = [dict(corners=det["corners"][d].cpu().numpy().reshape(-1).tolist(), score=float(det["score"][d]),
                                   color=int(det["color"][d]), type=int(det["type"][d])) for d in range(len(det["score"]))]
        for k in range(len(gc)):
            if gt[k, 1] < 0:
                continue
            p = dict(index=k, color=int(gt[k, 0]), type=int(gt[k, 1]), corners=gc[k].reshape(-1).tolist(), width=width(gc[k]))
            for m, det in dets.items():
                dc = det["corners"].cpu()
                best = None
                if len(dc):
                    iou = shared.box_iou(shared.corners_to_boxes(dc), shared.corners_to_boxes(gc[k:k + 1]))[:, 0]
                    d = int(iou.argmax())
                    if float(iou[d]) >= 0.5:
                        best = d
                p[m] = None if best is None else dict(det=best, err=float((dc[best] - gc[k]).norm(dim=1).mean()),
                                                      color_ok=int(det["color"][best]) == p["color"],
                                                      type_ok=int(det["type"][best]) == p["type"])
            # sharpness and glare in the original frame, on the plate's box grown by half its size
            q = to_image(gc[k], s, off)
            x0, y0 = q.min(0)
            x1, y1 = q.max(0)
            pw, ph = x1 - x0, y1 - y0
            X0, Y0 = int(max(0, x0 - pw / 2)), int(max(0, y0 - ph / 2))
            X1, Y1 = int(min(img.shape[1], x1 + pw / 2)), int(min(img.shape[0], y1 + ph / 2))
            crop = img[Y0:Y1, X0:X1]
            p["sharp"] = float(cv2.Laplacian(crop, cv2.CV_64F).var()) if crop.size > 16 else None
            p["glare"] = float((crop >= 245).mean()) if crop.size else None
            rec["plates"].append(p)
        out.append(rec)
    FILE.write_text(json.dumps(out))
    n = sum(len(r["plates"]) for r in out)
    print(f"{len(out)} frames, {n} plates -> {FILE}")


def crop_square(img, centre, side):
    """Square crop around centre (original pixels), padded with grey where it leaves the frame."""
    side = int(round(side))
    x0, y0 = int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))
    out = np.full((side, side, 3), 60, np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(img.shape[1], x0 + side), min(img.shape[0], y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, (x0, y0)


def render(rec, p, size, side_factor=3.0, min_side=120, caption=None):
    """The frame around plate p, scaled to size x size, label dashed white, each model's boxes in its colour."""
    img = cv2.imread(str(ROOT / rec["path"]))
    s, off = rec["scale"], rec["offset"]
    q = to_image(p["corners"], s, off)
    w = width(q)
    side = max(side_factor * w, min_side)
    crop, (x0, y0) = crop_square(img, q.mean(0), side)
    k = size / crop.shape[0]
    big = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    lw = max(3, size // 160)

    def pts(c):
        return np.round((to_image(c, s, off) - (x0, y0)) * k).astype(np.int32)

    # label: dashed white
    a = pts(p["corners"])
    for i in range(4):
        u, v = a[i].astype(float), a[(i + 1) % 4].astype(float)
        n = max(1, int(np.linalg.norm(v - u) / (4 * lw)))
        for j in range(0, n, 2):
            cv2.line(big, tuple(np.round(u + (v - u) * j / n).astype(int)), tuple(np.round(u + (v - u) * min(j + 1, n) / n).astype(int)),
                     (255, 255, 255), lw, cv2.LINE_AA)
    for m in ("Model 2", "Model 1"):                    # Model 1 drawn last, on top
        for d in rec["dets"][m]:
            b = pts(d["corners"])
            if (b < -size).any() or (b > 2 * size).any():
                continue
            cv2.polylines(big, [b], True, (0, 0, 0), lw + 4, cv2.LINE_AA)
            cv2.polylines(big, [b], True, DRAW[m], lw, cv2.LINE_AA)
    if caption:
        big = add_caption(big, caption)
    return big


def caption_font(px):
    """Aptos Bold (the poster's font) if Office has it cached, else Pillow's default."""
    from PIL import ImageFont
    for f in Path(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\FontCache\4\CloudFonts\Aptos")).glob("*.ttf"):
        font = ImageFont.truetype(str(f), px)
        if font.getname()[1] == "Bold":
            return font
    return ImageFont.load_default(px)


def add_caption(img, text):
    """Dark bar across the top with the title in white, large enough to read at 292 pt on the poster (~20 pt)."""
    from PIL import Image, ImageDraw
    size = img.shape[1]
    bar = int(size * 0.13)
    cv2.rectangle(img, (0, 0), (size, bar), (38, 50, 56), -1)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    px = int(bar * 0.62)
    font = caption_font(px)
    while draw.textlength(text, font=font) > size * 0.94 and px > 10:   # shrink long titles to fit
        px -= 2
        font = caption_font(px)
    draw.text((int(size * 0.03), bar // 2), text, font=font, fill=(255, 255, 255), anchor="lm")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def sheet():
    """Contact sheets of candidates per category (for choosing; not for the poster)."""
    data = json.loads(FILE.read_text())
    SHEETS.mkdir(parents=True, exist_ok=True)
    plates = [(r, p) for r in data for p in r["plates"]]
    both = lambda p: p["Model 1"] and p["Model 2"]
    good = lambda p: (both(p) and all(p[m]["err"] < max(2, 0.04 * p["width"]) for m in RUNS)       # corners within 4% of the width
                      and all(p[m]["type_ok"] and p[m]["color_ok"] for m in RUNS))
    missed_any = lambda p: not both(p)
    cats = {
        "correct_near": [x for x in plates if good(x[1]) and x[1]["width"] >= 100],
        "correct_mid": [x for x in plates if good(x[1]) and 35 <= x[1]["width"] < 60],
        "correct_far": [x for x in plates if good(x[1]) and 12 <= x[1]["width"] < 18],
        "fail_distant": [x for x in plates if missed_any(x[1]) and x[1]["width"] < 12],
        "fail_blur": sorted([x for x in plates if missed_any(x[1]) and x[1]["width"] >= 18 and x[1]["sharp"] is not None],
                            key=lambda x: x[1]["sharp"] / x[1]["width"]),
        "fail_glare": sorted([x for x in plates if missed_any(x[1]) and x[1]["width"] >= 18 and x[1]["glare"] is not None],
                             key=lambda x: -x[1]["glare"]),
        "fail_missed_large": sorted([x for x in plates if missed_any(x[1]) and x[1]["width"] >= 30], key=lambda x: -x[1]["width"]),
        "fail_wrong_class": [x for x in plates if both(x[1]) and not all(x[1][m]["color_ok"] and x[1][m]["type_ok"] for m in RUNS)],
    }
    rng = np.random.default_rng(0)
    for name, items in cats.items():
        if name.startswith("correct") and len(items) > 40:
            items = [items[i] for i in sorted(rng.choice(len(items), 40, replace=False))]
        items = items[:40]
        if not items:
            print(name, "no candidates")
            continue
        tiles = []
        for i, (r, p) in enumerate(items):
            t = render(r, p, 240)
            found = "".join("Y" if p[m] else "-" for m in RUNS)
            cv2.putText(t, f"{i} {found} w{p['width']:.0f}", (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(t, f"{i} {found} w{p['width']:.0f}", (4, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.full((240, 240, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)])
        cv2.imwrite(str(SHEETS / f"{name}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        (SHEETS / f"{name}.json").write_text(json.dumps([[r["group"], r["stem"], p["index"]] for r, p in items]))
        print(f"{name}: {len(cats[name])} candidates, sheet of {len(items)}")


# chosen from the sheets: (title, group, frame, plate index, crop size as a multiple of plate width)
# (Our development footage has no plate hidden behind an object, so the occlusion slot shows a plate cut off by the frame edge.)
PICKS = [
    ("Correct: near", "taber_inside2", "0033", 0, 2.0),                 # correct_near #1
    ("Correct: mid", "mixed_seen", "mixed_armor_001079", 0, 3.0),       # correct_mid #5
    ("Correct: far", "taber_outside1", "0086", 0, 8.0),                 # correct_far #1
    ("Fail: motion blur", "mixed_seen", "mixed_armor_000057", 0, 2.2),  # fail_missed_large #7
    ("Fail: glare", "mixed_seen", "mixed_armor_004765", 0, 2.0),        # fail_glare #5
    ("Fail: cut off at edge", "mixed_seen", "mixed_armor_005350", 0, 2.2),  # fail_missed_large #3
    ("Fail: distant (10 px)", "taber_inside2", "0097", 0, 10.0),        # fail_distant #3
    ("Fail: colour (M1: unlit)", "mixed_seen", "mixed_armor_001173", 0, 2.0),  # fail_wrong_class #16
    ("Fail: type (M2: sentry)", "taber_inside1", "0033", 0, 5.0),      # fail_wrong_class #2
]


def tiles():
    data = {(r["group"], r["stem"]): r for r in json.loads(FILE.read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (title, g, stem, k, factor) in enumerate(PICKS, 1):
        r = data[(g, stem)]
        p = next(p for p in r["plates"] if p["index"] == k)
        found = ", ".join(f"{m}: {'found' if p[m] else 'missed'}" for m in RUNS)
        t = render(r, p, TILE, side_factor=factor, caption=title)
        f = OUT / f"tile{i}.png"
        cv2.imwrite(str(f), t)
        print(f"{f.name}: {title:22s} {g}/{stem} plate {k}  width {p['width']:.0f}  {found}")


if __name__ == "__main__":
    {"find": find, "sheet": sheet, "tiles": tiles}[sys.argv[1]]()
