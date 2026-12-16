"""Real frames for the poster with both models' predictions drawn on (section 5: "On real footage").

Development footage only (dev + dev_mixed, the same images as the charts). The tiles are real
frames: they stay on this computer, in Report_Poster/figures/real_frames (ignored by git).

Usage (from the project root):
    .venv/Scripts/python.exe tools/poster_frames.py find  [version]   # -> runs/poster_frames_<version>.json
    .venv/Scripts/python.exe tools/poster_frames.py sheet [version]   # one sheet of candidates per category, to choose from
                                                                      #    -> runs/poster_frame_sheets/<version>/
    .venv/Scripts/python.exe tools/poster_frames.py tiles [version]   # the 9 captioned tiles listed in PICKS[version] (version 7 poster)
    .venv/Scripts/python.exe tools/poster_frames.py pairs [version]   # the cases listed in PAIRS[version], each as two pictures:
                                                                      #    the whole frame (a white square marks the zoomed area),
                                                                      #    and the zoomed area with the outlines
                                                                      #    (Model 1 solid, Model 2 dashed on top, label = white corner dots)
    .venv/Scripts/python.exe tools/poster_frames.py false [version]   # a sheet of every false detection, to choose from
    .venv/Scripts/python.exe tools/poster_frames.py strip [version]   # one picture: a row of whole frames with the outlines drawn on
                                                                      #    (the frames in STRIP[version], or a random draft if that is empty)

version defaults to v10 (the poster's version since 2026-12-16; it was v7 before):
Model 1 = runs/<version>, Model 2 = runs/<version>_model2 (seed 0 of each).

`find` lists every tested plate of every development frame (only images where every labelled plate
is a sentry, 1 or 3, as in the scores) with: width, whether each model found it (confidence > 0.5,
box IoU >= 0.5), corner error, sharpness (variance of the Laplacian of the plate area, low = blurred)
and glare (share of near-white pixels around the plate).
It also marks every detection that the score counts as a false alarm (false = true): above 0.5, on no tested plate,
and not on an ignored plate or one of the real plates the labels miss (unlabelled_plates.json), exactly as
tools/eval_real.py --unlabelled counts them.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
VERSION = sys.argv[2] if len(sys.argv) > 2 else "v10"
RUNS = {"Model 1": VERSION, "Model 2": f"{VERSION}_model2"}
FILE = ROOT / f"runs/poster_frames_{VERSION}.json"
OUT = ROOT / "Report_Poster/figures/real_frames"
SHEETS = ROOT / "runs/poster_frame_sheets" / VERSION  # candidates, for choosing only (runs/ is ignored by git)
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


def false_dets(shared, det, gt, unlabelled):
    """Indices of the detections that tools/eval_real.py match_frame counts as false alarms (the same steps, in the same order)."""
    import torch
    boxes = shared.corners_to_boxes
    extra = boxes(torch.tensor(unlabelled, dtype=torch.float32).reshape(-1, 4, 2)) if len(unlabelled) else None
    dc, gc = det["corners"].cpu(), gt[:, 2:].reshape(-1, 4, 2)
    tested = gt[:, 1] >= 0
    iou = shared.box_iou(boxes(dc), boxes(gc)) if len(dc) and len(gc) else torch.zeros(len(dc), len(gc))
    used, out = set(), []
    for d in det["score"].argsort(descending=True).tolist():
        cand = [(float(iou[d, g]), g) for g in range(len(gc)) if tested[g] and g not in used and iou[d, g] >= 0.5]
        if cand:
            used.add(max(cand)[1])
        elif not any(not tested[g] and iou[d, g] >= 0.2 for g in range(len(gc))) and not (
                extra is not None and float(shared.box_iou(boxes(dc[d:d + 1]), extra).max()) >= 0.2):
            out.append(d)
    return out


def find():
    import torch
    import eval_real as ev
    shared, classes = ev.load_version("regular")
    unlabelled = json.loads((ev.REAL / "unlabelled_plates.json").read_text())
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
            bad = set(false_dets(shared, det, gt, unlabelled.get(f"{g}/{stem}", [])))
            rec["dets"][m] = [dict(corners=det["corners"][d].cpu().numpy().reshape(-1).tolist(), score=float(det["score"][d]),
                                   color=int(det["color"][d]), type=int(det["type"][d]), false=d in bad) for d in range(len(det["score"]))]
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
    for m in RUNS:
        print(f"{m} ({RUNS[m]}): {sum(d['false'] for r in out for d in r['dets'][m])} false detections")


def crop_square(img, centre, side, inside=False):
    """Square crop around centre (original pixels), padded with grey where it leaves the frame.
    inside=True: the square is moved to stay in the frame where it fits, so the plate may be off centre but nothing is grey."""
    side = int(round(side))
    x0, y0 = int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))
    if inside:
        x0 = min(max(x0, 0), max(0, img.shape[1] - side))
        y0 = min(max(y0, 0), max(0, img.shape[0] - side))
    out = np.full((side, side, 3), 60, np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(img.shape[1], x0 + side), min(img.shape[0], y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out, (x0, y0)


def draw_marks(img, model1, model2, label=(), lw=4):
    """Outlines on a picture, drawn so that two models that agree can both still be seen:
        Model 1   solid light blue line
        Model 2   dashed orange line, drawn on top: where the two lie on each other the line alternates blue and orange
        label     four white dots at its corners, drawn last (optional)
    model1, model2, label: lists of int corner arrays (4, 2), in picture pixels."""
    for c in list(model2) + list(model1):                # black track under every outline, so it shows on any background
        cv2.polylines(img, [c], True, (0, 0, 0), lw + 3, cv2.LINE_AA)
    for c in model1:
        cv2.polylines(img, [c], True, DRAW["Model 1"], lw, cv2.LINE_AA)
    dash = 3.0 * lw
    for c in model2:
        c = c.astype(float)
        run = 0.0                                       # distance walked round the outline, so the dashes carry on round corners
        for i in range(4):
            u, v = c[i], c[(i + 1) % 4]
            length = float(np.linalg.norm(v - u))
            if length < 1:
                continue
            t = -(run % (2 * dash))                     # where the current dash started, measured from u
            while t < length:
                a, b = max(t, 0.0), min(t + dash, length)
                if b > a:
                    cv2.line(img, tuple(np.round(u + (v - u) * a / length).astype(int)), tuple(np.round(u + (v - u) * b / length).astype(int)),
                             DRAW["Model 2"], lw, cv2.LINE_AA)
                t += 2 * dash
            run += length
    for c in label:
        for x, y in c:
            cv2.circle(img, (int(x), int(y)), lw + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), lw, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def render(rec, p, size, side_factor=3.0, min_side=120, caption=None, marks=True, line=None, inside=False, label=True):
    """The frame around plate p, scaled to size x size, with the outlines of draw_marks (label = white corner dots).
    marks=False: the same crop with nothing drawn on it."""
    img = cv2.imread(str(ROOT / rec["path"]))
    s, off = rec["scale"], rec["offset"]
    q = to_image(p["corners"], s, off)
    w = width(q)
    side = max(side_factor * w, min_side)
    crop, (x0, y0) = crop_square(img, q.mean(0), side, inside)
    k = size / crop.shape[0]
    big = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    lw = line or max(3, size // 160)
    if not marks:
        return big

    def pts(c):
        return np.round((to_image(c, s, off) - (x0, y0)) * k).astype(np.int32)

    near = lambda c: not ((c < -size).any() or (c > 2 * size).any())
    draw_marks(big, [c for c in (pts(d["corners"]) for d in rec["dets"]["Model 1"]) if near(c)],
               [c for c in (pts(d["corners"]) for d in rec["dets"]["Model 2"]) if near(c)], [pts(p["corners"])] if label else [], lw)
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
    """One contact sheet of candidates per category (for choosing; not for the poster)."""
    data = json.loads(FILE.read_text())
    SHEETS.mkdir(parents=True, exist_ok=True)
    plates = [(r, p) for r in data for p in r["plates"]]
    both = lambda p: p["Model 1"] and p["Model 2"]
    good = lambda p: (both(p) and all(p[m]["err"] < max(2, 0.04 * p["width"]) for m in RUNS)       # corners within 4% of the width
                      and all(p[m]["type_ok"] and p[m]["color_ok"] for m in RUNS))
    missed_any = lambda p: not both(p)
    wrong = lambda p, key: any(p[m] and not p[m][key] for m in RUNS)

    def at_edge(r, p):
        """the label touches the border of the frame (the frame sits inside the 416 input, offset by the grey bars)"""
        c = np.asarray(p["corners"]).reshape(4, 2)
        off = np.asarray(r["offset"], np.float32)
        return bool((c < off + 2).any() or (c > 416 - off - 2).any())

    # name -> (what the sheet shows, candidates)
    cats = {
        "correct_near": ("both models right, plate 100 px or wider", [x for x in plates if good(x[1]) and x[1]["width"] >= 100]),
        "correct_near_on_robot": ("both models right, plate 60 px or wider, on a robot (hand-held sentry clips left out), widest first",
                                  sorted([x for x in plates if good(x[1]) and x[1]["width"] >= 60
                                          and not (x[0]["group"] == "mixed_seen" and x[1]["type"] == 0)], key=lambda x: -x[1]["width"])),
        "correct_mid": ("both models right, plate 35 to 60 px wide", [x for x in plates if good(x[1]) and 35 <= x[1]["width"] < 60]),
        "correct_far": ("both models right, plate 12 to 18 px wide", [x for x in plates if good(x[1]) and 12 <= x[1]["width"] < 18]),
        "fail_distant": ("missed by a model, plate under 12 px wide", [x for x in plates if missed_any(x[1]) and x[1]["width"] < 12]),
        "fail_blur": ("missed by a model, 18 px or wider, most blurred first",
                      sorted([x for x in plates if missed_any(x[1]) and x[1]["width"] >= 18 and x[1]["sharp"] is not None],
                             key=lambda x: x[1]["sharp"] / x[1]["width"])),
        "fail_glare": ("missed by a model, 18 px or wider, most near-white pixels first",
                       sorted([x for x in plates if missed_any(x[1]) and x[1]["width"] >= 18 and x[1]["glare"] is not None],
                              key=lambda x: -x[1]["glare"])),
        "fail_edge": ("missed by a model, plate cut off by the edge of the frame, widest first",
                      sorted([x for x in plates if missed_any(x[1]) and at_edge(*x)], key=lambda x: -x[1]["width"])),
        "fail_missed_large": ("missed by a model, 30 px or wider, widest first",
                              sorted([x for x in plates if missed_any(x[1]) and x[1]["width"] >= 30], key=lambda x: -x[1]["width"])),
        "fail_wrong_colour": ("found, but a model gave the wrong colour, widest first",
                              sorted([x for x in plates if wrong(x[1], "color_ok")], key=lambda x: -x[1]["width"])),
        "fail_wrong_type": ("found, but a model gave the wrong type, widest first",
                            sorted([x for x in plates if wrong(x[1], "type_ok")], key=lambda x: -x[1]["width"])),
    }
    for old in SHEETS.glob("*.j*"):                       # sheets of an earlier run of this version
        old.unlink()
    rng = np.random.default_rng(0)
    T, COLS = 300, 8

    def text(img, words, org, scale, colour=(255, 255, 255), thick=1):
        cv2.putText(img, words, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, words, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)

    for name, (what, found_items) in cats.items():
        items = found_items
        # a random 40 of the three big "correct" lists; drawn in this order from one generator, so the tile
        # numbers stay the same every time the sheets are remade (the user picks tiles by number)
        if name in ("correct_near", "correct_mid", "correct_far") and len(items) > 40:
            items = [items[i] for i in sorted(rng.choice(len(items), 40, replace=False))]
        items = items[:40]
        if not items:
            print(f"{name}: no candidates")
            continue
        tiles = []
        for i, (r, p) in enumerate(items):
            t = render(r, p, T)
            cv2.rectangle(t, (0, 0), (58, 36), (0, 0, 0), -1)                      # the tile's number, top left
            text(t, str(i), (6, 27), 0.85, thick=2)
            said = {m: (f"{COLOR_NAMES[r['dets'][m][p[m]['det']]['color']]} {TYPE_NAMES[r['dets'][m][p[m]['det']]['type']]}" if p[m] else "missed")
                    for m in RUNS}
            text(t, f"label: {COLOR_NAMES[p['color']]} {TYPE_NAMES[p['type']]}, {p['width']:.0f} px wide", (6, T - 30), 0.5)
            text(t, f"M1: {said['Model 1']}   M2: {said['Model 2']}", (6, T - 9), 0.5)
            tiles.append(t)
        while len(tiles) % COLS:
            tiles.append(np.full((T, T, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
        head = np.full((104, grid.shape[1], 3), 38, np.uint8)
        cv2.putText(head, f"{name}: {what}", (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(head, f"Version {VERSION[1:]} models on development footage. {len(found_items)} candidates, {len(items)} shown. "
                   "Outlines: light blue = Model 1, orange = Model 2, dashed white = label. "
                   "Under each tile: the label, then what each model said.", (14, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(SHEETS / f"{name}.jpg"), np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        (SHEETS / f"{name}.json").write_text(json.dumps([[r["group"], r["stem"], p["index"]] for r, p in items]))
        print(f"{name}: {len(found_items)} candidates, sheet of {len(items)}")


# chosen from the sheets: (title, group, frame, plate index, crop size as a multiple of plate width)
# (Our development footage has no plate hidden behind an object, so the occlusion slot shows a plate cut off by the frame edge.)
PICKS = {"v7": [
    ("Correct: near", "taber_inside2", "0033", 0, 2.0),                 # correct_near #1
    ("Correct: mid", "mixed_seen", "mixed_armor_001079", 0, 3.0),       # correct_mid #5
    ("Correct: far", "taber_outside1", "0086", 0, 8.0),                 # correct_far #1
    ("Fail: motion blur", "mixed_seen", "mixed_armor_000057", 0, 2.2),  # fail_missed_large #7
    ("Fail: glare", "mixed_seen", "mixed_armor_004765", 0, 2.0),        # fail_glare #5
    ("Fail: cut off at edge", "mixed_seen", "mixed_armor_005350", 0, 2.2),  # fail_missed_large #3
    ("Fail: distant (10 px)", "taber_inside2", "0097", 0, 10.0),        # fail_distant #3
    ("Fail: colour (M1: unlit)", "mixed_seen", "mixed_armor_001173", 0, 2.0),  # fail_wrong_class #16
    ("Fail: type (M2: sentry)", "taber_inside1", "0033", 0, 5.0),      # fail_wrong_class #2
], "v10": []}                                          # version 10 uses PAIRS below instead

# Version 10 poster (user's choice, 2026-12-16): four cases only, each shown as the whole frame, not zoomed, beside
# the area around the plate with outlines.
# (name, sheet and number it was picked from, group, frame, plate index, zoomed area as a multiple of plate width)
# Also picked by the user before they cut the list to four: correct_mid #2 (taber_inside2/0077), fail_distant #12
# (mixed_seen/mixed_armor_001792), fail_missed_large #23 as a blur example (mixed_seen/mixed_armor_001469).
# The user found none of the fail_blur and fail_glare candidates to be real blur or glare.
PAIRS = {"v10": [
    ("near", "correct_near_on_robot #3", "mixed_seen", "mixed_armor_002126", 0, 2.0),
    ("far", "correct_far #32", "mixed_seen", "mixed_armor_005214", 0, 4.0),
    ("wrong_colour", "fail_wrong_colour #35", "mixed_seen", "mixed_armor_001000", 0, 3.0),
    ("wrong_type", "fail_wrong_type #1", "mixed_seen", "mixed_armor_004017", 0, 4.0),
    # A false detection has no plate, so the fifth field names the detection instead: (model, index in that frame).
    # Picked by the user from runs/poster_frame_sheets/v10/false_detections.jpg (2026-12-16: "do 22"; the sheet numbers
    # every false detection of the two runs drawn from 0, surest first). Before that it was number 13, Claude's pick.
    ("false_detection", "false_detections #22", "mixed_seen", "mixed_armor_000402", ("Model 2", 2), 5.0),
]}
PAIR_TILE = 600                                           # 216 pt at 200 dpi
FRAME_BOX = (889, 600)                                    # the whole frame fits in 320 x 216 pt at 200 dpi
PAIR_SQUARE = True                                        # white square on the whole frame around the zoomed area. The user asked for
                                                          # the plain frame; the square is my addition so a 14 px plate can be found.
                                                          # False = nothing drawn on the frame.


def tiles():
    data = {(r["group"], r["stem"]): r for r in json.loads(FILE.read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    for i, (title, g, stem, k, factor) in enumerate(PICKS[VERSION], 1):
        r = data[(g, stem)]
        p = next(p for p in r["plates"] if p["index"] == k)
        found = ", ".join(f"{m}: {'found' if p[m] else 'missed'}" for m in RUNS)
        t = render(r, p, TILE, side_factor=factor, caption=title)
        f = OUT / f"tile{i}.png"
        cv2.imwrite(str(f), t)
        print(f"{f.name}: {title:22s} {g}/{stem} plate {k}  width {p['width']:.0f}  {found}")


def pairs():
    data = {(r["group"], r["stem"]): r for r in json.loads(FILE.read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, source, g, stem, k, factor in PAIRS[VERSION]:
        r = data[(g, stem)]
        said, on_plate = [], not isinstance(k, tuple)
        if on_plate:
            p = next(p for p in r["plates"] if p["index"] == k)
            for m in RUNS:
                d = r["dets"][m][p[m]["det"]] if p[m] else None
                said.append(f"{m}: " + (f"{COLOR_NAMES[d['color']]} {TYPE_NAMES[d['type']]}, score {d['score']:.2f}, corners off by {p[m]['err']:.1f} px" if d else "missed"))
        else:                                               # centred on a false detection
            p = dict(corners=r["dets"][k[0]][k[1]]["corners"])
            for m in RUNS:
                said.append(f"{m} false detections in this frame: " + (", ".join(f"{COLOR_NAMES[d['color']]} {TYPE_NAMES[d['type']]} score {d['score']:.2f}"
                                                                                  for d in r["dets"][m] if d["false"]) or "none"))
        cv2.imwrite(str(OUT / f"pair_{name}_marked.png"), render(r, p, PAIR_TILE, side_factor=factor, min_side=40, line=5, inside=True, label=on_plate))
        # the whole frame, not zoomed; a white square marks the area the other picture shows (the same one render() cuts out)
        img = cv2.imread(str(ROOT / r["path"]))
        q = to_image(p["corners"], r["scale"], r["offset"])
        side = int(round(max(factor * width(q), 40)))
        _, (x0, y0) = crop_square(img, q.mean(0), side, inside=True)
        f = min(FRAME_BOX[0] / img.shape[1], FRAME_BOX[1] / img.shape[0])
        whole = cv2.resize(img, (round(img.shape[1] * f), round(img.shape[0] * f)), interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
        a, b = (round(x0 * f), round(y0 * f)), (round((x0 + side) * f), round((y0 + side) * f))
        if PAIR_SQUARE:
            cv2.rectangle(whole, a, b, (0, 0, 0), 7, cv2.LINE_AA)
            cv2.rectangle(whole, a, b, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.imwrite(str(OUT / f"pair_{name}_frame.png"), whole)
        said.append(f"frame {img.shape[1]} x {img.shape[0]}")
        what = f"plate {k}  label {COLOR_NAMES[p['color']]} {TYPE_NAMES[p['type']]}, {p['width']:.0f} px wide" if on_plate else f"detection {k}, {width(p['corners']):.0f} px wide"
        print(f"pair_{name}: {source}  {g}/{stem} {what}  |  " + "  |  ".join(said))


# The row of whole frames across the bottom of the poster (layout C).
# Every development frame with a labelled plate of 20 px or wider (so there is something to see at printed size) is
# shuffled with a fixed seed; runs/poster_frame_sheets/<version>/whole_frames.jpg numbers the first 60 in that order.
# STRIP[version] lists the numbers to show, left to right. Empty = the first STRIP_N as they come.
# Version 10 (user, 2026-12-16: "make sure they are all of robots"): the first 11 in shuffle order whose plate is on a
# robot, judged by eye from the sheet. Skipped on the way: 2, 4, 7, 10, 11, 12, 13, 16 (a plate held in a hand or stood
# on a desk). Nothing else was used to choose, so hits and misses still come as the shuffle gives them.
STRIP = {"v10": [1, 3, 5, 6, 8, 9, 14, 15, 17, 18, 19]}
STRIP_N, STRIP_ROWS = 11, 1
STRIP_TILE = (833, 556)                                   # 300 x 200 pt at 200 dpi
STRIP_GAP = 23                                            # 8.4 pt: 11 tiles and 10 gaps make 3384 pt, the poster's width inside its margins
STRIP_SEED = 0


def whole(rec, size, line=4):
    """The whole frame with both models' outlines drawn on, cut to the tile's shape (as little as possible, keeping the labelled plates)."""
    img = cv2.imread(str(ROOT / rec["path"]))
    s, off = rec["scale"], rec["offset"]
    W, H = size
    h, w = img.shape[:2]
    cw, ch = (w, round(w * H / W)) if w / h < W / H else (round(h * W / H), h)        # the largest window of the tile's shape
    centre = np.concatenate([to_image(p["corners"], s, off) for p in rec["plates"]]).mean(0)
    x0 = int(min(max(centre[0] - cw / 2, 0), w - cw))
    y0 = int(min(max(centre[1] - ch / 2, 0), h - ch))
    k = W / cw
    big = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)

    def pts(c):
        return np.round((to_image(c, s, off) - (x0, y0)) * k).astype(np.int32)

    # no label here: at this size it only hides the plate, and the row is about what the models found
    draw_marks(big, [pts(d["corners"]) for d in rec["dets"]["Model 1"]], [pts(d["corners"]) for d in rec["dets"]["Model 2"]], lw=line)
    return big


def strip():
    import random
    records = json.loads(FILE.read_text())
    data = {(r["group"], r["stem"]): r for r in records}
    ok = [r for r in records if any(p["width"] >= 20 for p in r["plates"])]
    random.Random(STRIP_SEED).shuffle(ok)
    # the first 60 of the shuffle as a numbered sheet, to choose from; the list beside it names the frames
    cand, (w, h), cols = ok[:60], (417, 278), 10
    page = np.full((-(-len(cand) // cols) * (h + 6), cols * (w + 6), 3), 30, np.uint8)
    for i, r in enumerate(cand):
        t = whole(r, (w, h), line=2)
        cv2.putText(t, str(i + 1), (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(t, str(i + 1), (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        page[(i // cols) * (h + 6):(i // cols) * (h + 6) + h, (i % cols) * (w + 6):(i % cols) * (w + 6) + w] = t
    SHEETS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SHEETS / "whole_frames.jpg"), page)
    (SHEETS / "whole_frames.json").write_text(json.dumps([[i + 1, r["group"], r["stem"]] for i, r in enumerate(cand)], indent=0))
    print(f"candidates to choose from: {(SHEETS / 'whole_frames.jpg').relative_to(ROOT).as_posix()} (numbers 1 to {len(cand)}; frame names in whole_frames.json)")
    numbers = STRIP[VERSION] or list(range(1, STRIP_N * STRIP_ROWS + 1))
    chosen = [cand[n - 1] for n in numbers]
    how = f"sheet numbers {numbers} of a seeded shuffle (seed {STRIP_SEED}) of {len(ok)} frames with a plate of 20 px or wider"
    W, H = STRIP_TILE
    cols = -(-len(chosen) // STRIP_ROWS)
    out = np.full((STRIP_ROWS * H + (STRIP_ROWS - 1) * STRIP_GAP, cols * W + (cols - 1) * STRIP_GAP, 3), 255, np.uint8)
    print(how)
    for i, r in enumerate(chosen):
        y, x = (i // cols) * (H + STRIP_GAP), (i % cols) * (W + STRIP_GAP)
        out[y:y + H, x:x + W] = whole(r, STRIP_TILE)
        said = []
        for p in r["plates"]:
            read = [("missed" if not p[m] else ("right" if p[m]["color_ok"] and p[m]["type_ok"] else "wrong class")) for m in RUNS]
            said.append(f"{COLOR_NAMES[p['color']]} {TYPE_NAMES[p['type']]} {p['width']:.0f} px (Model 1 {read[0]}, Model 2 {read[1]})")
        extra = {m: len(r["dets"][m]) - sum(1 for p in r["plates"] if p[m]) for m in RUNS}
        print(f"{numbers[i]:2}  {r['group']}/{r['stem']}  " + "; ".join(said) + f"  |  detections on no tested plate: Model 1 {extra['Model 1']}, Model 2 {extra['Model 2']}")
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "strip.png"), out)
    print(f"wrote {(OUT / 'strip.png').relative_to(ROOT).as_posix()}: {out.shape[1]} x {out.shape[0]} px = {out.shape[1] * 72 / 200:.0f} x {out.shape[0] * 72 / 200:.0f} pt on the poster")


def false_sheet():
    """Every false detection of either model (as the score counts them), surest first, as one numbered sheet to choose from.
    Each tile is centred on the false detection; what the model called it and its score are under the tile."""
    data = json.loads(FILE.read_text())
    items = sorted([(r, m, i, d) for r in data for m in RUNS for i, d in enumerate(r["dets"][m]) if d["false"]], key=lambda x: -x[3]["score"])
    T, COLS = 300, 10
    tiles = []
    for n, (r, m, i, d) in enumerate(items):
        t = render(r, dict(corners=d["corners"]), T, side_factor=5.0, min_side=60, label=False)
        for words, org, scale, thick in ((str(n), (6, 27), 0.85, 2),
                                         (f"{m}: {COLOR_NAMES[d['color']]} {TYPE_NAMES[d['type']]} {d['score']:.2f}", (6, T - 9), 0.5, 1)):
            cv2.putText(t, words, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.putText(t, words, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % COLS:
        tiles.append(np.full((T, T, 3), 255, np.uint8))
    SHEETS.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SHEETS / "false_detections.jpg"), np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (SHEETS / "false_detections.json").write_text(json.dumps([[n, r["group"], r["stem"], m, i] for n, (r, m, i, d) in enumerate(items)]))
    print(f"{len(items)} false detections ({', '.join(f'{m}: {sum(1 for x in items if x[1] == m)}' for m in RUNS)}) -> {(SHEETS / 'false_detections.jpg').relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    {"find": find, "sheet": sheet, "tiles": tiles, "pairs": pairs, "strip": strip, "false": false_sheet}[sys.argv[1]]()
