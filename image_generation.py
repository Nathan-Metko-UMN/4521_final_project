"""Generate synthetic armor-plate images by pasting plate renders on backgrounds.

Usage:
    python image_generation.py --out data/synth/train --n 20000 --seed 1 --workers 12

Each image gets one camera exposure, shared by the background and every plate
in it, so a dark plate always sits in a dark scene. Plate size runs from a few
pixels (far away) to most of the frame (close), spread evenly on a log scale.

On top of that, --features adds effects seen in real robot-camera footage
(default: all; "--features none" gives the plain images):
    light        darker scenes, coloured arena light, plates lit more strongly
                 than the background, and some variation in LED hue
    distractors  unlabelled lights: laser dots, single light bars, strips, lamps
    body         a dark robot-like body behind most plates
    blur         motion blur and stronger defocus
    size         mostly small plates, as on a robot camera; fewer very close ones
    pairs        two plates of one robot: same colour and size, side by side
    legible      no plate narrower than MIN_LEGIBLE_PX as seen in the image;
                 below that only two specks are left and the label is misleading
    lookalikes   unlabelled bright text, clusters of small lights, rows of bars
Version 4 only, not on by default (replaces size and legible when given):
    taper        plate width as seen follows one smooth bump, most common around
                 30 px and fading out towards 9 and 300 px. "legible" instead moved
                 every smaller plate to exactly 9 px, which made 1 in 6 plates tiny

Output:
    <out>/images/000000.jpg ...
    <out>/labels/000000.txt   one line per plate, in pixels (the format
        src/model/shared.py reads):
        "color type x_tl y_tl x_bl y_bl x_br y_br x_tr y_tr"  light-bar corners
        color: 0 blue, 1 red, 2 grey (unlit)    type: 0 sentry, 1 "1", 2 "3"
    <out>/labels.json         the same in pixels, plus plate corners, yaw,
                              pitch, size and the camera look used.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from add_glow import camera_look, random_look, read_led_mask  # noqa: E402

SIZE = 416
TYPES = ["sentry", "1", "3"]          # label ids, same order as src/model/shared.py
COLORS = ["blue", "red", "off"]        # "off" is the unlit plate ("grey" in the models)
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_PLATE_PX, MAX_PLATE_PX = 9, 300      # distance between the two light bars
MIN_LEGIBLE_PX = 9


FEATURES = ["light", "distractors", "body", "blur", "size", "pairs", "legible", "lookalikes"]     # version 3
EXTRA_FEATURES = ["taper"]


def list_backgrounds(*roots):
    return [p for r in roots for p in sorted(Path(r).rglob("*")) if p.suffix.lower() in EXTS]


def split_backgrounds(paths, split):
    """"val" is every tenth background, "train" the rest, "all" everything."""
    if split == "all":
        return paths
    return [p for k, p in enumerate(paths) if (k % 10 == 0) == (split == "val")]


def load_background(path, rng, size=SIZE):
    """Random square crop (50-100% of the short side) resized to size x size, or None."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    short = min(h, w)
    if short < size * 0.75:
        return None
    crop = max(int(rng.integers(short // 2, short + 1)), min(short, size))
    x, y = int(rng.integers(0, w - crop + 1)), int(rng.integers(0, h - crop + 1))
    img = cv2.resize(img[y:y + crop, x:x + crop], (size, size),
                     interpolation=cv2.INTER_AREA if crop > size else cv2.INTER_LINEAR)
    return img[:, ::-1].copy() if rng.random() < 0.5 else img


def random_background(paths, rng):
    while True:
        img = load_background(paths[int(rng.integers(len(paths)))], rng)
        if img is not None:
            return img


def expose(img, gain):
    """Scale an 8-bit image's brightness in linear light. Returns float 0-1."""
    return np.clip(((img.astype(np.float32) / 255) ** 2.2) * gain, 0, 1) ** (1 / 2.2)


def log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def scene_light(rng):
    """Draw the lighting of one image: (camera exposure, plate light BGR, background light BGR).

    The light values multiply linear brightness. Arena backgrounds are darker than
    the lit plates, and arena light is often blue or purple."""
    level = log_uniform(rng, 0.08, 1.6)
    exposure = float(np.clip(level * np.exp(rng.normal(0, 0.6)), 0.15, 1.0))     # sets the LED brightness
    kind = rng.random()
    if kind < 0.45:                                          # near neutral
        tint = np.exp(rng.normal(0, 0.10, 3))
    elif kind < 0.85:                                        # blue to purple
        tint = np.array([log_uniform(rng, 1.3, 5.0), 1.0, log_uniform(rng, 0.6, 2.2)])
    else:                                                    # warm
        tint = np.array([log_uniform(rng, 0.4, 0.9), 1.0, log_uniform(rng, 1.0, 1.8)])
    tint = tint / tint.mean()
    return exposure, level * tint, level * log_uniform(rng, 0.15, 1.5) * tint


def random_led_bgr(color, rng):
    """LED hue as different cameras record it: red to orange/pink, blue to cyan/violet."""
    if color == "red":
        return [log_uniform(rng, 0.04, 0.25), log_uniform(rng, 0.04, 0.22), 1.0]
    return [1.0, log_uniform(rng, 0.2, 0.65), log_uniform(rng, 0.05, 0.35)]


def add_light(canvas, mask, bgr, gain, sigma):
    """Add a glowing light of the given shape (mask 0-1) to canvas, in linear light."""
    light = mask[..., None] * np.float32(bgr) * gain
    spread = 0.5 * light + 0.45 * cv2.GaussianBlur(light, (0, 0), sigma) + 0.05 * cv2.GaussianBlur(light, (0, 0), 4 * sigma)
    canvas[:] = np.clip(canvas ** 2.2 + spread, 0, 1) ** (1 / 2.2)


def add_distractors(canvas, rng):
    """Lights that are not armor plates. They get no label."""
    hues = [(0.07, 0.1, 1.0), (1.0, 0.5, 0.12), (0.15, 1.0, 0.1), (1.0, 1.0, 1.0), (1.0, 0.2, 0.8)]
    for _ in range(int(rng.choice([0, 1, 2, 3, 5], p=[0.3, 0.25, 0.2, 0.15, 0.1]))):
        kind = rng.choice(["dot", "bar", "strip", "lamp"], p=[0.35, 0.3, 0.2, 0.15])
        x, y = rng.uniform(0, SIZE, 2)
        hue = hues[int(rng.choice(5, p=[0.35, 0.25, 0.15, 0.15, 0.10]))]
        mask = np.zeros((SIZE, SIZE), np.float32)
        if kind == "dot":                                    # aiming laser
            w = h = log_uniform(rng, 1.0, 5.0)
            hue = hues[int(rng.choice([0, 2], p=[0.7, 0.3]))]
            angle = 0.0
        elif kind == "bar":                                  # one light bar on its own
            h = log_uniform(rng, 5, 70)
            w, angle = h * rng.uniform(0.08, 0.25), rng.normal(0, 20)
        elif kind == "strip":                                # LED strip on a wall or robot
            w = log_uniform(rng, 25, 260)
            h, angle = log_uniform(rng, 1.5, 7), rng.uniform(-90, 90)
        else:                                                # lamp or status light
            w = log_uniform(rng, 5, 50)
            h, angle = w * rng.uniform(0.4, 1.2), rng.uniform(-90, 90)
        box = cv2.boxPoints(((x * 16, y * 16), (max(w, 1) * 16, max(h, 1) * 16), angle)).round().astype(np.int32)
        if kind in ("dot", "lamp") and rng.random() < 0.7:
            cv2.ellipse(mask, (int(x * 16), int(y * 16)), (int(w * 8), int(h * 8)), angle, 0, 360, 1.0, -1, cv2.LINE_AA, 4)
        else:
            cv2.fillConvexPoly(mask, box, 1.0, cv2.LINE_AA, 4)
        add_light(canvas, mask, hue, log_uniform(rng, 1.0, 15.0), max(0.6, 0.35 * min(w, h)))


def add_lookalikes(canvas, rng):
    """Bright things that a careless model takes for a plate. They get no label."""
    for _ in range(int(rng.choice([0, 1, 2, 3], p=[0.45, 0.3, 0.15, 0.1]))):
        kind = rng.choice(["text", "cluster", "row"], p=[0.4, 0.4, 0.2])
        x, y = rng.uniform(0, SIZE, 2)
        hue = [(1.0, 1.0, 1.0), (0.07, 0.1, 1.0), (1.0, 0.5, 0.12), (0.2, 0.6, 1.0)][int(rng.choice(4, p=[0.4, 0.25, 0.25, 0.1]))]
        mask = np.zeros((SIZE, SIZE), np.float32)
        if kind == "text":                                   # signs, screens, scoreboards
            chars = list("ABCDEFGHIJKLMNOPRSTUVWXYZabcdehkmnorstuz0123456789:")
            text = "".join(rng.choice(chars, int(rng.integers(3, 11))))
            size = log_uniform(rng, 0.25, 1.6)
            drawn = np.zeros((SIZE, SIZE), np.uint8)
            cv2.putText(drawn, text, (int(x - 60 * size), int(y)), int(rng.choice([0, 2, 3, 4])), size, 255,
                        max(1, int(round(size * rng.uniform(1, 3)))), cv2.LINE_AA)
            mask = drawn.astype(np.float32) / 255
            gain, sigma = log_uniform(rng, 0.2, 2.0), 0.8
        elif kind == "cluster":                              # small lamps, reflections, wheel LEDs
            spread = log_uniform(rng, 4, 30)
            for _ in range(int(rng.integers(2, 7))):
                cx, cy = np.array([x, y]) + rng.normal(0, 1, 2) * spread
                cv2.circle(mask, (int(cx * 16), int(cy * 16)), int(log_uniform(rng, 0.6, 3.5) * 16), 1.0, -1, cv2.LINE_AA, 4)
            gain, sigma = log_uniform(rng, 0.4, 8.0), 1.0
        else:                                                # three or more bars: gauges, windows
            h = log_uniform(rng, 5, 50)
            w, gap = h * rng.uniform(0.1, 0.4), h * rng.uniform(0.3, 0.9)
            for k in range(int(rng.integers(3, 7))):
                box = cv2.boxPoints((((x + k * (w + gap)) * 16, y * 16), (max(w, 1) * 16, h * 16), 0.0))
                cv2.fillConvexPoly(mask, box.round().astype(np.int32), 1.0, cv2.LINE_AA, 4)
            gain, sigma = log_uniform(rng, 0.4, 6.0), max(0.6, 0.3 * w)
        add_light(canvas, mask, hue, gain, sigma)


def draw_body(canvas, box, light, rng, taken):
    """Draw a rough robot body (overlapping dark panels, maybe wheels) behind a plate.

    box: plate box. Skipped for panels that would cover another plate in taken."""
    c, size = (box[:2] + box[2:]) / 2, (box[2:] - box[:2])
    unit = float(max(size))
    for k in range(int(rng.integers(2, 8))):
        half = unit * rng.uniform(0.25, 1.3, 2) if k else size * rng.uniform(0.55, 1.1, 2)
        mid = c + (rng.normal(0, 0.7, 2) * unit if k else rng.normal(0, 0.08, 2) * unit)
        r = float(np.hypot(*half)) * 1.1
        if any(mid[0] + r > t[0] and mid[0] - r < t[2] and mid[1] + r > t[1] and mid[1] - r < t[3] for t in taken):
            continue
        shade = log_uniform(rng, 0.004, 0.12) if rng.random() < 0.85 else log_uniform(rng, 0.12, 0.6)
        colour = np.float32(np.clip(shade * light * np.exp(rng.normal(0, 0.12, 3)), 0, 1) ** (1 / 2.2))
        mask = np.zeros((SIZE, SIZE), np.float32)
        if k and rng.random() < 0.25:                        # wheel
            cv2.circle(mask, (int(mid[0] * 16), int(mid[1] * 16)), int(half.min() * 16), 1.0, -1, cv2.LINE_AA, 4)
        else:
            quad = cv2.boxPoints(((0, 0), (float(2 * half[0]), float(2 * half[1])), rng.normal(0, 8)))
            quad = (quad + rng.normal(0, 0.06, (4, 2)) * unit + mid) * 16
            cv2.fillConvexPoly(mask, quad.round().astype(np.int32), 1.0, cv2.LINE_AA, 4)
        ramp = 1 + rng.uniform(-0.5, 0.5) * np.linspace(-1, 1, SIZE, dtype=np.float32)[:, None]
        canvas[:] = canvas * (1 - mask[..., None]) + np.clip(colour * ramp[..., None], 0, 1) * mask[..., None]


def place_plate(canvas, entry, raw_dir, exposure, rng, taken, light=None, features=(), beside=None):
    """Paste one plate onto canvas (float BGR 0-1, edited in place). Returns its label or None.

    light: BGR light on the plate; None = the camera exposure alone.
    beside: label of a plate on the same robot, to put this one next to."""
    src = raw_dir / entry["file"]
    rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    mask_path = src.with_name(src.stem + "_led.png")
    led = read_led_mask(mask_path) if mask_path.exists() else None
    bars = np.array(entry["lightbar_tl_bl_br_tr"], np.float32)
    plate = np.array(entry["plate_tl_bl_br_tr"], np.float32)
    bar_len = float((np.linalg.norm(bars[1] - bars[0]) + np.linalg.norm(bars[2] - bars[3])) / 2)
    look = random_look(rng, exposure=exposure)
    if light is not None:
        look["exposure"] = light * log_uniform(rng, 0.7, 1.4)
        look["led_bgr"] = random_led_bgr(entry["color"], rng)
    out = camera_look(rgba, led, entry["color"], bar_len=bar_len, **look).astype(np.float32) / 255

    # Size: the gap between the bars, log-uniform from far away to close up.
    gap = float(np.linalg.norm((bars[0] + bars[1]) / 2 - (bars[2] + bars[3]) / 2))
    front_gap = gap / max(np.cos(np.radians(entry["yaw"])), 0.3)     # size if seen front-on
    target = float(np.exp(rng.uniform(np.log(MIN_PLATE_PX), np.log(MAX_PLATE_PX))))
    if "size" in features:
        target = log_uniform(rng, 7, 80) if rng.random() < 0.8 else log_uniform(rng, 80, MAX_PLATE_PX)
    if beside:
        target = beside["front_px"] * rng.uniform(0.85, 1.15)
    if "taper" in features:
        seen = 0.0                                           # width between the bars in the image
        while not MIN_LEGIBLE_PX <= seen <= MAX_PLATE_PX:
            seen = float(np.exp(rng.normal(np.log(30), 0.8)))
        target = seen * front_gap / gap
        if beside:
            target = beside["front_px"] * rng.uniform(0.85, 1.15)
            if target * gap / front_gap < MIN_LEGIBLE_PX:
                return None                                  # turned too far to read: leave it out
    elif "legible" in features:
        target = max(target, MIN_LEGIBLE_PX * front_gap / gap)
    scale = target / front_gap
    roll = float(rng.normal(0, 6))
    src_size = rgba.shape[0]
    dst_size = max(4, int(round(src_size * scale)))
    scale = dst_size / src_size

    premult = np.dstack([out[..., :3] * out[..., 3:], out[..., 3]])
    rot = cv2.getRotationMatrix2D((src_size / 2, src_size / 2), roll, 1.0)
    premult = cv2.warpAffine(premult, rot, (src_size, src_size), flags=cv2.INTER_LINEAR)
    premult = cv2.resize(premult, (dst_size, dst_size),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    def move(pts, off):
        return (np.hstack([pts, np.ones((4, 1), np.float32)]) @ rot.T) * scale + off

    # Position: keep the middle of the plate inside the frame, and off other plates.
    centre0 = move(bars, 0).mean(0)
    for _ in range(20):
        if beside:
            step = target * np.array([rng.choice([-1, 1]) * rng.uniform(1.0, 2.6), rng.normal(0, 0.15)])
            centre = np.mean(beside["lightbar_tl_bl_br_tr"], 0) + step
            if not (0.04 * SIZE < centre.min() and centre.max() < 0.96 * SIZE):
                continue
        else:
            centre = rng.uniform(0.08 * SIZE, 0.92 * SIZE, 2)
        off = centre - centre0
        box = np.r_[move(plate, off).min(0), move(plate, off).max(0)]
        if all(box[0] > t[2] or box[2] < t[0] or box[1] > t[3] or box[3] < t[1] for t in taken):
            break
    else:
        return None
    if "body" in features and rng.random() < 0.75:
        draw_body(canvas, box, light if light is not None else exposure, rng, taken)
    taken.append(box)

    x0, y0 = int(round(off[0])), int(round(off[1]))
    off = np.float32([x0, y0])
    a0, b0 = max(0, x0), max(0, y0)
    a1, b1 = min(SIZE, x0 + dst_size), min(SIZE, y0 + dst_size)
    if a1 <= a0 or b1 <= b0:
        return None
    fg = premult[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
    canvas[b0:b1, a0:a1] = fg[..., :3] + canvas[b0:b1, a0:a1] * (1 - fg[..., 3:])

    return dict(type=entry["plate"], color=entry["color"], yaw=entry["yaw"], pitch=entry["pitch"], front_px=round(target, 1),
                gap_px=round(float(np.linalg.norm(move(bars, off)[[0, 1]].mean(0) - move(bars, off)[[2, 3]].mean(0))), 1),
                lightbar_tl_bl_br_tr=move(bars, off).round(2).tolist(),
                plate_tl_bl_br_tr=move(plate, off).round(2).tolist(),
                look={k: np.round(v, 3).tolist() for k, v in look.items()})


def motion_blur(img, length, angle):
    """Smear the frame along a line of the given length (px) and angle (degrees)."""
    n = int(np.ceil(length)) // 2 * 2 + 3
    k = np.zeros((n, n), np.float32)
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * length / 2
    a, b = ((n // 2 - d) * 16).round().astype(int), ((n // 2 + d) * 16).round().astype(int)
    cv2.line(k, tuple(a.tolist()), tuple(b.tolist()), 1.0, 1, cv2.LINE_AA, 4)
    return cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)


def camera_noise(img, rng, features=()):
    """Whole-frame lens blur and sensor noise. img: float BGR 0-1."""
    sigma = float(rng.uniform(0, 1.0))
    if "blur" in features:
        sigma *= 1.5
        if rng.random() < 0.35:
            img = np.clip(motion_blur(img ** 2.2, log_uniform(rng, 2, 14), rng.uniform(0, 180)), 0, 1) ** (1 / 2.2)
    if sigma > 0.25:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    noise = float(rng.uniform(0, 0.02))
    return np.clip(img + rng.normal(0, noise, img.shape).astype(np.float32), 0, 1)


def write_label_file(path, plates):
    """One line per plate, in pixels: color type x_tl y_tl x_bl y_bl x_br y_br x_tr y_tr."""
    lines = []
    for p in plates:
        pts = np.array(p["lightbar_tl_bl_br_tr"]).ravel()
        lines.append(f"{COLORS.index(p['color'])} {TYPES.index(p['type'])} " + " ".join(f"{v:.2f}" for v in pts))
    Path(path).write_text("\n".join(lines))


_shared = {}


def _init_worker(seed, raw_dir, bg_roots, out, features=(), bg_split="all"):
    cv2.setNumThreads(1)
    raw_dir = Path(raw_dir)
    _shared.update(seed=seed, raw_dir=raw_dir, out=Path(out),
                   entries=json.loads((raw_dir / "labels.json").read_text()),
                   features=features, backgrounds=split_backgrounds(list_backgrounds(*bg_roots), bg_split))


def make_image(i):
    """Build and save image number i. Its random numbers depend only on (seed, i)."""
    rng = np.random.default_rng([_shared["seed"], i])
    entries, out = _shared["entries"], _shared["out"]
    features = _shared["features"]
    plate_light = None
    if "light" in features:
        exposure, plate_light, bg_light = scene_light(rng)
    else:
        bg_light = exposure = float(np.exp(rng.uniform(np.log(0.15), np.log(1.0))))
    canvas = expose(random_background(_shared["backgrounds"], rng), np.float32(bg_light))
    if "distractors" in features:
        add_distractors(canvas, rng)
    if "lookalikes" in features:
        add_lookalikes(canvas, rng)
    count = int(rng.choice([0, 1, 2, 3], p=[0.10, 0.35, 0.40, 0.15] if "pairs" in features else [0.05, 0.55, 0.28, 0.12]))
    plates, taken = [], []
    for _ in range(count):
        # Every plate after the first is often on the same robot as the one before it.
        beside = plates[-1] if "pairs" in features and plates and rng.random() < 0.7 else None
        # Unlit plates are a third of the renders; keep them to about one in ten.
        while True:
            entry = entries[int(rng.integers(len(entries)))]
            if beside and entry["color"] != beside["color"]:
                continue
            if beside or entry["color"] != "off" or rng.random() < 0.2:
                break
        label = place_plate(canvas, entry, _shared["raw_dir"], exposure, rng, taken, plate_light, features, beside)
        if label:
            plates.append(label)
    img = (camera_noise(canvas, rng, features) * 255).round().astype(np.uint8)
    name = f"{i:06d}"
    cv2.imwrite(str(out / "images" / f"{name}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
    write_label_file(out / "labels" / f"{name}.txt", plates)
    return dict(file=f"images/{name}.jpg", exposure=round(exposure, 3), plates=plates)


def generate(out, n, seed, raw_dir, bg_roots, workers=1, features=(), bg_split="all"):
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    args = (seed, raw_dir, bg_roots, out, tuple(features), bg_split)
    if workers <= 1:
        _init_worker(*args)
        records = [make_image(i) for i in range(n)]
    else:
        from multiprocessing import Pool
        with Pool(workers, initializer=_init_worker, initargs=args) as pool:
            records = pool.map(make_image, range(n), chunksize=16)
    (out / "labels.json").write_text(json.dumps(records))
    return records


def relabel(out):
    """Rewrite labels/*.txt from labels.json (after a change of label format)."""
    out = Path(out)
    for r in json.loads((out / "labels.json").read_text()):
        write_label_file(out / "labels" / (Path(r["file"]).stem + ".txt"), r["plates"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synth/train")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--raw", default="data/plates/renders_raw")
    p.add_argument("--backgrounds", nargs="+",
                   default=["data/backgrounds/coco_val2017", "data/backgrounds/indoor67"])
    p.add_argument("--bg-split", choices=["all", "train", "val"], default="all",
                   help="keep training and validation images on different backgrounds")
    p.add_argument("--features", nargs="*", default=FEATURES, choices=FEATURES + EXTRA_FEATURES + ["none"])
    p.add_argument("--relabel", action="store_true", help="only rewrite the label files of --out")
    args = p.parse_args()
    if args.relabel:
        relabel(args.out)
        print("relabelled", args.out)
        return
    records = generate(args.out, args.n, args.seed, args.raw, args.backgrounds, args.workers,
                       [f for f in args.features if f != "none"], args.bg_split)
    gaps = [pl["gap_px"] for r in records for pl in r["plates"]]
    print(f"{len(records)} images, {len(gaps)} plates -> {args.out}")
    print("plate size (px between bars) min/median/max:",
          round(min(gaps), 1), round(float(np.median(gaps)), 1), round(max(gaps), 1))


if __name__ == "__main__":
    main()
