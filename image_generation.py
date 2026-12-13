"""Generate synthetic armor-plate images by pasting plate renders on backgrounds.

Usage:
    python image_generation.py --out data/synth/train --n 20000 --seed 1 --workers 12

Each image gets one camera exposure, shared by the background and every plate
in it, so a dark plate always sits in a dark scene. Plate size runs from a few
pixels (far away) to most of the frame (close), spread evenly on a log scale.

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


def list_backgrounds(*roots):
    return [p for r in roots for p in sorted(Path(r).rglob("*")) if p.suffix.lower() in EXTS]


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


def place_plate(canvas, entry, raw_dir, exposure, rng, taken):
    """Paste one plate onto canvas (float BGR 0-1, edited in place). Returns its label or None."""
    src = raw_dir / entry["file"]
    rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    mask_path = src.with_name(src.stem + "_led.png")
    led = read_led_mask(mask_path) if mask_path.exists() else None
    bars = np.array(entry["lightbar_tl_bl_br_tr"], np.float32)
    plate = np.array(entry["plate_tl_bl_br_tr"], np.float32)
    bar_len = float((np.linalg.norm(bars[1] - bars[0]) + np.linalg.norm(bars[2] - bars[3])) / 2)
    look = random_look(rng, exposure=exposure)
    out = camera_look(rgba, led, entry["color"], bar_len=bar_len, **look).astype(np.float32) / 255

    # Size: the gap between the bars, log-uniform from far away to close up.
    gap = float(np.linalg.norm((bars[0] + bars[1]) / 2 - (bars[2] + bars[3]) / 2))
    front_gap = gap / max(np.cos(np.radians(entry["yaw"])), 0.3)     # size if seen front-on
    target = float(np.exp(rng.uniform(np.log(MIN_PLATE_PX), np.log(MAX_PLATE_PX))))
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
        centre = rng.uniform(0.08 * SIZE, 0.92 * SIZE, 2)
        off = centre - centre0
        box = np.r_[move(plate, off).min(0), move(plate, off).max(0)]
        if all(box[0] > t[2] or box[2] < t[0] or box[1] > t[3] or box[3] < t[1] for t in taken):
            break
    else:
        return None
    taken.append(box)

    x0, y0 = int(round(off[0])), int(round(off[1]))
    off = np.float32([x0, y0])
    a0, b0 = max(0, x0), max(0, y0)
    a1, b1 = min(SIZE, x0 + dst_size), min(SIZE, y0 + dst_size)
    if a1 <= a0 or b1 <= b0:
        return None
    fg = premult[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
    canvas[b0:b1, a0:a1] = fg[..., :3] + canvas[b0:b1, a0:a1] * (1 - fg[..., 3:])

    return dict(type=entry["plate"], color=entry["color"], yaw=entry["yaw"], pitch=entry["pitch"],
                gap_px=round(float(np.linalg.norm(move(bars, off)[[0, 1]].mean(0) - move(bars, off)[[2, 3]].mean(0))), 1),
                lightbar_tl_bl_br_tr=move(bars, off).round(2).tolist(),
                plate_tl_bl_br_tr=move(plate, off).round(2).tolist(),
                look={k: round(v, 3) for k, v in look.items()})


def camera_noise(img, rng):
    """Whole-frame lens blur and sensor noise. img: float BGR 0-1."""
    sigma = float(rng.uniform(0, 1.0))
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


def _init_worker(seed, raw_dir, bg_roots, out):
    cv2.setNumThreads(1)
    raw_dir = Path(raw_dir)
    _shared.update(seed=seed, raw_dir=raw_dir, out=Path(out),
                   entries=json.loads((raw_dir / "labels.json").read_text()),
                   backgrounds=list_backgrounds(*bg_roots))


def make_image(i):
    """Build and save image number i. Its random numbers depend only on (seed, i)."""
    rng = np.random.default_rng([_shared["seed"], i])
    entries, out = _shared["entries"], _shared["out"]
    exposure = float(np.exp(rng.uniform(np.log(0.15), np.log(1.0))))
    canvas = expose(random_background(_shared["backgrounds"], rng), exposure)
    count = int(rng.choice([0, 1, 2, 3], p=[0.05, 0.55, 0.28, 0.12]))
    plates, taken = [], []
    for _ in range(count):
        # Unlit plates are a third of the renders; keep them to about one in ten.
        while True:
            entry = entries[int(rng.integers(len(entries)))]
            if entry["color"] != "off" or rng.random() < 0.2:
                break
        label = place_plate(canvas, entry, _shared["raw_dir"], exposure, rng, taken)
        if label:
            plates.append(label)
    img = (camera_noise(canvas, rng) * 255).round().astype(np.uint8)
    name = f"{i:06d}"
    cv2.imwrite(str(out / "images" / f"{name}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
    write_label_file(out / "labels" / f"{name}.txt", plates)
    return dict(file=f"images/{name}.jpg", exposure=round(exposure, 3), plates=plates)


def generate(out, n, seed, raw_dir, bg_roots, workers=1):
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    args = (seed, raw_dir, bg_roots, out)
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
    p.add_argument("--relabel", action="store_true", help="only rewrite the label files of --out")
    args = p.parse_args()
    if args.relabel:
        relabel(args.out)
        print("relabelled", args.out)
        return
    records = generate(args.out, args.n, args.seed, args.raw, args.backgrounds, args.workers)
    gaps = [pl["gap_px"] for r in records for pl in r["plates"]]
    print(f"{len(records)} images, {len(gaps)} plates -> {args.out}")
    print("plate size (px between bars) min/median/max:",
          round(min(gaps), 1), round(float(np.median(gaps)), 1), round(max(gaps), 1))


if __name__ == "__main__":
    main()
