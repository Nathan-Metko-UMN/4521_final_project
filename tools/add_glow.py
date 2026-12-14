"""Turn raw plate renders (tools/render_plates.py) into camera-like RGBA images.

Usage:
    python tools/add_glow.py <raw_dir> <out_dir> [--exposure 0.3] [--led 16]
                             [--bloom 0.06] [--tail 0.08] [--scatter 1.0] [--hot 0]
    python tools/add_glow.py <raw_dir> <out_dir> --random [--seed 0]

For every <name>.png with a matching <name>_led.png mask this
  * darkens the plate (--exposure, 1 = as rendered). Robot cameras run a short
    exposure, so the plate is almost black and the symbol is a dim grey;
  * lights the bars the way a camera records them. The bar keeps its CAD shape
    and is given a brightness far above what the sensor can record (--led, in
    multiples of sensor white). That light is spread by a small blur (--bloom,
    its radius as a fraction of the bar length) plus a wider, weaker one
    (--tail, the share of light in it), then clipped. Clipping is what turns the
    centre white and leaves a coloured fringe; nothing is painted on. --scatter
    is the share of the light that gets spread; the rest stays in a hard-edged
    bar, as Blender's Glare node does.
Outside the plate the bloom is stored as colour + partial alpha, so a normal
alpha paste onto a background tints the background.
Images without a mask (unlit plates) only get the exposure change.
labels.json is copied unchanged; it also supplies each image's bar length.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

# Linear-light BGR of the LEDs at brightness 1. The weaker channels reach
# sensor white once --led is high enough, which is what whitens the core.
LED_BGR = {"red": (0.07, 0.10, 1.0), "blue": (1.0, 0.5, 0.12)}
TAIL_SCALE = 4.0          # the wide lobe is this many times the tight one
DEFAULT_BAR_FRAC = 0.195  # bar length / image size when labels.json is missing


def to_linear(x):
    return x ** 2.2


def to_display(x):
    return np.clip(x, 0, 1) ** (1 / 2.2)


def camera_look(rgba, led, color, exposure=0.3, led_gain=16.0, bloom=0.06, tail=0.08, bar_len=None, scatter=1.0, hot=0.0,
                led_bgr=None):
    """rgba: uint8 HxWx4 (BGRA). led: uint8 HxW mask or None. Returns uint8 HxWx4.

    exposure: one number, or three (BGR) when the scene light is coloured.
    led_bgr: linear BGR of the LEDs if not the standard LED_BGR[color].
    bar_len: light bar length in pixels (sets the bloom size); None = typical.
    scatter: share of the LED light that is spread into the bloom. The rest
    stays in the bar itself, which keeps a hard edge at its CAD width.
    hot: how much brighter the middle of the bar is than its edges (0 = even).
    With a low led_gain this gives a coloured bar with a paler centre line.
    """
    size = rgba.shape[0]
    plate = to_linear(rgba[..., :3].astype(np.float32) / 255) * np.float32(exposure)
    alpha = rgba[..., 3:4].astype(np.float32) / 255
    if led is None or color not in LED_BGR:
        out = np.dstack([to_display(plate), alpha])
        return (out * 255).round().astype(np.uint8)

    m = (led.astype(np.float32) / 255)[..., None]
    bar_px = bar_len or DEFAULT_BAR_FRAC * size
    level = m * led_gain
    if hot > 0:
        inner = cv2.GaussianBlur(m, (0, 0), 0.03 * bar_px)
        inner = (inner / max(float(inner.max()), 1e-6))[..., None] if inner.ndim == 2 else inner / max(float(inner.max()), 1e-6)
        level = level * (1 + hot * inner ** 2)
    light = level * np.array(LED_BGR[color] if led_bgr is None else led_bgr, np.float32)
    sigma = max(0.3, bloom * bar_px)
    spread = (1 - tail) * cv2.GaussianBlur(light, (0, 0), sigma)
    if tail > 0:
        spread += tail * cv2.GaussianBlur(light, (0, 0), sigma * TAIL_SCALE)
    spread = (1 - scatter) * light + scatter * spread

    on_plate = to_display(plate * (1 - m) + spread)       # bloom added to the plate
    off_plate = to_display(spread)                        # bloom alone, over nothing
    glow_a = off_plate.max(axis=2, keepdims=True)
    out_a = alpha + (1 - alpha) * glow_a
    premult = alpha * on_plate + (1 - alpha) * off_plate
    out = np.where(out_a > 1e-4, premult / np.maximum(out_a, 1e-4), 0)
    return (np.dstack([np.clip(out, 0, 1), out_a]) * 255).round().astype(np.uint8)


def random_look(rng, heavy_share=0.3, exposure=None):
    """Draw one camera look: keyword arguments for camera_look().

    exposure: fix the camera exposure (e.g. one value shared by every plate and
    the background of an image); None draws one between 0.15 and 1.

    heavy_share: fraction of draws that get the blown-out, heavy-bloom look.

    rng: numpy Generator (np.random.default_rng()). The camera exposure scales
    the plate and the LEDs together, so dark plates come with coloured,
    unclipped bars and bright plates with paler, more blown-out ones.
    """
    if exposure is None:
        exposure = float(np.exp(rng.uniform(np.log(0.15), np.log(1.0))))
    if rng.random() < heavy_share:
        # Blown-out look (review batches L and M): white bar, large bloom.
        return dict(exposure=exposure,
                    led_gain=float(np.exp(rng.uniform(np.log(12.0), np.log(30.0)))),
                    bloom=float(rng.uniform(0.05, 0.10)),
                    tail=float(rng.uniform(0.03, 0.12)),
                    scatter=float(rng.uniform(0.40, 0.70)),
                    hot=0.0)
    led_power = float(np.exp(rng.uniform(np.log(4.0), np.log(12.0))))   # LED brightness at exposure 1
    return dict(exposure=exposure,
                led_gain=max(1.0, led_power * exposure),
                bloom=float(rng.uniform(0.04, 0.09)),
                tail=float(rng.uniform(0.0, 0.10)),
                scatter=float(rng.uniform(0.25, 0.60)),
                hot=float(rng.uniform(0.3, 1.5)))


def read_led_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return (mask[..., 2].astype(np.float32) * mask[..., 3] / 255).astype(np.uint8)


def bar_lengths(raw):
    """file -> mean light bar length in pixels, from labels.json."""
    f = Path(raw) / "labels.json"
    if not f.exists():
        return {}
    out = {}
    for e in json.loads(f.read_text()):
        q = np.array(e["lightbar_tl_bl_br_tr"], np.float32)
        out[e["file"].replace("\\", "/")] = float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw_dir")
    p.add_argument("out_dir")
    p.add_argument("--exposure", type=float, default=0.3)
    p.add_argument("--led", type=float, default=16.0)
    p.add_argument("--bloom", type=float, default=0.06)
    p.add_argument("--tail", type=float, default=0.08)
    p.add_argument("--scatter", type=float, default=1.0)
    p.add_argument("--hot", type=float, default=0.0)
    p.add_argument("--random", action="store_true", help="draw a new look for every image (ignores the options above)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    raw, out = Path(args.raw_dir), Path(args.out_dir)
    lengths = bar_lengths(raw)
    rng = np.random.default_rng(args.seed)
    n = 0
    for src in sorted(raw.rglob("*.png")):
        if src.stem.endswith("_led"):
            continue
        rel = src.relative_to(raw)
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        mask_path = src.with_name(src.stem + "_led.png")
        color = src.parent.name.rsplit("_", 1)[-1]
        led = read_led_mask(mask_path) if mask_path.exists() else None
        if args.random:
            look = random_look(rng)
        else:
            look = dict(exposure=args.exposure, led_gain=args.led, bloom=args.bloom, tail=args.tail,
                        scatter=args.scatter, hot=args.hot)
        cv2.imwrite(str(dst), camera_look(rgba, led, color, bar_len=lengths.get(rel.as_posix()), **look))
        n += 1
    if (raw / "labels.json").exists():
        shutil.copyfile(raw / "labels.json", out / "labels.json")
    print(f"{n} images -> {out}")


if __name__ == "__main__":
    main()
