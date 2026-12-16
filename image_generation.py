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
Version 4, not on by default (replaces size and legible when given):
    taper        plate width as seen follows one smooth bump, most common around
                 30 px and fading out towards 9 and 300 px. "legible" instead moved
                 every smaller plate to exactly 9 px, which made 1 in 6 plates tiny
Version 5, "--features v5" (version 4 without body, plus these):
    mount        85% of plates are mounted as the robot manual says: no roll, facing 15
                 degrees upwards, any yaw to 75 degrees equally often. From about 65
                 degrees only one light bar can be seen; the sticker then always gets
                 enough light to tell the plate from a stray light. A second plate
                 on the same robot is turned 90 degrees from the first and has the same
                 number. The other 15% keep free angles (ramps, loose plates)
    dark         70% of images have a low camera exposure: dark scene, coloured bars, thin
                 glow. The other 30% have a high exposure and a brighter scene
    overexposed  80% of the high-exposure images have bars too bright for the camera:
                 whitish centre, large coloured glow. Equally often for red and blue. One
                 in seven of them is a dim room, where the bars clip but the scene stays
                 dark
    cover        something small in front of 10% of plates: a cable, part, hand or mark.
                 It may hide one of the two light bars completely.
                 The same things also appear away from plates, in 10% of images
    worn         scratches, dirt, chips, fading and glare on 60% of stickers

Version 6, "--features v6" (version 5 with mount and pairs replaced by robot, plus balls and balance):
    robot        plates always come as the four plates of one robot: 90 degrees apart,
                 same number and colour, 19 to 32 cm from its centre, lower edges at most
                 100 mm apart (manual S149 to S153). Heading, tilt and roll turn the whole
                 robot. Plates turned more than 80 degrees are drawn but not labelled,
                 past 105 degrees they are behind the robot and not drawn
    balls        unlabelled projectiles on 40% of images, often two side by side
    balance      50% low exposure instead of 70%; 20% unlit robots, with enough light
                 to see them
    faint        EVERY image is very dark, as with a very short camera exposure: the sticker
                 is barely brighter than black and the bars are plain colour without any glow.
                 Meant for a separate set that is added to version 6 ("--features v6 faint").
                 No unlit robots (nothing of them could be seen), and plates turned more than
                 60 degrees get no label, because one thin bar alone does not show a plate
    black        with faint: darker still. The background is practically black, the sticker is
                 only just above black, and nothing but lights stands out
    shutter      no motion blur on images with a low exposure: the shutter is open too
                 briefly for anything to move. The lens can still be a little out of focus
    lamps        rows of lamps at any angle and spacing on 30% of images, such as LED strips
                 behind a cover. Two neighbours look like the light bars of a plate. No label
    empty        no robots at all, only backgrounds and lights. tools/hard_negatives.py
                 picks the ones that fool a trained model
    icons        15% of the robots carry plates without a sentry, 1 or 3 on them: an empty plate
                 or another character. No label, so two light bars alone are not enough. Not on
                 robots smaller than 14 px between the bars, where no icon can be read anyway
Version 8 = v6 + lamps + shutter + icons, see EXPERIMENTS.md
Version 9 = version 8 + lightbar rfid muzzle loose steep unlit30, see EXPERIMENTS.md
Version 10, "--features v10" = version 9 without unlit30, plus:
    unlit10      unlit robots 10% (version 8: 20%, version 9: 30%). Unlit plates matter least
    readable     unlit robots get more light (sticker at least 0.2 instead of 0.12), and after the
                 image is finished, an unlit plate whose contrast inside its label (grey levels,
                 95th minus 5th percentile) is under READABLE_CONTRAST is drawn but not labelled:
                 a dark smudge is not an unlit plate. 98% of the real unlit plates of the
                 development footage are above 30 at 416 px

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
EXTRA_FEATURES = ["taper", "mount", "dark", "overexposed", "cover", "worn", "robot", "balls", "balance", "faint", "black", "shutter", "lamps", "empty", "icons",
                  "lightbar", "rfid", "muzzle", "loose", "steep", "unlit30",     # version 9
                  "unlit10", "readable",                                           # version 10
                  "near", "teamlights", "colourglow", "clutter", "x5"]             # version 11 (proposed)
MODULES = ["lightbar", "rfid", "muzzle"]                    # referee-system lights, tools/render_lights.py
LIGHTS_DIR = "renders_lights"                                # their renders, next to renders_raw
STEEP_SHARE = {25: 0.06, 35: 0.06, 45: 0.06}                # camera looking down steeply (version 9 "steep")
VERSION_5 = ["light", "distractors", "blur", "pairs", "lookalikes", "taper", "mount", "dark", "overexposed", "cover", "worn"]
VERSION_6 = ["light", "distractors", "blur", "lookalikes", "dark", "overexposed", "cover", "worn", "robot", "balls", "balance"]
VERSION_9 = VERSION_6 + ["shutter", "lamps", "icons", "lightbar", "rfid", "muzzle", "loose", "steep", "unlit30"]
VERSION_10 = [f for f in VERSION_9 if f != "unlit30"] + ["unlit10", "readable"]
# "near" (lights beside the plates) was dropped on the user's word: the distractors wanted are grey
# structure behind the plates, not lights ("clutter").
VERSION_11 = VERSION_10 + ["clutter", "teamlights", "colourglow"]
READABLE_CONTRAST = 30
# LED gain of the "over" look. Version 11 ("colourglow"): lower, so the halo of a blown-out bar keeps
# its colour, as on 94-96% of the real blue plates of the development footage (synth10: 66%).
OVER_GAIN = {False: (40, 160), True: (12, 50)}                                       # version 10 "readable", grey levels 0-255
CAMERA_SHARE = {-4: 0.2, 2: 0.4, 8: 0.3, 15: 0.1}        # camera tilts of the mounted renders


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


def scene_light(rng, camera=None):
    """Draw the lighting of one image: (camera exposure, plate light BGR, background light BGR).

    The light values multiply linear brightness. Arena backgrounds are darker than
    the lit plates, and arena light is often blue or purple."""
    level = log_uniform(rng, *{None: (0.08, 1.6), "low": (0.015, 0.2), "high": (0.25, 1.6)}[camera])
    exposure = float(np.clip(level * np.exp(rng.normal(0, 0.6)), 0.15, 1.0))     # sets the LED brightness
    kind = rng.random()
    if kind < 0.45:                                          # near neutral
        tint = np.exp(rng.normal(0, 0.10, 3))
    elif kind < 0.85:                                        # blue to purple
        tint = np.array([log_uniform(rng, 1.3, 5.0), 1.0, log_uniform(rng, 0.6, 2.2)])
    else:                                                    # warm
        tint = np.array([log_uniform(rng, 0.4, 0.9), 1.0, log_uniform(rng, 1.0, 1.8)])
    tint = tint / tint.mean()
    return exposure, level * tint, level * log_uniform(rng, 0.4 if camera == "high" else 0.15, 1.5) * tint


def random_led_bgr(color, rng):
    """LED hue as different cameras record it: red to orange/pink, blue to cyan/violet."""
    if color == "red":
        return [log_uniform(rng, 0.04, 0.25), log_uniform(rng, 0.04, 0.22), 1.0]
    if "colourglow" in _shared.get("features", ()):         # version 11: blue to cyan, not violet
        return [1.0, log_uniform(rng, 0.12, 0.4), log_uniform(rng, 0.02, 0.15)]
    return [1.0, log_uniform(rng, 0.2, 0.65), log_uniform(rng, 0.05, 0.35)]


def add_light(canvas, mask, bgr, gain, sigma):
    """Add a glowing light of the given shape (mask 0-1) to canvas, in linear light."""
    light = mask[..., None] * np.float32(bgr) * gain
    if _shared.get("no_glow"):
        canvas[:] = np.clip(canvas ** 2.2 + light * 0.3, 0, 1) ** (1 / 2.2)
        return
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


def add_lamp_rows(canvas, rng):
    """One or two rows of lamps: LED strips, ceiling lights, bulbs. They get no label."""
    for _ in range(int(rng.choice([1, 2], p=[0.75, 0.25]))):
        centre, angle = rng.uniform(0, SIZE, 2), np.radians(rng.normal(0, 35))
        along, across = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        h = log_uniform(rng, 2, 40)                          # lamp size across the row
        w, gap = h * log_uniform(rng, 0.15, 1.0), h * log_uniform(rng, 1.0, 5.0)
        gap = max(gap, 1.5 * w)
        n, turn = int(rng.integers(3, 12)), np.degrees(angle) + rng.normal(0, 6)
        # Even gaps (a strip), slightly uneven, or at random (bulbs, separate lamps). Seen at an angle,
        # lamps further away are smaller and closer together.
        uneven = [0.0, 0.15, 0.5][int(rng.choice(3, p=[0.35, 0.3, 0.35]))]
        shrink = log_uniform(rng, 0.8, 1.25) if rng.random() < 0.6 else 1.0
        sizes = np.clip(shrink ** (np.arange(n) - (n - 1) / 2), 0.4, 2.5)
        steps = np.maximum(gap * sizes * np.exp(rng.normal(0, 1, n) * uneven), 1.5 * w * sizes)
        places = np.cumsum(steps) - steps.sum() / 2
        round_lamps = rng.random() < 0.4
        mask = np.zeros((SIZE, SIZE), np.float32)
        for k, (place, size) in enumerate(zip(places, sizes)):
            x, y = centre + place * along + rng.normal(0, 0.3 * uneven) * h * across
            if rng.random() < 0.08 or not (-h < x < SIZE + h and -h < y < SIZE + h):     # a broken lamp, or outside
                continue
            power = float(rng.uniform(0.6, 1.0))
            if round_lamps:
                cv2.circle(mask, (int(x * 16), int(y * 16)), max(8, int(w * size * 8)), power, -1, cv2.LINE_AA, 4)
            else:
                box = cv2.boxPoints(((x * 16, y * 16), (max(w * size, 1) * 16, max(h * size, 1) * 16), turn))
                cv2.fillConvexPoly(mask, box.round().astype(np.int32), power, cv2.LINE_AA, 4)
        if rng.random() < 0.5:                               # a cover that glows between the lamps
            a, b = centre + (places[0] - gap * sizes[0] / 2) * along, centre + (places[-1] + gap * sizes[-1] / 2) * along
            side = across * h * rng.uniform(0.5, 0.8)
            tube = np.zeros_like(mask)
            cv2.fillConvexPoly(tube, (np.array([a - side * sizes[0], b - side * sizes[-1], b + side * sizes[-1], a + side * sizes[0]]) * 16).round().astype(np.int32), 1.0, cv2.LINE_AA, 4)
            mask = np.maximum(mask, tube * rng.uniform(0.02, 0.35))
        hue = [(1.0, 1.0, 1.0), (1.0, 0.75, 0.5), (0.5, 0.8, 1.0), (1.0, 0.45, 0.12), (0.07, 0.1, 1.0)][int(rng.choice(5, p=[0.35, 0.2, 0.15, 0.2, 0.1]))]
        add_light(canvas, mask, hue, log_uniform(rng, 0.4, 10.0), max(0.6, rng.uniform(0.15, 0.5) * w))


def add_near(canvas, recs, color, look, rng):
    """Version 11 "near": lights around a robot's plates that are not plates, drawn on top of the robot
    and never on a plate. Our models' false alarms that no real-trained detector shares are lone bars,
    LED rows, glints and bright edges (EXPERIMENTS.md, "Do the open-source detectors fire where ours
    do?"); the old distractors are anywhere in the image, these are next to plates, often in the team
    colour. Returns the outline (4 corners) of each one drawn."""
    ref = recs[int(rng.integers(len(recs)))]
    bars = np.float32(ref["lightbar_tl_bl_br_tr"])
    L = float((np.linalg.norm(bars[1] - bars[0]) + np.linalg.norm(bars[2] - bars[3])) / 2)
    W = max(float(ref["gap_px"]), 4.0)
    L = max(L, 2.0)
    up = (bars[0] + bars[3] - bars[1] - bars[2]) / 2
    tilt = float(np.degrees(np.arctan2(up[0], -up[1]))) if np.linalg.norm(up) > 0 else 0.0
    avoid = []
    for r in recs:
        q = np.float32(r["plate_tl_bl_br_tr"])
        pad = 0.2 * np.ptp(q, 0).max()
        avoid.append(np.r_[q.min(0) - pad, q.max(0) + pad])
    team = None if color == "off" else color
    gain = float(np.clip(look.get("led_gain", 8.0), 1.0, 30.0))
    out = []
    for _ in range(int(rng.choice([1, 2, 3, 4], p=[0.35, 0.3, 0.2, 0.15]))):
        kind = str(rng.choice(["bar", "pair", "dots", "glint", "edge"], p=[0.3, 0.2, 0.2, 0.2, 0.1]))
        if team is None and kind in ("bar", "pair", "dots") and rng.random() < 0.5:
            kind = "glint"
        coloured = team is not None and kind in ("bar", "pair", "dots") and rng.random() < 0.8
        hue = random_led_bgr(team, rng) if coloured else [(1.0, 1.0, 1.0), (0.75, 0.9, 1.0), (1.0, 0.95, 0.85)][int(rng.integers(3))]
        for _ in range(12):
            ang = rng.uniform(0, 2 * np.pi)
            at = bars.mean(0) + np.array([np.cos(ang), np.sin(ang)]) * W * rng.uniform(0.7, 2.5)
            mask = np.zeros((SIZE, SIZE), np.float32)
            shapes = []
            if kind == "bar":                                # one bar like a plate's, no partner
                shapes.append((at, L * rng.uniform(0.5, 1.5), L * rng.uniform(0.12, 0.3), tilt + rng.normal(0, 15)))
            elif kind == "pair":                             # two bars that do not make a plate
                how = rng.choice(["lengths", "angle", "close", "far"])
                l1 = L * rng.uniform(0.7, 1.3)
                l2 = l1 * (rng.uniform(0.3, 0.6) if how == "lengths" else rng.uniform(0.85, 1.15))
                gap = l1 * (rng.uniform(0.3, 1.0) if how == "close" else rng.uniform(6, 9) if how == "far" else rng.uniform(2.0, 4.0))
                side = np.array([np.cos(np.radians(tilt)), np.sin(np.radians(tilt))])
                t2 = tilt + (rng.choice([-1, 1]) * rng.uniform(25, 60) if how == "angle" else rng.normal(0, 3))
                shapes += [(at - side * gap / 2, l1, l1 * 0.2, tilt), (at + side * gap / 2, l2, l1 * 0.2, t2)]
            elif kind == "dots":                             # a row of LEDs along the chassis
                d, n = L * rng.uniform(0.15, 0.35), int(rng.integers(3, 9))
                step, a = d * rng.uniform(1.5, 3.0), np.radians(tilt + 90 + rng.normal(0, 15))
                for k in range(n):
                    c = at + (k - (n - 1) / 2) * step * np.array([np.cos(a), np.sin(a)])
                    shapes.append((c, d, d, 0.0))
            elif kind == "glint":                            # a shiny spot on the robot
                for _ in range(int(rng.integers(1, 4))):
                    r = L * rng.uniform(0.1, 0.5)
                    shapes.append((at + rng.normal(0, 1, 2) * L * 0.4, r, r * rng.uniform(0.5, 1), rng.uniform(0, 180)))
            else:                                            # a bright edge of a panel
                shapes.append((at, W * rng.uniform(0.5, 1.5), L * rng.uniform(0.1, 0.4), rng.uniform(-90, 90)))
            pts = np.concatenate([cv2.boxPoints(((float(c[0]), float(c[1])), (max(width, 1.0), max(length, 1.0)), float(a)))
                                  for c, length, width, a in shapes])
            lo, hi = pts.min(0), pts.max(0)
            if hi[0] < 0 or hi[1] < 0 or lo[0] > SIZE or lo[1] > SIZE:
                continue
            if any(not (hi[0] < b[0] or lo[0] > b[2] or hi[1] < b[1] or lo[1] > b[3]) for b in avoid):
                continue
            for c, length, width, a in shapes:
                # a bar: long side along the plate's up direction
                box = cv2.boxPoints(((float(c[0]) * 16, float(c[1]) * 16), (max(width, 1.0) * 16, max(length, 1.0) * 16), float(a)))
                if kind in ("dots", "glint"):
                    cv2.ellipse(mask, (int(c[0] * 16), int(c[1] * 16)), (int(max(length, 1) * 8), int(max(width, 1) * 8)), float(a), 0, 360, 1.0, -1, cv2.LINE_AA, 4)
                else:
                    cv2.fillConvexPoly(mask, box.round().astype(np.int32), 1.0, cv2.LINE_AA, 4)
            g = gain * log_uniform(rng, 0.4, 1.2) * (2.0 if kind in ("glint", "edge") else 1.0)
            add_light(canvas, mask, hue, g, max(0.6, 0.3 * L * 0.2))
            out.append(dict(kind=kind, box=[[round(float(lo[0]), 1), round(float(lo[1]), 1)], [round(float(hi[0]), 1), round(float(hi[1]), 1)]]))
            break
    return out


def add_clutter(canvas, robot, unit, centres, light, rng, others, bar=None, up=90.0):
    """Version 11 "clutter": grey things from white to black behind and around a robot, drawn before
    its plates so the plates sit on top. They reflect the room light (no glow). Copied from the false
    alarms on the development footage that no open-source detector shares (EXPERIMENTS.md, "Do the
    open-source detectors fire where ours do?"): the white edge of a dark panel, a grey bar on a dark
    chassis, a white box on the floor, grilles and striped metal, frames, shiny cylinders, a dark slit
    between two bright panels. "chips": small grey rectangles about the size of a light bar (the user).

    robot: the robot's box; unit: its largest plate width; centres: its plate centres (pixels);
    others: boxes of other robots, left alone; bar, up: length and direction (degrees) of its light
    bars. Returns {kind, box, robot} for each thing drawn."""
    light = np.float32(light) * np.ones(3, np.float32)
    W = max(float(unit), 6.0)
    B = max(float(bar), 3.0) if bar else 0.45 * W

    def shade(level):                                        # linear colour of a surface, lit by the room
        if level == "bright" and rng.random() < 0.2:         # lit by a spotlight: bright in any room
            return np.full(3, log_uniform(rng, 0.3, 1.0), np.float32)
        # grey covers the whole range from near black to light grey (the user: more grey to black)
        s = log_uniform(rng, *{"bright": (0.6, 4.0), "dark": (0.002, 0.03), "mid": (0.02, 0.6)}[level])
        return np.clip(s * light * np.exp(rng.normal(0, 0.05, 3)), 0, 1).astype(np.float32)

    def pick():
        return str(rng.choice(["bright", "dark", "mid"], p=[0.25, 0.3, 0.45]))

    def other(level):
        if level == "bright":
            return "dark"
        return "bright" if level == "mid" or rng.random() < 0.4 else "mid"

    def rect(x, y, a, b):                                    # a along the shape, b across
        return np.float32([[x - a / 2, y - b / 2], [x + a / 2, y - b / 2], [x + a / 2, y + b / 2], [x - a / 2, y + b / 2]])

    out = []
    for _ in range(int(rng.choice([1, 2, 3, 4, 6], p=[0.2, 0.25, 0.25, 0.15, 0.15])) * _shared.get("busy", 1)):
        kind = str(rng.choice(["panel", "bar", "stripes", "frame", "box", "cylinder", "gap", "chips"],
                              p=[0.14, 0.18, 0.15, 0.08, 0.08, 0.08, 0.06, 0.23]))
        k1 = pick()
        parts = []                                           # (outline in shape coordinates, linear colour)
        if kind == "panel":                                  # a flat panel, mostly with a bright or dark edge
            a, b = W * rng.uniform(0.3, 1.6), W * rng.uniform(0.2, 1.2)
            parts.append((rect(0, 0, a, b), shade(k1)))
            if rng.random() < 0.8:
                t = W * rng.uniform(0.03, 0.12)
                parts.append((rect(0, rng.choice([-1, 1]) * (b - t) / 2, a, t), shade(other(k1))))
        elif kind == "bar":                                  # a rail, rod or frame edge
            parts.append((rect(0, 0, W * rng.uniform(0.8, 5.0), W * log_uniform(rng, 0.03, 0.3)),
                          shade(k1 if rng.random() < 0.5 else "bright")))
        elif kind == "stripes":                              # a grille, vent or striped metal
            a, b, n = W * rng.uniform(0.5, 2.0), W * rng.uniform(0.3, 1.5), int(rng.integers(3, 11))
            parts.append((rect(0, 0, a, b), shade(k1)))
            c2, f = shade(other(k1)), rng.uniform(0.3, 0.6)
            parts += [(rect(-a / 2 + (i + 0.5) * a / n, 0, a / n * f, b), c2) for i in range(n)]
        elif kind == "frame":                                # the outline of a box, door or window
            a, b, t = W * rng.uniform(0.6, 2.5), W * rng.uniform(0.4, 1.8), W * log_uniform(rng, 0.03, 0.15)
            c1 = shade(k1)
            parts += [(rect(0, -b / 2, a, t), c1), (rect(0, b / 2, a, t), c1), (rect(-a / 2, 0, t, b), c1), (rect(a / 2, 0, t, b), c1)]
        elif kind == "box":                                  # a box seen from above at a slant
            a, b = W * rng.uniform(0.5, 2.0), W * rng.uniform(0.3, 1.2)
            d = np.float32([rng.choice([-1, 1]) * rng.uniform(0.1, 0.5), -rng.uniform(0.1, 0.4)]) * W
            f = rect(0, 0, a, b)
            side = [f[1], f[2], f[2] + d, f[1] + d] if d[0] > 0 else [f[0], f[3], f[3] + d, f[0] + d]
            parts += [(np.float32([f[0], f[1], f[1] + d, f[0] + d]), shade("bright" if rng.random() < 0.7 else k1)),
                      (np.float32(side), shade(pick())), (f, shade(k1))]
        elif kind == "cylinder":                             # a shiny tube or motor: shading across it
            L, T, n = W * rng.uniform(0.8, 4.0), W * rng.uniform(0.1, 0.5), 7
            base, spot = shade("bright" if rng.random() < 0.6 else "mid"), int(rng.integers(1, 6))
            for i in range(n):
                x = (i + 0.5) / n * 2 - 1
                gain = max(0.06, np.cos(x * np.pi / 2)) ** 1.5 * (2.5 if i == spot else 1.0)
                parts.append((rect(0, (i + 0.5) / n * T - T / 2, L, T / n * 1.05), np.clip(base * gain, 0, 1)))
        elif kind == "chips":                                # 1-4 small rectangles about a light bar in size
            for _ in range(int(rng.integers(1, 5))):
                parts.append((rect(*(rng.normal(0, 1, 2) * B), B * rng.uniform(0.6, 1.3), B * rng.uniform(0.12, 0.4)), shade(pick())))
        else:                                                # "gap": a dark slit between two bright panels
            a, b, g = W * rng.uniform(0.4, 1.5), W * rng.uniform(0.5, 2.0), W * log_uniform(rng, 0.03, 0.2)
            cb = shade("bright")
            parts += [(rect(0, 0, 2 * a + g, b), shade("dark")), (rect(-(a + g) / 2, 0, a, b), cb), (rect((a + g) / 2, 0, a, b), cb)]
        r = rng.random()
        angle = rng.normal(0, 10) if kind == "box" or r < 0.5 else 90 + rng.normal(0, 8) if r < 0.7 else rng.uniform(-90, 90)
        if kind == "chips" and rng.random() < 0.6:          # lined up with the light bars
            angle = up + rng.normal(0, 10)
        ca, sa = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        turn = np.float32([[ca, -sa], [sa, ca]])
        size = robot[2:] - robot[:2]
        for _ in range(12):
            if centres and rng.random() < 0.4:               # right behind a plate
                at = centres[int(rng.integers(len(centres)))] + rng.normal(0, 0.4 * W, 2)
            else:
                at = (robot[:2] + robot[2:]) / 2 + rng.uniform(-0.6, 0.6, 2) * size + rng.normal(0, W, 2)
            placed = [p @ turn.T + at for p, _ in parts]
            pts = np.concatenate(placed)
            lo, hi = pts.min(0), pts.max(0)
            if hi[0] < 0 or hi[1] < 0 or lo[0] > SIZE or lo[1] > SIZE:
                continue
            if any(not (hi[0] < t[0] or lo[0] > t[2] or hi[1] < t[1] or lo[1] > t[3]) for t in others):
                continue
            soft = log_uniform(rng, 0.4, 1.5) if rng.random() < 0.3 else 0.0      # out of focus
            ramp = 1.0                                       # light falling off across the thing
            if rng.random() < 0.6:
                d = rng.normal(0, 1, 2)
                ys, xs = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
                along = ((xs - at[0]) * d[0] + (ys - at[1]) * d[1]) / (np.linalg.norm(d) * max(float(np.ptp(pts, 0).max()), 1.0) / 2)
                ramp = np.clip(1 + rng.uniform(0.2, 0.7) * along, 0.15, 2.0)[..., None]
            for q, colour in zip(placed, (c for _, c in parts)):
                mask = np.zeros((SIZE, SIZE), np.float32)
                cv2.fillConvexPoly(mask, (q * 16).round().astype(np.int32), 1.0, cv2.LINE_AA, 4)
                if soft:
                    mask = cv2.GaussianBlur(mask, (0, 0), soft)
                canvas[:] = canvas * (1 - mask[..., None]) + (np.clip(colour * ramp, 0, 1) ** (1 / 2.2)) * mask[..., None]
            out.append(dict(kind=kind, box=[[round(float(lo[0]), 1), round(float(lo[1]), 1)], [round(float(hi[0]), 1), round(float(hi[1]), 1)]],
                            robot=[round(float(v), 1) for v in robot]))
            break
    return out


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


def other_icon(rgba, led, plate, text):
    """Remove the sticker from a plate render and write text in its place ("" = leave it empty)."""
    size = rgba.shape[0]
    face = np.zeros((size, size), np.uint8)
    cv2.fillPoly(face, [plate.round().astype(np.int32)], 255)
    where = (face > 0) & (rgba[..., 3] > 0) & (True if led is None else led == 0)
    if not where.any():
        return rgba
    img = rgba[..., :3].astype(np.float32)
    shade = img.max(2)
    low, high = np.percentile(shade[where], [40, 97])
    unit = float(np.linalg.norm(plate[1] - plate[0]))
    dark = (where & (shade <= low + 0.1 * (high - low))).astype(np.float32)          # the plate's own surface
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), max(2.0, 0.15 * unit))
    surface = smooth(img * dark[..., None]) / np.maximum(smooth(dark), 1e-4)[..., None]
    bright = cv2.dilate((where & (shade > low + 0.1 * (high - low))).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    img[bright & where] = surface[bright & where]
    if text:
        card = np.zeros((200, 200), np.uint8)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 5.5, 22)
        cv2.putText(card, text, ((200 - w) // 2, (200 + h) // 2), cv2.FONT_HERSHEY_SIMPLEX, 5.5, 255, 22, cv2.LINE_AA)
        tl, bl, br, tr = plate                               # a square in the middle of the plate
        wide = 0.5 * unit / max(float(np.linalg.norm(tr - tl)), 1.0)
        mix = lambda a, b, t: a + (b - a) * t
        low_x, high_x = max(0.5 - wide, 0.2), min(0.5 + wide, 0.8)
        spot = np.float32([mix(tl, tr, low_x), mix(bl, br, low_x), mix(bl, br, high_x), mix(tl, tr, high_x)])
        ink = cv2.warpPerspective(card, cv2.getPerspectiveTransform(np.float32([[0, 0], [0, 200], [200, 200], [200, 0]]), spot), (size, size))
        ink = (ink.astype(np.float32) / 255 * where)[..., None]
        img = img * (1 - ink) + high * ink
    out = rgba.copy()
    out[..., :3] = np.clip(img, 0, 255).round().astype(np.uint8)
    return out


def wear_sticker(rgba, led, plate, rng):
    """Scratches, dirt, chips, fading and glare on a plate render (uint8 BGRA, light bars left alone)."""
    size = rgba.shape[0]
    img = rgba[..., :3].astype(np.float32)
    face = np.zeros((size, size), np.uint8)
    cv2.fillPoly(face, [plate.round().astype(np.int32)], 255)
    where = (face > 0) & (rgba[..., 3] > 0) & (True if led is None else led == 0)
    if not where.any():
        return rgba
    unit = float(np.linalg.norm(plate[1] - plate[0]))        # plate height in pixels
    lo, hi = plate.min(0), plate.max(0)
    worn = img.copy()
    if rng.random() < 0.5:                                   # fading
        mean = worn[where].mean(0)
        worn = mean + (worn - mean) * rng.uniform(0.45, 1.0)
    if rng.random() < 0.6:                                   # dirt in soft patches
        n = int(rng.integers(3, 12))
        patches = cv2.resize(rng.random((n, n)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        strength = rng.uniform(0.2, 0.8)
        dust = np.float32([70, 90, 100]) * rng.uniform(0.3, 1.3)
        amount = np.clip(patches * 1.6 - 0.6, 0, 1)[..., None] * strength
        worn = worn * (1 - amount) + dust * amount
    for _ in range(int(rng.integers(0, 16))):                # scratches
        a = rng.uniform(lo, hi)
        step = unit * log_uniform(rng, 0.05, 0.7) * np.array([np.cos(t := rng.uniform(0, 2 * np.pi)), np.sin(t)])
        points = np.array([a, a + step / 2 + rng.normal(0, 0.02, 2) * unit, a + step])
        line = np.zeros((size, size), np.uint8)
        cv2.polylines(line, [(points * 16).round().astype(np.int32)], False, 255, max(1, int(unit * log_uniform(rng, 0.004, 0.02))), cv2.LINE_AA, 4)
        amount = line[..., None].astype(np.float32) / 255 * rng.uniform(0.3, 0.95)
        worn = worn * (1 - amount) + float(rng.choice([15, 110, 190])) * amount
    for _ in range(int(rng.integers(0, 5))):                 # chipped spots
        spot = rng.uniform(lo, hi) + rng.normal(0, 1, (6, 2)) * unit * log_uniform(rng, 0.01, 0.06)
        cv2.fillConvexPoly(worn, cv2.convexHull(spot.astype(np.float32)).round().astype(np.int32), [float(rng.choice([12, 60, 150]))] * 3)
    if rng.random() < 0.25:                                  # reflection of a lamp
        c, r = rng.uniform(lo, hi), unit * rng.uniform(0.1, 0.5)
        yy, xx = np.mgrid[:size, :size].astype(np.float32)
        c = c.tolist()
        worn = worn + (rng.uniform(40, 160) * np.exp(-((xx - c[0]) ** 2 + ((yy - c[1]) * rng.uniform(1, 4)) ** 2) / (2 * r * r)))[..., None]
    out = rgba.copy()
    out[..., :3][where] = np.clip(worn, 0, 255)[where].round().astype(np.uint8)
    return out


def add_cover(canvas, centre, unit, light, rng, photo, plate=None, bars=None):
    """Draw something in front of the picture: a cable, a part, a hand-like shape or a small mark.

    plate, bars: corners of the plate behind it. At least 75% of the plate and 65% of one
    light bar stay visible, otherwise another shape is tried."""
    photo = photo.astype(np.float32) / 255
    for _ in range(10):
        mask = np.zeros((SIZE, SIZE), np.float32)
        kind = rng.choice(["cable", "part", "hand", "mark"], p=[0.35, 0.25, 0.2, 0.2])
        away = rng.uniform(0, 2 * np.pi)
        side = np.array([np.cos(away), np.sin(away)])
        if kind == "cable":
            across = np.array([-side[1], side[0]])
            mid = centre + side * unit * rng.uniform(-0.4, 0.4)
            t = np.linspace(-1, 1, 24)[:, None]
            points = mid + across * t * unit * rng.uniform(0.7, 2.0) + side * (t ** 2 - 0.3) * unit * rng.uniform(-0.5, 0.5)
            cv2.polylines(mask, [(points * 16).round().astype(np.int32)], False, 1.0,
                          max(1, int(round(unit * log_uniform(rng, 0.02, 0.12)))), cv2.LINE_AA, 4)
        elif kind == "part":
            half = unit * rng.uniform(0.15, 0.8, 2)
            box = cv2.boxPoints(((0, 0), (float(2 * half[0]), float(2 * half[1])), float(rng.uniform(0, 90))))
            box = box + centre + side * unit * rng.uniform(0.3, 1.0)
            cv2.fillConvexPoly(mask, (box * 16).round().astype(np.int32), 1.0, cv2.LINE_AA, 4)
        elif kind == "hand":
            for finger in range(int(rng.integers(1, 5))):
                tip = centre + side * unit * rng.uniform(0.15, 0.6) + np.array([-side[1], side[0]]) * unit * 0.2 * (finger - 1.5)
                cv2.line(mask, tuple((tip * 16).astype(int).tolist()), tuple(((tip + side * unit) * 16).astype(int).tolist()), 1.0,
                         max(1, int(unit * rng.uniform(0.12, 0.2))), cv2.LINE_AA, 4)
        else:
            shape = rng.normal(0, 1, (int(rng.integers(3, 7)), 2)) * unit * log_uniform(rng, 0.04, 0.14)
            shape = shape + centre + rng.normal(0, 0.3, 2) * unit
            cv2.fillPoly(mask, [(shape * 16).round().astype(np.int32)], 1.0, cv2.LINE_AA, 4)
        if plate is not None:
            face = np.zeros((SIZE, SIZE), np.uint8)
            cv2.fillPoly(face, [np.int32(np.round(plate))], 1)
            hidden = float((mask * face).sum() / max(face.sum(), 1))
            along = [np.linspace(a, b, 12).round().astype(int).clip(0, SIZE - 1) for a, b in ((bars[0], bars[1]), (bars[3], bars[2]))]
            if not 0.01 < hidden < 0.25 or min(mask[p[:, 1], p[:, 0]].mean() for p in along) > 0.35:
                continue
        break
    else:
        return
    if kind == "hand":
        skin = np.float32([0.25, 0.4, 0.75]) * log_uniform(rng, 0.25, 1.0)
        look = (skin if rng.random() < 0.7 else np.float32([0.05] * 3)) * (0.6 + 0.8 * photo.mean(2, keepdims=True))
    elif kind == "part" and rng.random() < 0.6:
        look = photo ** 2.2
    else:                                                    # plain colour: mostly black, some white or bright
        look = np.float32(rng.choice([0.02, 0.1, 0.8], p=[0.6, 0.2, 0.2]) * rng.uniform(0.5, 1.2, 3)) * np.ones_like(photo)
    look = np.clip(look * np.float32(light) * log_uniform(rng, 0.7, 1.4), 0, 1) ** (1 / 2.2)
    canvas[:] = canvas * (1 - mask[..., None]) + look * mask[..., None]


def place_plate(canvas, entry, raw_dir, exposure, rng, taken, light=None, features=(), beside=None, bars_look=None):
    """Paste one plate onto canvas (float BGR 0-1, edited in place). Returns its label or None.

    light: BGR light on the plate; None = the camera exposure alone.
    beside: label of a plate on the same robot, to put this one next to.
    bars_look: "low" = low camera exposure, coloured bars with a thin glow; "over" = bars far
    brighter than the camera can record; None = any."""
    src = raw_dir / entry["file"]
    rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    mask_path = src.with_name(src.stem + "_led.png")
    led = read_led_mask(mask_path) if mask_path.exists() else None
    bars = np.array(entry["lightbar_tl_bl_br_tr"], np.float32)
    plate = np.array(entry["plate_tl_bl_br_tr"], np.float32)
    bar_len = float((np.linalg.norm(bars[1] - bars[0]) + np.linalg.norm(bars[2] - bars[3])) / 2)
    look = random_look(rng, exposure=exposure)
    if bars_look == "low":
        look.update(led_gain=log_uniform(rng, 2, 8), bloom=float(rng.uniform(0.03, 0.06)), hot=float(rng.uniform(0.3, 1.5)),
                    tail=float(rng.uniform(0, 0.04)), scatter=float(rng.uniform(0.2, 0.45)))
    if bars_look == "over":
        look.update(led_gain=log_uniform(rng, *OVER_GAIN[("colourglow" in features)]), bloom=float(rng.uniform(0.05, 0.14)), hot=0.0,
                    tail=float(rng.uniform(0.05, 0.2)), scatter=float(rng.uniform(0.4, 0.75)))
    if "worn" in features and rng.random() < 0.6:
        rgba = wear_sticker(rgba, led, plate, rng)
    if light is not None:
        look["exposure"] = light * log_uniform(rng, 0.7, 1.4)
        if "dark" in features and (entry["color"] == "off" or abs(entry["yaw"]) > 60):
            # Without two lit bars the sticker must be visible, or the label has nothing to show for it.
            enough = 0.2 if bars_look == "over" else 0.06
            look["exposure"] = look["exposure"] * max(1.0, enough / float(np.mean(look["exposure"])))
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
        while not MIN_LEGIBLE_PX <= seen <= MAX_PLATE_PX / (front_gap / gap if "mount" in features else 1):
            seen = float(np.exp(rng.normal(np.log(30), 0.8)))
        target = seen * front_gap / gap
        if beside:
            target = beside["front_px"] * (rng.uniform(0.95, 1.05) if "mount" in features else rng.uniform(0.85, 1.15))
            if target * gap / front_gap < MIN_LEGIBLE_PX:
                return None                                  # turned too far to read: leave it out
    elif "legible" in features:
        target = max(target, MIN_LEGIBLE_PX * front_gap / gap)
    scale = target / front_gap
    mounted = "camera" in entry
    roll = float(rng.normal(0, 6))
    if "mount" in features:
        roll = float(rng.normal(0, 1.5 if mounted else 10))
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
            if mounted:                                      # both on a circle round the robot's centre
                radius = rng.uniform(1.0, 1.7) if entry["size"] == "large" else rng.uniform(1.6, 2.8)
                turn = np.sin(np.radians(entry["yaw"])) - np.sin(np.radians(beside["yaw"]))
                step = target * np.array([radius * turn, rng.normal(0, 0.08)])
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

    if "cover" in features and rng.random() < 0.1:
        corners = move(plate, off)
        add_cover(canvas, corners.mean(0), float(np.linalg.norm(corners[1] - corners[0])), light if light is not None else exposure,
                  rng, random_background(_shared["backgrounds"], rng), corners, move(bars, off))
    return dict(type=entry["plate"], color=entry["color"], yaw=entry["yaw"], pitch=entry["pitch"], front_px=round(target, 1),
                gap_px=round(float(np.linalg.norm(move(bars, off)[[0, 1]].mean(0) - move(bars, off)[[2, 3]].mean(0))), 1),
                lightbar_tl_bl_br_tr=move(bars, off).round(2).tolist(),
                plate_tl_bl_br_tr=move(plate, off).round(2).tolist(),
                **({"camera": entry["camera"]} if mounted else {}),
                look={k: np.round(v, 3).tolist() for k, v in look.items()})


RENDER_PX_PER_M = 640 * 200 / 36 / 1.7                    # scale of the plate renders (tools/render_plates.py)
FAINT_LABEL_YAW = 60                                       # in the dark, both bars must be clearly visible
LABEL_YAW = 80                                             # turned further than this, the sticker cannot be read


def draw_robot(rng):
    """Layout of one robot's four plates, in metres, within the robot manual's rules.

    Returns a list of (yaw offset, distance from the centre, sideways offset, height)."""
    along, across = rng.uniform(0.19, 0.32, 2)               # front/back and left/right plates
    step = rng.uniform(0, 0.08) * rng.choice([-1, 1]) if rng.random() < 0.7 else 0.0
    heights = np.array([0, step, 0, step]) + rng.uniform(-0.01, 0.01, 4) * (rng.random() < 0.5)
    if rng.random() < 0.15:                                  # four different heights
        heights = rng.uniform(0, 0.1, 4)
    heights = heights - heights.mean()
    assert np.ptp(heights) <= 0.1 + 1e-9                     # S153: lower edges at most 100 mm apart
    side = rng.normal(0, 0.01, 4).clip(-0.05, 0.05)          # S150: at most 50 mm off centre
    return [(90 * k, (along, across)[k % 2], float(side[k]), float(heights[k])) for k in range(4)]


def robot_lights(rng, features, color, heading, tilt, layout, to_camera, to_image):
    """Version 9: the referee-system lights of one robot, drawn without a label.

    Where they go comes from the 2027 Robot Specification Manual (3.5 light indicator: level, anywhere
    on the robot; 3.8 / S146 RFID: under the chassis, inside the armor rectangle), the FI02 guide (a
    light strip on each edge), teams' robots (light bar on top of a plate's frame or on top of the
    robot) and development footage (the RFID strip just above the floor under a plate, lighting the
    floor). Ranges are wider than what was seen. Heights are metres from the plates' centre height.
    Returns dicts: entry (render), at/zoom (image point of its origin, pixels per metre there), depth,
    bgr (light colour, None = unlit) and, for some RFID modules, floor (image point below it)."""
    out = []

    def colour(yellow):
        team = color
        if color == "off" and "teamlights" in features:     # version 11: unlit robot, modules off
            return None
        if color == "off":                                   # unlit robot: its modules mostly off too
            kind = rng.choice(["off", "yellow", "team"], p=[0.6, 0.25, 0.15])
            team = str(rng.choice(["red", "blue"]))
        elif "teamlights" in features:                     # version 11: always the team colour
            kind = "team"
        else:
            kind = rng.choice(["team", "yellow", "off"], p=[0.95 - yellow, yellow, 0.05])
        if kind == "off":
            return None
        if kind == "yellow":                                 # starting up or offline
            return [log_uniform(rng, 0.02, 0.15), log_uniform(rng, 0.45, 0.8), 1.0]
        return random_led_bgr(team, rng)

    def add(module, face, direction, radius, side, height, yellow):
        yaw = int(round(((face + 180) % 360 - 180) / 10)) * 10
        yaw = (yaw + 180) % 360 - 180 if module == "lightbar" else yaw % 180      # the others look alike from behind
        entry = _shared["lights"].get((module, yaw, tilt))
        if entry is None:
            return None
        p = to_camera(direction, radius, side, height)
        at, zoom = to_image(p)
        out.append(dict(entry=entry, at=at, zoom=zoom, depth=p[1], bgr=colour(yellow)))
        return out[-1]

    if "lightbar" in features and rng.random() < 0.75:
        spot = rng.choice(3, p=[0.55, 0.30, 0.15])
        if spot == 0:                                        # on top of one plate's frame, facing the same way
            turn, r, sd, h = layout[int(rng.integers(4))]
            add("lightbar", heading + turn, heading + turn, r - rng.uniform(0, 0.05), sd + rng.uniform(-0.03, 0.03),
                h + rng.uniform(0.065, 0.16), 0.10)
        elif spot == 1:                                      # on top of the robot
            add("lightbar", heading + 90 * int(rng.integers(4)) + rng.normal(0, 5), rng.uniform(0, 360),
                rng.uniform(0, 0.12), 0.0, rng.uniform(0.15, 0.45), 0.10)
        else:                                                # on the body, between two plates
            turn = 45 + 90 * int(rng.integers(4))
            add("lightbar", heading + turn, heading + turn, rng.uniform(0.15, 0.25), 0.0, rng.uniform(0.0, 0.15), 0.10)
    if "rfid" in features and rng.random() < 0.6:
        turn, r, sd, h = layout[int(rng.integers(4))]
        radius, low = r * rng.uniform(0.3, 1.0), h - rng.uniform(0.08, 0.18)
        m = add("rfid", heading + turn, heading + turn, radius, sd, low, 0.05)
        if m and m["bgr"] is not None and rng.random() < 0.7:
            m["floor"] = to_image(to_camera(heading + turn, radius, sd, low - rng.uniform(0.02, 0.06)))
    if "muzzle" in features and rng.random() < 0.25:
        d = heading + rng.uniform(-60, 60)                   # the gimbal turns on its own
        add("muzzle", d, d, rng.uniform(0.15, 0.3), 0.0, rng.uniform(0.2, 0.4), 0.0)
    return out


def add_floor_glow(canvas, m, centre, tilt, gain, rng):
    """A soft patch of the RFID module's light on the floor below it."""
    (pt, zoom), bgr = m["floor"], m["bgr"]
    a = rng.uniform(0.08, 0.25) * zoom                       # half width, pixels
    if a < 2:
        return
    b = max(1.0, a * max(0.12, np.sin(np.radians(tilt + 6))))
    mask = np.zeros(canvas.shape[:2], np.float32)
    cv2.ellipse(mask, (int(pt[0] + centre[0]), int(pt[1] + centre[1] + 0.5 * b)), (int(a), int(b)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.5 * b))
    add_light(canvas, mask, bgr, min(1.5, gain * log_uniform(rng, 0.02, 0.15)), max(1.0, 0.6 * a))


def draw_module(canvas, m, look, centre, c, sn, rng):
    """Draw one referee-system module (render + its light mask) where robot_lights put it."""
    e = m["entry"]
    src = Path(e["file"])
    rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if "teamlights" in _shared.get("features", ()) and e.get("module") == "lightbar":     # dark housing
        led0 = read_led_mask(src.with_name(src.stem + "_led.png")).astype(np.float32)[..., None] / 255
        rgba = rgba.copy()
        rgba[..., :3] = (rgba[..., :3] * (led0 + (1 - led0) * 0.18)).astype(np.uint8)
    kw = {k: v for k, v in look.items() if k != "led_bgr"}
    if m["bgr"] is None:
        out = camera_look(rgba, None, "off", **kw)
    else:
        kw["led_gain"] = kw["led_gain"] * log_uniform(rng, 0.5, 1.5)
        led = read_led_mask(src.with_name(src.stem + "_led.png"))
        out = camera_look(rgba, led, "red", bar_len=0.055 * e["px_per_m"], led_bgr=m["bgr"], **kw)
    out = out.astype(np.float32) / 255
    premult = np.dstack([out[..., :3] * out[..., 3:], out[..., 3]])
    size, scale = premult.shape[0], m["zoom"] / e["px_per_m"]          # image pixels per render pixel
    small = max(4, int(round(size * scale)))
    if small < size:
        premult = cv2.resize(premult, (small, small), interpolation=cv2.INTER_AREA)
    f = premult.shape[0] / size
    k, origin = scale / f, np.float64(e["origin_px"]) * f
    mtx = np.float64([[k * c, k * sn, 0], [-k * sn, k * c, 0]])
    mtx[:, 2] = m["at"] + centre - 0.5 - mtx[:, :2] @ (origin - 0.5)
    layer = cv2.warpAffine(premult, mtx, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
    canvas[:] = layer[..., :3] + canvas * (1 - layer[..., 3:])


def place_robot(canvas, kind, color, exposure, rng, taken, light=None, features=(), bars_look=None):
    """Draw the four plates of one robot onto canvas. Returns (labels, plates drawn without a label).

    The whole robot has one heading, one tilt towards the camera and one roll, so all plates
    turn together. Plates facing away (more than 105 degrees) are behind the robot: not drawn."""
    views = _shared["mounted"]
    heading = int(rng.integers(-9, 9)) * 5                   # yaw of the plate that faces us most
    tilts = sorted({k[3] for k in views})
    steep = STEEP_SHARE if "steep" in features else {}
    share = np.array([CAMERA_SHARE.get(t, steep.get(t, 0.05)) for t in tilts])
    tilt = int(rng.choice(tilts, p=share / share.sum()))
    roll = float(rng.normal(0, 1.5 if rng.random() < 0.85 else 10))
    layout = draw_robot(rng)

    # Camera: the main plate gets its size, the others follow from where they are.
    main = views[kind, color, heading, tilt]
    bars = np.float32(main["lightbar_tl_bl_br_tr"])
    gap = float(np.linalg.norm((bars[0] + bars[1]) / 2 - (bars[2] + bars[3]) / 2))
    seen = 0.0
    while not MIN_LEGIBLE_PX <= seen <= MAX_PLATE_PX * np.cos(np.radians(heading)):
        seen = float(np.exp(rng.normal(np.log(30), 0.8)))
    icon = None                                              # None = the real sticker
    if "icons" in features and seen >= 14 and rng.random() < 0.15:
        icon = "" if rng.random() < 0.65 else str(rng.choice(list("245679AEFHKNPTXZ")))
    per_metre = seen / gap * RENDER_PX_PER_M
    focal = max(rng.uniform(350, 900), 0.8 * per_metre)      # pixels

    def to_camera(yaw, radius, side, height):
        a, t = np.radians(yaw), np.radians(tilt)
        x = radius * np.sin(a) + side * np.cos(a)
        y = -radius * np.cos(a) + side * np.sin(a)
        return np.array([x, y * np.cos(t) - height * np.sin(t), y * np.sin(t) + height * np.cos(t)])

    spots = [((heading + turn + 180) % 360 - 180, to_camera(heading + turn, r, sd, h)) for turn, r, sd, h in layout]
    distance = focal / per_metre - spots[0][1][1]            # camera to robot centre
    c, sn = np.cos(np.radians(roll)), np.sin(np.radians(roll))

    def to_image(p):
        zoom = focal / (distance + p[1])
        u, v = p[0] * zoom, -p[2] * zoom
        return np.array([u * c + v * sn, -u * sn + v * c]), zoom

    look = random_look(rng, exposure=exposure)
    if bars_look == "low":
        look.update(led_gain=log_uniform(rng, 2, 8), bloom=float(rng.uniform(0.03, 0.06)), hot=float(rng.uniform(0.3, 1.5)),
                    tail=float(rng.uniform(0, 0.04)), scatter=float(rng.uniform(0.2, 0.45)))
    if bars_look == "over":
        look.update(led_gain=log_uniform(rng, *OVER_GAIN[("colourglow" in features)]), bloom=float(rng.uniform(0.05, 0.14)), hot=0.0,
                    tail=float(rng.uniform(0.05, 0.2)), scatter=float(rng.uniform(0.4, 0.75)))
    if light is not None:
        look["exposure"] = light * log_uniform(rng, 0.7, 1.4)
        look["led_bgr"] = random_led_bgr(color, rng)
        # The sticker must be visible: it is all an unlit plate has, and tells a one-bar plate from a lamp.
        enough = 0.2 if bars_look == "over" else (0.2 if "readable" in features else 0.12) if color == "off" else 0.06
        if bars_look != "faint":
            look["exposure"] = look["exposure"] * max(1.0, enough / float(np.mean(look["exposure"])))
    if bars_look == "faint":                                 # plain bars with a hard edge, no light around them
        look.update(led_gain=log_uniform(rng, 0.25, 2.0), bloom=0.03, hot=float(rng.uniform(0, 0.8)), tail=0.0, scatter=0.0)

    plates = []
    for yaw, p in spots:
        if abs(yaw) > 105:
            continue
        entry = views[kind, color, yaw, tilt]
        at, zoom = to_image(p)
        scale = zoom / RENDER_PX_PER_M
        turn = cv2.getRotationMatrix2D((320, 320), roll, 1.0)
        turn[:, 2] -= 320
        corners = {k: (np.hstack([np.float32(entry[k]), np.ones((4, 1), np.float32)]) @ turn.T) * scale + at
                   for k in ("lightbar_tl_bl_br_tr", "plate_tl_bl_br_tr")}
        plates.append(dict(entry=entry, yaw=yaw, depth=p[1], at=at, scale=scale, corners=corners))
    every = np.concatenate([q["corners"]["plate_tl_bl_br_tr"] for q in plates])
    lo, hi = every.min(0), every.max(0)
    for _ in range(30):
        centre = rng.uniform(0.08 * SIZE, 0.92 * SIZE, 2) - plates[0]["at"]
        box = np.r_[lo + centre, hi + centre]
        if all(box[0] > t[2] or box[2] < t[0] or box[1] > t[3] or box[3] < t[1] for t in taken):
            break
    else:
        return [], []
    taken.append(box)

    lights = robot_lights(rng, features, color, heading, tilt, layout, to_camera, to_image) if "lights" in _shared else []
    for m in lights:
        if "floor" in m:
            add_floor_glow(canvas, m, centre, tilt, look["led_gain"], rng)
    if "clutter" in features and rng.random() < 0.75:      # version 11: grey things behind the plates
        faces = [q["corners"]["plate_tl_bl_br_tr"] for q in plates]
        unit = max(float(np.linalg.norm(f[3] - f[0])) for f in faces)
        lb = max((q["corners"]["lightbar_tl_bl_br_tr"] for q in plates), key=lambda b: float(np.linalg.norm(b[1] - b[0])))
        along = lb[1] - lb[0]                                # left bar, top to bottom
        _shared.setdefault("clutter_log", []).extend(
            add_clutter(canvas, box, unit, [f.mean(0) + centre for f in faces],
                        light if light is not None else exposure, rng, taken[:-1],
                        bar=float(np.linalg.norm(along)), up=float(np.degrees(np.arctan2(along[1], along[0])))))

    labels, others = [], []
    for q in sorted(plates + lights, key=lambda q: -q["depth"]):      # far things first
        if "bgr" in q:                                       # a referee-system module, not a plate
            draw_module(canvas, q, look, centre, c, sn, rng)
            continue
        src = Path(q["entry"]["file"])
        rgba = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
        mask = src.with_name(src.stem + "_led.png")
        led = read_led_mask(mask) if mask.exists() else None
        raw = np.float32(q["entry"]["lightbar_tl_bl_br_tr"])
        if icon is not None:
            rgba = other_icon(rgba, led, np.float32(q["entry"]["plate_tl_bl_br_tr"]), icon)
        if "worn" in features and rng.random() < 0.6 and abs(q["yaw"]) <= LABEL_YAW:
            rgba = wear_sticker(rgba, led, np.float32(q["entry"]["plate_tl_bl_br_tr"]), rng)
        bar_len = float((np.linalg.norm(raw[1] - raw[0]) + np.linalg.norm(raw[2] - raw[3])) / 2)
        out = camera_look(rgba, led, color, bar_len=bar_len, **look).astype(np.float32) / 255
        premult = np.dstack([out[..., :3] * out[..., 3:], out[..., 3]])
        # Shrink first (no flicker of thin bars), then turn and move in one step.
        small = max(4, int(round(640 * q["scale"])))
        if small < 640:
            premult = cv2.resize(premult, (small, small), interpolation=cv2.INTER_AREA)
        k = q["scale"] * 640 / premult.shape[0]
        half = premult.shape[0] / 2
        m = np.float64([[k * c, k * sn, 0], [-k * sn, k * c, 0]])
        m[:, 2] = q["at"] + centre - m[:, :2] @ [half - 0.5, half - 0.5] - 0.5
        layer = cv2.warpAffine(premult, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        canvas[:] = layer[..., :3] + canvas * (1 - layer[..., 3:])
        bars = q["corners"]["lightbar_tl_bl_br_tr"] + centre
        width = float(np.linalg.norm((bars[0] + bars[1]) / 2 - (bars[2] + bars[3]) / 2))
        mid = bars.mean(0)
        rec = dict(type=kind, color=color, yaw=int(q["yaw"]), pitch=-15, camera=tilt, roll=round(roll, 1),
                   gap_px=round(width, 1), lightbar_tl_bl_br_tr=bars.round(2).tolist(),
                   plate_tl_bl_br_tr=(q["corners"]["plate_tl_bl_br_tr"] + centre).round(2).tolist())
        inside = 0.02 * SIZE < mid.min() and mid.max() < 0.98 * SIZE
        if icon is not None:
            rec["type"] = "other"
        (labels if icon is None and abs(q["yaw"]) <= (FAINT_LABEL_YAW if bars_look == "faint" else LABEL_YAW) and width >= 5 and inside else others).append(rec)
    for rec in labels:
        if "cover" in features and rng.random() < 0.1:
            face = np.array(rec["plate_tl_bl_br_tr"])
            add_cover(canvas, face.mean(0), float(np.linalg.norm(face[1] - face[0])), light if light is not None else exposure,
                      rng, random_background(_shared["backgrounds"], rng), face, np.array(rec["lightbar_tl_bl_br_tr"]))
    if "near" in features and labels + others and rng.random() < 0.7:
        _shared.setdefault("near_log", []).extend(add_near(canvas, labels + others, color, look, rng))
    return labels, others


def add_balls(canvas, light, rng):
    """Projectiles lying around, without a label. Two side by side look like a small plate's light bars."""
    yellow, white = np.float32([0.25, 0.9, 0.75]), np.float32([0.85, 0.9, 0.9])
    paint = yellow if rng.random() < 0.7 else white
    glow = log_uniform(rng, 0.8, 5.0)                        # they are brighter than the floor
    base = log_uniform(rng, 1.0, 6.0)                        # radius in pixels
    spots = []
    for _ in range(int(rng.integers(1, 9))):
        at = rng.uniform(0, SIZE, 2)
        spots.append(at)
        for _ in range(int(rng.choice([0, 1, 2, 4], p=[0.4, 0.35, 0.15, 0.1]))):      # neighbours, mostly sideways
            spots.append(at + base * np.array([rng.choice([-1, 1]) * rng.uniform(2, 12), rng.normal(0, 1.5)]))
    for x, y in spots:
        r = base * rng.uniform(0.8, 1.25)
        x0, y0, x1, y1 = int(x - r - 2), int(y - r - 2), int(x + r + 3), int(y + r + 3)
        if x0 < 0 or y0 < 0 or x1 > SIZE or y1 > SIZE:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
        cover = np.clip(r + 0.5 - dist, 0, 1)[..., None]
        shade = np.clip(1 - 0.6 * ((yy - y + r) / (2 * r)), 0.2, 1)[..., None]               # lit from above
        ball = np.clip(paint * np.float32(light) * glow * shade, 0, 1) ** (1 / 2.2)
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - cover) + ball * cover


def motion_blur(img, length, angle):
    """Smear the frame along a line of the given length (px) and angle (degrees)."""
    n = int(np.ceil(length)) // 2 * 2 + 3
    k = np.zeros((n, n), np.float32)
    d = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * length / 2
    a, b = ((n // 2 - d) * 16).round().astype(int), ((n // 2 + d) * 16).round().astype(int)
    cv2.line(k, tuple(a.tolist()), tuple(b.tolist()), 1.0, 1, cv2.LINE_AA, 4)
    return cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)


def camera_noise(img, rng, features=(), still=False):
    """Whole-frame lens blur and sensor noise. img: float BGR 0-1. still: no motion blur."""
    sigma = float(rng.uniform(0, 1.0))
    if "blur" in features:
        sigma *= 1.5
        if rng.random() < 0.35:
            length, angle = log_uniform(rng, 2, 14), rng.uniform(0, 180)
            if not still:
                img = np.clip(motion_blur(img ** 2.2, length, angle), 0, 1) ** (1 / 2.2)
    if sigma > 0.25:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    noise = float(rng.uniform(0, 0.006 if "black" in features else 0.02))
    return np.clip(img + rng.normal(0, noise, img.shape).astype(np.float32), 0, 1)


def plate_contrast(grey, quad):
    """95th minus 5th percentile of the grey levels inside the label quad (0-255)."""
    m = np.zeros_like(grey)
    cv2.fillConvexPoly(m, np.array(quad, np.float32).round().astype(np.int32), 1)
    v = grey[m > 0]
    return float(np.percentile(v, 95) - np.percentile(v, 5)) if len(v) >= 8 else 0.0


def write_label_file(path, plates):
    """One line per plate, in pixels: color type x_tl y_tl x_bl y_bl x_br y_br x_tr y_tr."""
    lines = []
    for p in plates:
        pts = np.array(p["lightbar_tl_bl_br_tr"]).ravel()
        lines.append(f"{COLORS.index(p['color'])} {TYPES.index(p['type'])} " + " ".join(f"{v:.2f}" for v in pts))
    Path(path).write_text("\n".join(lines))


_shared = {}


def load_views(folder):
    """Renders made with a camera tilt: (plate, colour, yaw, tilt) -> label entry."""
    return {(e["plate"], e["color"], e["yaw"], e["camera"]): dict(e, file=str(folder / e["file"]))
            for e in json.loads((folder / "labels.json").read_text())}


def _init_worker(seed, raw_dir, bg_roots, out, features=(), bg_split="all"):
    cv2.setNumThreads(1)
    raw_dir = Path(raw_dir)
    _shared.update(seed=seed, raw_dir=raw_dir, out=Path(out),
                   entries=json.loads((raw_dir / "labels.json").read_text()),
                   features=features, backgrounds=split_backgrounds(list_backgrounds(*bg_roots), bg_split))
    if "mount" in features:
        folder = (raw_dir.parent / "renders_mounted").resolve()
        _shared["mounted"] = load_views(folder)
    if "robot" in features:                                  # plus plates seen from the side, and ramps
        folders = ("renders_mounted", "renders_robot_extra") + (("renders_steep",) if "steep" in features else ())
        _shared["mounted"] = {k: v for name in folders for k, v in load_views((raw_dir.parent / name).resolve()).items()}
    if any(f in features for f in MODULES):                  # version 9: referee-system lights
        folder = (raw_dir.parent / LIGHTS_DIR).resolve()
        _shared["lights"] = {(e["module"], e["yaw"], e["camera"]): dict(e, file=str(folder / e["file"]))
                             for e in json.loads((folder / "labels.json").read_text())}


def mounted_view(entry, beside, rng, max_yaw=75):
    """Swap a drawn plate for a view the robot manual allows (or keep its free angle, 15%).

    Returns (entry, beside). Plates of one robot have the same number and face 90 degrees apart."""
    views = _shared["mounted"]
    if beside and beside.get("camera") is not None and abs(beside["yaw"]) >= 90 - max_yaw:
        yaw = beside["yaw"] - 90 if beside["yaw"] > 0 else beside["yaw"] + 90
        return views[beside["type"], beside["color"], yaw, beside["camera"]], beside
    if rng.random() < 0.15:
        return entry, None
    yaw = int(rng.integers(-max_yaw // 5, max_yaw // 5 + 1)) * 5
    camera = int(rng.choice(list(CAMERA_SHARE), p=list(CAMERA_SHARE.values())))
    return views[entry["plate"], entry["color"], yaw, camera], None


def make_image(i):
    """Build and save image number i. Its random numbers depend only on (seed, i)."""
    rng = np.random.default_rng([_shared["seed"], i])
    entries, out = _shared["entries"], _shared["out"]
    features = _shared["features"]
    plate_light = None
    if "light" in features:
        camera = ("low" if rng.random() < (0.5 if "balance" in features else 0.7) else "high") if "dark" in features else None
        exposure, plate_light, bg_light = scene_light(rng, camera)
    else:
        camera = None
        bg_light = exposure = float(np.exp(rng.uniform(np.log(0.15), np.log(1.0))))
    # One camera exposure sets both the scene and the bars: only a high one makes the bars clip.
    bars_look = camera if camera == "low" else None
    if "overexposed" in features and camera != "low" and rng.random() < 0.8:
        bars_look = "over"
        if rng.random() < 0.15:                              # dim room
            bg_light = bg_light * 0.1
            plate_light = None if plate_light is None else plate_light * 0.1
    _shared["no_glow"] = "faint" in features
    _shared["busy"] = 5 if "x5" in features else 1          # trial: 5 times the clutter (lights stay as they were)
    if "faint" in features:
        bars_look, bg_light, plate_light = "faint", bg_light / np.mean(bg_light), plate_light / np.mean(plate_light)
        black = "black" in features
        level = log_uniform(rng, *((0.0015, 0.005) if black else (0.004, 0.04)))
        plate_light, bg_light = plate_light * level, bg_light * level * log_uniform(rng, *((0.02, 0.5) if black else (0.2, 2.0)))
    _shared["near_log"], _shared["clutter_log"] = [], []
    canvas = expose(random_background(_shared["backgrounds"], rng), np.float32(bg_light))
    if "distractors" in features:
        add_distractors(canvas, rng)
    if "lookalikes" in features:
        add_lookalikes(canvas, rng)
    if "lamps" in features and rng.random() < 0.3:
        add_lamp_rows(canvas, rng)
    if "balls" in features and rng.random() < 0.4:
        add_balls(canvas, plate_light if plate_light is not None else exposure, rng)
    count = int(rng.choice([0, 1, 2, 3], p=[0.10, 0.35, 0.40, 0.15] if "pairs" in features else [0.05, 0.55, 0.28, 0.12]))
    plates, taken, unlabelled = [], [], []
    if "empty" in features:
        count = 0
    elif "robot" in features:
        for _ in range(int(rng.choice([0, 1, 2, 3], p=[0.10, 0.50, 0.30, 0.10]))):
            color = str(rng.choice(COLORS, p=[0.5, 0.5, 0] if "faint" in features else [0.45, 0.45, 0.1] if "unlit10" in features
                                   else [0.35, 0.35, 0.3] if "unlit30" in features
                                   else [0.4, 0.4, 0.2] if "balance" in features else [0.45, 0.45, 0.1]))
            seen, side = place_robot(canvas, str(rng.choice(TYPES)), color, exposure, rng, taken, plate_light, features, bars_look)
            plates += seen
            unlabelled += side
        # Version 9: a few plates on their own again (about 10% of plates), upright as mounted.
        count = int("loose" in features and rng.random() < 0.25)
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
        if "mount" in features:
            entry, beside = mounted_view(entry, beside, rng)
        elif "loose" in features:                            # never at a free angle (lying down, held)
            yaw = int(rng.integers(-15, 16)) * 5
            camera = int(rng.choice(list(CAMERA_SHARE), p=list(CAMERA_SHARE.values())))
            entry = _shared["mounted"][entry["plate"], entry["color"], yaw, camera]
        label = place_plate(canvas, entry, _shared["raw_dir"], exposure, rng, taken, plate_light, features, beside, bars_look)
        if label:
            plates.append(label)
    if "cover" in features and rng.random() < 0.1:           # the same shapes where there is no plate
        for _ in range(int(rng.integers(1, 4))):
            spot, unit = rng.uniform(0, SIZE, 2), log_uniform(rng, 10, 120)
            if all(np.abs(spot - ((t[:2] + t[2:]) / 2)).max() > 2.2 * unit + np.ptp(t.reshape(2, 2), 0).max() / 2 for t in taken):
                add_cover(canvas, spot, unit, plate_light if plate_light is not None else exposure, rng,
                          random_background(_shared["backgrounds"], rng))
    still = "shutter" in features and (camera == "low" or "faint" in features)
    img = (camera_noise(canvas, rng, features, still) * 255).round().astype(np.uint8)
    if "readable" in features:                               # version 10: a dark smudge is not an unlit plate
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        keep = []
        for pl in plates:
            if pl["color"] == "off" and plate_contrast(grey, pl["lightbar_tl_bl_br_tr"]) < READABLE_CONTRAST:
                unlabelled.append(dict(pl, unreadable=True))
            else:
                keep.append(pl)
        plates = keep
    name = f"{i:06d}"
    cv2.imwrite(str(out / "images" / f"{name}.jpg"), img,
                [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])
    write_label_file(out / "labels" / f"{name}.txt", plates)
    return dict(file=f"images/{name}.jpg", exposure=round(exposure, 3), plates=plates,
                **({"unlabelled": unlabelled} if unlabelled else {}),
                **({"near": _shared["near_log"]} if _shared.get("near_log") else {}),
                **({"clutter": _shared["clutter_log"]} if _shared.get("clutter_log") else {}))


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
    p.add_argument("--features", nargs="*", default=FEATURES, choices=FEATURES + EXTRA_FEATURES + ["none", "v5", "v6", "v9", "v10", "v11"])
    p.add_argument("--relabel", action="store_true", help="only rewrite the label files of --out")
    args = p.parse_args()
    if "v5" in args.features:
        args.features = VERSION_5
    if "v11" in args.features:                              # version 10 + near teamlights colourglow
        args.features = VERSION_11 + [f for f in ("faint", "black", "empty", "x5") if f in args.features]
    elif "v10" in args.features:                            # version 9 - unlit30 + unlit10 readable
        args.features = VERSION_10 + [f for f in ("faint", "black", "empty") if f in args.features]
    elif "v9" in args.features:                               # version 8's set (v6 shutter lamps icons) + version 9
        args.features = VERSION_9 + [f for f in ("faint", "black", "empty") if f in args.features]
    elif "v6" in args.features:
        args.features = VERSION_6 + [f for f in ("faint", "black", "shutter", "lamps", "empty", "icons") if f in args.features]
    if args.relabel:
        relabel(args.out)
        print("relabelled", args.out)
        return
    records = generate(args.out, args.n, args.seed, args.raw, args.backgrounds, args.workers,
                       [f for f in args.features if f != "none"], args.bg_split)
    gaps = [pl["gap_px"] for r in records for pl in r["plates"]]
    print(f"{len(records)} images, {len(gaps)} plates -> {args.out}")
    if not gaps:
        return
    print("plate size (px between bars) min/median/max:",
          round(min(gaps), 1), round(float(np.median(gaps)), 1), round(max(gaps), 1))


if __name__ == "__main__":
    main()
