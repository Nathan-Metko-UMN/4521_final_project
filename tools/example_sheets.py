"""Example pictures: the current model (left) against a newer run (right) on the same images.

Usage (from the project root):
    python tools/example_sheets.py v6 v7          # -> figures/examples/{real,tilted,very_dark}.jpg

The images are drawn at random with a fixed seed, not picked by how well a model did. Real frames
come from the development footage, only images with nothing but our plates. Do not publish them.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import eval_real as E  # noqa: E402
from check_weak_spots import tilt  # noqa: E402
from detect import Detector, draw, read_image  # noqa: E402

W, H = 400, 300                                                # size of one picture on the sheet


def plates_of(label):
    rows = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
    return np.array(rows).reshape(-1, 10)


def view(img, plates):
    """(x0, y0, x1, y1) of a 4:3 window around all plates, at least 5 plate widths across."""
    q = plates[:, 2:].reshape(-1, 4, 2)
    lo, hi = q.reshape(-1, 2).min(0), q.reshape(-1, 2).max(0)
    wide = max(np.linalg.norm(p[3] - p[0]) for p in q)
    w = min(max(5 * wide, 1.3 * (hi - lo)[0], 1.3 * (hi - lo)[1] * W / H), img.shape[1], img.shape[0] * W / H)
    h = w * H / W
    x, y = np.clip((lo + hi) / 2 - (w / 2, h / 2), 0, (img.shape[1] - w, img.shape[0] - h))
    return int(x), int(y), int(x + w), int(y + h)


def tile(img, box, found, brighten):
    x0, y0, x1, y1 = box
    part = cv2.resize(img[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_CUBIC)
    if brighten:
        part = (255 * (part / 255.0) ** 0.5).astype(np.uint8)
    k = np.array([W / (x1 - x0), H / (y1 - y0)])
    inside = [dict(p, corners=(p["corners"] - (x0, y0)) * k) for p in found]
    return draw(part, [p for p in inside if (p["corners"].mean(0) > 0).all() and (p["corners"].mean(0) < (W, H)).all()])


def sheet(name, items, models, title, pairs=2, brighten=False):
    cells = []
    for image, label in items:
        img, plates = read_image(image), plates_of(label)
        box = view(img, plates)
        two = [tile(img, box, net.detect([img])[0], brighten) for net in models]
        cells.append(cv2.copyMakeBorder(np.hstack([two[0], np.full((H, 4, 3), 255, np.uint8), two[1]]), 0, 14, 0, 18, cv2.BORDER_CONSTANT, value=(255,) * 3))
    body = np.vstack([np.hstack(cells[i:i + pairs]) for i in range(0, len(cells), pairs)])
    top = np.full((74, body.shape[1], 3), 255, np.uint8)
    cv2.putText(top, title, (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    for i in range(pairs):
        for j, text in enumerate(("current model", "version 7")):
            cv2.putText(top, text, (6 + i * cells[0].shape[1] + j * (W + 4), 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (90, 90, 90), 1, cv2.LINE_AA)
    out = ROOT / "figures/examples" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([top, body]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("wrote", out.relative_to(ROOT))


def main():
    models = [Detector("1_aug", run) for run in sys.argv[1:3]]
    rng = np.random.default_rng(0)

    def pick(folders, n, want):
        pool = [(im, lb) for f in folders for lb in sorted((f / "labels").glob("*.txt"))
                for im in (f / "images").glob(lb.stem + ".*") if len(plates_of(lb)) and want(plates_of(lb))]
        return [pool[i] for i in rng.choice(len(pool), n, replace=False)]

    real = [E.REAL / g for s in ("dev", "dev_mixed") for g in E.SPLITS[s]]
    ours = lambda p: (p[:, 1] >= 0).all()
    tilted = lambda p: ours(p) and max(tilt(q) for q in p[:, 2:].reshape(-1, 4, 2)) >= 20
    sheet("real.jpg", pick(real, 10, ours), models, "Real footage, 10 random images")
    sheet("tilted.jpg", pick(real, 10, tilted), models, "Real footage, 10 random images with a plate tilted more than 20 degrees")
    sheet("very_dark.jpg", pick([ROOT / "data/synth7_dark/val"], 8, ours), models, "Very dark synthetic images, 8 random ones, brightened here so you can see them", brighten=True)


if __name__ == "__main__":
    main()
