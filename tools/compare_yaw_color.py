"""Compare versions on three things the average score hides: high yaw, red plates, and gaps.

Usage (from the project root):
    python tools/compare_yaw_color.py v4 v5

1. Plates found by yaw, on 3,000 synthetic version 5 images neither version was trained on
   (made on the first run -> data/synth5/yaw_test). They are drawn the way version 5 is
   trained, so version 5 has a home advantage: this shows whether it learned high yaw, not
   how it does on real robots.
2. Colour of the lit plates found on the development footage.
3. "Gap" detections on the development footage: a wrong box that starts at the outer side of
   a labelled plate's bar, so it covers the space between two plates of a robot. The next
   plate is often turned too far to be labelled, so only one labelled plate is required.
   All labelled plates count here, also the types that are not tested.
Confidence 0.5, a plate counts as found when the boxes overlap by half.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import eval_real  # noqa: E402
from detect import Detector, read_image  # noqa: E402
from shared import box_iou, corners_to_boxes, load_labels  # noqa: E402

COLORS = ["blue", "red", "grey"]


def matches(found, corners):
    """For each true plate the best detection with IoU >= 0.5, or None."""
    if not found:
        return [None] * len(corners)
    iou = box_iou(corners_to_boxes(torch.tensor(np.float32([d["corners"] for d in found]))),
                  corners_to_boxes(torch.tensor(np.float32(corners))))
    best = iou.max(0)
    return [found[int(i)] if v >= 0.5 else None for v, i in zip(best.values, best.indices)]


def across_gap(corners, plates):
    """True if a box is on no plate, but shares a bar with one and extends away from it."""
    if box_iou(corners_to_boxes(torch.tensor(np.float32(corners)[None])), corners_to_boxes(torch.tensor(plates))).max() >= 0.3:
        return False
    left, right = corners[:2].mean(0), corners[2:].mean(0)
    reach = 0.35 * np.linalg.norm(right - left)
    return any(np.linalg.norm(p[2:].mean(0) - left) < reach or np.linalg.norm(p[:2].mean(0) - right) < reach for p in plates)


def main():
    test = ROOT / "data/synth5/yaw_test"
    if not (test / "labels.json").exists():
        subprocess.run([sys.executable, "image_generation.py", "--out", str(test), "--n", "3000", "--seed", "77",
                        "--workers", "20", "--bg-split", "val", "--features", "v5"], cwd=ROOT, check=True)
    synth = [r for r in json.loads((test / "labels.json").read_text()) if r["plates"]]
    real = []
    for group in eval_real.SPLITS["dev"] + eval_real.SPLITS["dev_mixed"]:
        for image in sorted((eval_real.REAL / group / "images").iterdir()):
            gt = load_labels(str(eval_real.REAL / group / "labels" / f"{image.stem}.txt"))
            real.append((image, gt[(gt[:, 1] >= 0) & (gt[:, 0] < 2)], gt[:, 2:].reshape(-1, 4, 2)))
    for run in sys.argv[1:]:
        for model in (1, 2):
            net = Detector(model, run)
            hit = {}
            for r in synth:
                got = matches(net.detect([read_image(test / r["file"])])[0], [p["lightbar_tl_bl_br_tr"] for p in r["plates"]])
                for p, d in zip(r["plates"], got):
                    a = abs(p["yaw"])
                    name = "0-20" if a <= 20 else "25-40" if a <= 40 else "45-60" if a <= 60 else "65-75 (one bar)"
                    hit.setdefault(name, []).append(d is not None)
            print(f"{run} model {model}  found by yaw:", "  ".join(f"{a}: {np.mean(h):.0%} of {len(h)}" for a, h in sorted(hit.items())), flush=True)
            right, gaps = {0: [], 1: []}, 0
            for image, gt, every in real:
                found = net.detect([read_image(image)])[0]
                gaps += sum(across_gap(d["corners"], every) for d in found) if len(every) else 0
                if not len(gt):
                    continue
                for g, d in zip(gt, matches(found, gt[:, 2:].reshape(-1, 4, 2))):
                    if d:
                        right[int(g[0])].append(d["color"] == COLORS[int(g[0])])
            print(f"{run} model {model}  right colour, real: blue {np.mean(right[0]):.1%} of {len(right[0])}, red {np.mean(right[1]):.1%} of {len(right[1])}", flush=True)
            print(f"{run} model {model}  boxes across the gap between two plates, real: {gaps}", flush=True)


if __name__ == "__main__":
    main()
