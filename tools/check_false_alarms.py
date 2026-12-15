"""Two synthetic tests for false alarms, on images no model was trained on.

Usage (from the project root):
    python tools/check_false_alarms.py v7 v8          # the trained network of each run (model1_aug, model1_large_aug or model2_aug)

1. No icon: each lit plate (16 px or wider) of the version 6 validation images is tested twice, as
   it is and with the area between its light bars painted over in the plate's own dark colour. A
   painted plate has no sentry, 1 or 3 on it, so finding it means the model only looked at the bars.
   The painting is done here on the finished image, not by the generator's "icons" option.
2. No plates: 2,000 images with lights and photos but no robot (data/synth8_noplate_test), drawn at
   random. Every box is a false alarm.
Threshold 0.5, as everywhere.
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402


def wipe(img, q):
    """Paint over the plate between its light bars. q: light-bar corners TL, BL, BR, TR."""
    tl, bl, br, tr = q
    up, up2 = 0.55 * (tl - bl), 0.55 * (tr - br)             # the plate is taller than its bars
    poly = np.array([tl + 0.17 * (tr - tl) + up, bl + 0.17 * (br - bl) - up, br + 0.17 * (bl - br) - up2, tr + 0.17 * (tl - tr) + up2])
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, poly.round().astype(np.int32), 1)
    inside = img[mask > 0]
    if len(inside) < 8:
        return None
    dark = inside[inside.max(1) <= np.percentile(inside.max(1), 35)].mean(0)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7)[..., None]
    noise = np.random.default_rng(0).normal(0, 2, img.shape)
    return np.clip(img * (1 - soft) + (dark + noise) * soft, 0, 255).astype(np.uint8)


def main():
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs = []                                               # (image, wiped image, corners, width)
    data = shared.ArmorDataset(str(E.ROOT / "data/synth6/val"))
    for i in range(len(data)):
        x, gt = data[i]
        img = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        for p in gt.numpy():
            q = p[2:].reshape(4, 2)
            wide, high = np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[1] - q[0])
            if p[0] != 2 and wide >= max(16, 1.2 * high) and (blank := wipe(img, q)) is not None:
                pairs.append((x, torch.from_numpy(blank).permute(2, 0, 1).float() / 255, torch.from_numpy(q), wide))
    small = np.array([p[3] < 30 for p in pairs])
    for run in sys.argv[1:]:
        name = E.trained_model(run)
        net = E.load_model(classes[name], run, name, device)
        hit, said = np.zeros((2, len(pairs)), bool), Counter()
        for i, (x, blank, q, _) in enumerate(pairs):
            with torch.no_grad():
                both = net.decode(net(torch.stack([x, blank]).to(device)), 0.5)
            for k, det in enumerate(both):
                if len(det["score"]):
                    iou = shared.box_iou(shared.corners_to_boxes(det["corners"].cpu()), shared.corners_to_boxes(q[None]))[:, 0]
                    hit[k, i] = iou.max() >= 0.5
                    if k and hit[k, i]:
                        said[shared.TYPE_NAMES[int(det["type"][int(iou.argmax())])]] += 1
        boxes = images = 0
        empty = E.ROOT / "data/synth8_noplate_test/val"
        for x, _ in shared.make_loader(str(empty), batch_size=32) if (empty / "images").exists() else []:
            with torch.no_grad():
                n = [len(d["score"]) for d in net.decode(net(x.to(device)), 0.5)]
            boxes, images = boxes + sum(n), images + len(n)
        print(f"{run:10s} {len(pairs)} plates: found {hit[0].mean():.3f}, still found without icon {hit[1].mean():.3f} "
              f"(16-30 px {hit[1][small].mean():.3f}, larger {hit[1][~small].mean():.3f}) called {dict(said)} | {images} images without plates: {boxes} false alarms", flush=True)


if __name__ == "__main__":
    main()
