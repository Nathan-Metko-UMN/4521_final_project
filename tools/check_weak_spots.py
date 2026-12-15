"""Scores on real footage by plate tilt, and on the very dark synthetic validation images.

Usage (from the project root):
    python tools/check_weak_spots.py v6 v6_seed1                       # the trained network of each run (model1_aug, model1_large_aug or model2_aug)
Several runs of the same setup are also averaged. Only real images that show nothing but our
plates are used (development footage). Threshold 0.5, as everywhere.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402

TILTS = ((0, 20), (20, 35), (35, 181))


def tilt(q):
    """Angle of the plate's long axis in the picture, in degrees."""
    v = (q[3] + q[2] - q[0] - q[1]) / 2
    return abs(np.degrees(np.arctan2(v[1], v[0])))


def detections(shared, net, folder, device):
    """Yields (detections, plates, tilt of each plate) per image."""
    for images, labels in shared.make_loader(str(folder), batch_size=16):
        with torch.no_grad():
            found = net.decode(net(images.to(device)), 0.02)
        for det, gt in zip(found, labels):
            if E.only_ours(gt):
                d, p = E.match_frame(shared, det, gt)
                yield d, p, [tilt(q) for q in gt[:, 2:].reshape(-1, 4, 2).numpy()]


def main():
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for run in sys.argv[1:]:
        name = E.trained_model(run)
        net = E.load_model(classes[name], run, name, device)
        aps, plates, tilts, false = [], [], [], 0
        for split in ("dev", "dev_mixed"):
            D, P = [], []
            for g in E.SPLITS[split]:
                for d, p, t in detections(shared, net, E.REAL / g, device):
                    D, P, tilts = D + d, P + p, tilts + t
            aps.append(E.average_precision(D, len(P)))
            plates += P
            false += sum(s > 0.5 and not hit for s, hit in D)
        hit, tilts = np.array([p["score"] > 0.5 for p in plates]), np.array(tilts)
        D, P = [], []
        for d, p, _ in detections(shared, net, E.ROOT / "data/synth7_dark/val", device):
            D, P = D + d, P + p
        dark = E.summarise(D, P, 0.5)
        row = [np.mean(aps), hit.mean(), false] + [hit[(tilts >= a) & (tilts < b)].mean() for a, b in TILTS] + [
            hit[tilts >= 20].mean(), dark["ap"], dark["recall"], dark["fp"]]
        rows.append(row)
        show(run, row)
    if len(rows) > 1:
        show("average", np.mean(rows, 0))


def show(name, r):
    print(f"{name:10s} real AP {r[0]:.3f}  found {r[1]:.3f}  false alarms {r[2]:.0f} | found by tilt: under 20 deg {r[3]:.2f}, 20-35 {r[4]:.2f}, "
          f"over 35 {r[5]:.2f}, all over 20 {r[6]:.3f} | very dark synthetic AP {r[7]:.3f}, found {r[8]:.2f}, false alarms {r[9]:.0f}", flush=True)


if __name__ == "__main__":
    main()
