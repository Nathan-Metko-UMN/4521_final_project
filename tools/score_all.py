"""Score trained runs on every real image we have, one row per run and footage group.

Usage (from the project root):
    python tools/score_all.py v7 v7_seed1 v8 v8_seed1        # -> results/all_real.md
    python tools/score_all.py v7 --check-boxes                 # only: how our boxes line up with HBUT's

Footage: dev, dev_mixed (used for every choice), heldout (GKD), blind (mixed_new + 3 QDU
recordings) and hbut (Roboflow hbutrobomaster/robomaster_armor, boxes only, see
data/real/robot_cameras/hbut/SOURCE.txt). As everywhere: only images where every labelled plate is
a sentry, 1 or 3, IoU 0.5, confidence 0.5 for counts.

HBUT has boxes around the whole plate instead of light-bar corners. For that group only, each
predicted plate is turned into the same kind of box before matching: the light-bar box made
PLATE_HEIGHT times as tall, around its middle. PLATE_HEIGHT comes from the official armor CAD
(data/cad/am02_official: plate 125.2 mm tall, light bars 59.7 mm), not from these images.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402

GROUPS = {"dev": E.SPLITS["dev"], "dev_mixed": E.SPLITS["dev_mixed"], "heldout": E.SPLITS["heldout"],
          "blind": E.SPLITS["blind"], "hbut": ["hbut"]}
BOX_ONLY = {"hbut"}
PLATE_HEIGHT = 2.1


def plate_box(corners):
    """Light-bar corners (K, 4, 2) -> corners of the whole-plate box, PLATE_HEIGHT times as tall."""
    lo, hi = corners.min(dim=1).values, corners.max(dim=1).values
    mid, half = (lo[:, 1] + hi[:, 1]) / 2, (hi[:, 1] - lo[:, 1]) / 2 * PLATE_HEIGHT
    x0, x1, y0, y1 = lo[:, 0], hi[:, 0], mid - half, mid + half
    return torch.stack([torch.stack([x0, y0], 1), torch.stack([x0, y1], 1), torch.stack([x1, y1], 1), torch.stack([x1, y0], 1)], 1)


def frames(shared, net, group, device):
    for images, labels in shared.make_loader(str(E.REAL / group), batch_size=16):
        with torch.no_grad():
            found = net.decode(net(images.to(device)), 0.02)
        for det, gt in zip(found, labels):
            if group in BOX_ONLY and len(det["score"]):
                det = dict(det, corners=plate_box(det["corners"].cpu()))
            yield det, gt


def check_boxes(shared, net, device):
    """Overlap of each tested HBUT plate with the prediction that overlaps it most, raw and as plate box."""
    for name, convert in (("light-bar box", False), ("plate box", True)):
        ious, rh = [], []
        for images, labels in shared.make_loader(str(E.REAL / "hbut"), batch_size=16):
            with torch.no_grad():
                found = net.decode(net(images.to(device)), 0.3)
            for det, gt in zip(found, labels):
                if not len(det["score"]) or not len(gt):
                    continue
                c = plate_box(det["corners"].cpu()) if convert else det["corners"].cpu()
                d, g = shared.corners_to_boxes(c), shared.corners_to_boxes(gt[:, 2:].reshape(-1, 4, 2))
                iou = shared.box_iou(d, g)
                for j in np.flatnonzero(gt[:, 1].numpy() >= 0):
                    i = int(iou[:, j].argmax())
                    if iou[i, j] > 0.1:
                        ious.append(float(iou[i, j]))
                        rh.append(float((d[i, 3] - d[i, 1]) / (g[j, 3] - g[j, 1])))
        ious = np.array(ious)
        print(f"{name:14s} pairs {len(ious)}  IoU 10/25/50/75/90%: {np.percentile(ious, [10, 25, 50, 75, 90]).round(2)}"
              f"  share >= 0.5: {(ious >= 0.5).mean():.3f}  our height / theirs, median {np.median(rh):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--check-boxes", action="store_true")
    args = p.parse_args()
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for run in args.runs:
        name = E.trained_model(run)
        net = E.load_model(classes[name], run, name, device)
        if args.check_boxes:
            check_boxes(shared, net, device)
            continue
        for split, groups in GROUPS.items():
            D, P, images = [], [], 0
            for g in groups:
                for det, gt in frames(shared, net, g, device):
                    if E.only_ours(gt):
                        d, pl = E.match_frame(shared, det, gt)
                        D, P, images = D + d, P + pl, images + 1
            s = E.summarise(D, P, 0.5)
            rows.append((run, split, images, s))
            print(f"{run:10s} {split:9s} images {images:5d} plates {s['plates']:5d}  AP {s['ap']:.3f}  found {s['recall']:.3f}"
                  f"  false alarms {s['fp']}", flush=True)
    if not rows:
        return
    lines = ["# Every real image, only images with our plates", "",
             "Made by `tools/score_all.py`. AP at IoU 0.5; found and false alarms at confidence 0.5. dev and dev_mixed",
             "guided every choice; heldout and blind did not (blind was scored once before, early on); hbut is",
             f"new (boxes only, matched as whole-plate boxes, {PLATE_HEIGHT} times the light-bar height).", "",
             "| Run | Footage | Images | Plates | AP | Found | False alarms |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r} | {sp} | {n} | {s['plates']} | {s['ap']:.3f} | {s['recall']:.1%} | {s['fp']} |" for r, sp, n, s in rows]
    out = E.ROOT / "results/all_real.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(E.ROOT))


if __name__ == "__main__":
    main()
