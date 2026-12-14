"""How much of a version's score is lost to boxes around a single light bar?

Usage (from the project root):
    python tools/count_one_bar.py v4 v5 v6

Plates seen from the side show one bar. The robot should detect them, but the development
footage mostly does not label them, so a correct find counts there as a false alarm.
This prints the average precision as scored, and again with every wrong one-bar box left
out. Some of those boxes really are wrong, so the second number is an upper limit. It was
added after version 6 was scored and does not decide which version is used.
One-bar box: narrower between the bars than 0.9 times the bar length.
"""
import sys

import numpy as np
import torch

import eval_real as E


def is_one_bar(corners):
    tl, bl, br, tr = corners
    width = np.linalg.norm((tl + bl) / 2 - (tr + br) / 2)
    return width < 0.9 * (np.linalg.norm(tl - bl) + np.linalg.norm(tr - br)) / 2


def without_wrong_one_bar(shared, det, gt):
    """The detections, minus one-bar boxes that are on no tested plate."""
    corners = det["corners"].cpu()
    plates = gt[gt[:, 1] >= 0][:, 2:].reshape(-1, 4, 2)
    if not len(corners):
        return det
    on_plate = torch.zeros(len(corners), dtype=torch.bool)
    if len(plates):
        on_plate = shared.box_iou(shared.corners_to_boxes(corners), shared.corners_to_boxes(plates)).max(1).values >= 0.5
    keep = [i for i, c in enumerate(corners.numpy()) if on_plate[i] or not is_one_bar(c)]
    return {k: v[keep] for k, v in det.items()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared, classes = E.load_version("regular")
    for run in sys.argv[1:]:
        scored, upper = [], []
        for name in ("model1", "model2"):
            net = E.load_model(classes[name], run, name, device)
            wrong = 0
            for split in ("dev", "dev_mixed"):
                every, rest, n = [], [], 0
                for group in E.SPLITS[split]:
                    for images, labels in shared.make_loader(str(E.REAL / group), batch_size=16):
                        with torch.no_grad():
                            found = net.decode(net(images.to(device)), 0.02)
                        for det, gt in zip(found, labels):
                            a, plates = E.match_frame(shared, det, gt)
                            b, _ = E.match_frame(shared, without_wrong_one_bar(shared, det, gt), gt)
                            every, rest, n = every + a, rest + b, n + len(plates)
                scored.append(E.average_precision(every, n))
                upper.append(E.average_precision(rest, n))
                wrong += sum(s > 0.5 and not hit for s, hit in every) - sum(s > 0.5 and not hit for s, hit in rest)
            print(f"{run} {name}  wrong one-bar boxes at confidence 0.5: {wrong}", flush=True)
        print(f"{run} average AP {np.mean(scored):.3f}, without wrong one-bar boxes {np.mean(upper):.3f}", flush=True)


if __name__ == "__main__":
    main()
