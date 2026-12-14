"""Cut-outs of every false alarm of a run on real footage, sorted by what went wrong.

Usage (from the project root):
    python tools/false_alarms.py v7          # -> figures/examples/false_alarms_v7_<n>.jpg

Same images and rules as the main score: development footage with only our plates, confidence above
0.5. Coloured box = what the model said, thin white box = a labelled plate. Do not publish the sheets.
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402

SIDE, COLS, ROWS = 230, 7, 6
BGR = [(255, 150, 40), (70, 70, 255), (200, 200, 200)]        # blue, red, unlit


def false_alarms(shared, det, gt):
    """(index, group, overlap) of each false alarm in one frame. Same matching as eval_real.match_frame."""
    boxes, dc, gc = shared.corners_to_boxes, det["corners"].cpu(), gt[:, 2:].reshape(-1, 4, 2)
    iou = shared.box_iou(boxes(dc), boxes(gc)).numpy() if len(dc) and len(gc) else np.zeros((len(dc), len(gc)))
    used, out = set(), []
    for d in det["score"].argsort(descending=True).tolist():
        free = [(iou[d, g], g) for g in range(len(gc)) if g not in used and iou[d, g] >= 0.5]
        if free:
            used.add(max(free)[1])
            continue
        best = float(iou[d].max()) if len(gc) else 0.0
        out.append((d, "second box on a plate" if best >= 0.5 else "box on a plate, badly placed" if best >= 0.1 else "no labelled plate there", best))
    return out


def main():
    run = sys.argv[1]
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = E.load_model(classes["model1_aug"], run, "model1_aug", device)
    found = []
    for split in ("dev", "dev_mixed"):
        for g in E.SPLITS[split]:
            for images, labels in shared.make_loader(str(E.REAL / g), batch_size=16):
                with torch.no_grad():
                    dets = net.decode(net(images.to(device)), 0.5)
                for x, det, gt in zip(images, dets, labels):
                    if not E.only_ours(gt):
                        continue
                    for d, group, overlap in false_alarms(shared, det, gt):
                        q = det["corners"][d].cpu().numpy()
                        c, r = q.mean(0), max(22.0, 2.0 * float(np.ptp(q, 0).max()))
                        img = cv2.cvtColor((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                        m = np.float32([[SIDE / (2 * r), 0, (r - c[0]) * SIDE / (2 * r)], [0, SIDE / (2 * r), (r - c[1]) * SIDE / (2 * r)]])
                        cut = cv2.warpAffine(img, m, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
                        at = lambda p: ((p @ m[:, :2].T + m[:, 2])).round().astype(np.int32)
                        for p in gt[:, 2:].reshape(-1, 4, 2).numpy():
                            cv2.polylines(cut, [at(p)], True, (255, 255, 255), 1, cv2.LINE_AA)
                        k, ty, s = int(det["color"][d]), int(det["type"][d]), float(det["score"][d])
                        cv2.polylines(cut, [at(q)], True, BGR[k], 2, cv2.LINE_AA)
                        found.append((group, -s, f"{shared.TYPE_NAMES[ty]} {100 * s:.0f}%", k, cut))
    found.sort(key=lambda f: f[:2])
    print(len(found), "false alarms:", dict(Counter(f[0] for f in found)))
    print("above 80% sure:", sum(f[1] < -0.8 for f in found))
    n = COLS * ROWS
    for page in range(-(-len(found) // n)):
        cells = []
        for i, (group, _, text, k, cut) in enumerate(found[page * n:(page + 1) * n], page * n + 1):
            top = np.full((40, SIDE, 3), 255, np.uint8)
            cv2.putText(top, f"{i}. {text}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(top, group, (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1, cv2.LINE_AA)
            cells.append(cv2.copyMakeBorder(np.vstack([top, cut]), 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255,) * 3))
        cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLS)
        out = E.ROOT / f"figures/examples/false_alarms_{run}_{page + 1}.jpg"
        cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", out.relative_to(E.ROOT))


if __name__ == "__main__":
    main()
