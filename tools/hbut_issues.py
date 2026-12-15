"""Usage: python tools/hbut_issues.py v8   -> figures/examples/hbut_issues_v8.jpg

Sheet of HBUT cases for one run: tiny missed plates, box mismatches, real false alarms, found plates.
Crops are taken from the 416 px picture the model sees, enlarged. White = their box, green = their box
of a found plate, colour = our plate box (light-bar box x2.1), thin yellow = our light-bar corners."""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import eval_real as E  # noqa: E402
import score_all as S  # noqa: E402

TILE, PER = 230, 8


def crop(img, box, extra=None):
    """img: 416x416 RGB uint8. box: x0 y0 x1 y1 to centre on. Returns crop, scale, offset."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(28.0, 2.2 * max(box[2] - box[0], box[3] - box[1]))
    x0, y0 = int(max(0, cx - half)), int(max(0, cy - half))
    x1, y1 = int(min(416, cx + half)), int(min(416, cy + half))
    c = img[y0:y1, x0:x1]
    s = TILE / max(c.shape[:2])
    return cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_NEAREST), s, (x0, y0)


def draw_box(t, b, s, o, colour, thick=2):
    p = [int((b[0] - o[0]) * s), int((b[1] - o[1]) * s), int((b[2] - o[0]) * s), int((b[3] - o[1]) * s)]
    cv2.rectangle(t, (p[0], p[1]), (p[2], p[3]), colour, thick)


def main():
    run = sys.argv[1]
    shared, classes = E.load_version("regular")
    dev = torch.device("cuda")
    net = E.load_model(classes[E.trained_model(run)], run, E.trained_model(run), dev)
    cases = {k: [] for k in ("tiny", "missed", "mismatch", "false", "found")}
    for images, labels in shared.make_loader(str(E.REAL / "hbut"), batch_size=16):
        with torch.no_grad():
            found = net.decode(net(images.to(dev)), 0.5)
        for x, det, gt in zip(images, found, labels):
            if not E.only_ours(gt):
                continue
            img = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            bars = det["corners"].cpu()
            ours = shared.corners_to_boxes(S.plate_box(bars)) if len(bars) else torch.zeros(0, 4)
            g = shared.corners_to_boxes(gt[:, 2:].reshape(-1, 4, 2))
            iou = shared.box_iou(ours, g) if len(ours) else torch.zeros(0, len(g))
            for j in range(len(g)):
                best = float(iou[:, j].max()) if len(ours) else 0.0
                i = int(iou[:, j].argmax()) if len(ours) else -1
                w = float(g[j, 2] - g[j, 0])
                item = (img, g[j].tolist(), ours[i].tolist() if i >= 0 else None, bars[i].numpy() if i >= 0 else None,
                        float(det["score"][i]) if i >= 0 else 0.0, best, w)
                if best >= 0.5:
                    cases["found"].append(item)
                elif best >= 0.1:
                    cases["mismatch"].append(item)
                else:
                    cases["tiny" if w < 12 else "missed"].append(item)
            for i in range(len(ours)):
                if not len(g) or float(iou[i].max()) < 0.1:
                    cases["false"].append((img, ours[i].tolist(), ours[i].tolist(), bars[i].numpy(), float(det["score"][i]), 0.0, 0.0))
    random.seed(0)
    rows = []
    titles = {"tiny": "Missed, under 12 px wide (at 416 px)", "missed": "Missed, 12 px or wider", "mismatch": "Found, but box overlap under 0.5",
              "false": "Real false alarms (no labelled plate near)", "found": "Found and counted"}
    for k in ("tiny", "missed", "mismatch", "false", "found"):
        pick = random.sample(cases[k], min(PER, len(cases[k])))
        tiles = []
        for img, gbox, obox, bars, score, best, w in pick:
            t, s, o = crop(img, gbox)
            t = cv2.cvtColor(t, cv2.COLOR_RGB2BGR).copy()
            if k != "false":
                draw_box(t, gbox, s, o, (0, 220, 0) if k == "found" else (255, 255, 255))
            if obox is not None:
                draw_box(t, obox, s, o, (255, 140, 0) if k != "false" else (0, 0, 255))
                q = ((bars - np.array(o)) * s).round().astype(np.int32)
                cv2.polylines(t, [q], True, (0, 230, 230), 1)
            tile = np.full((TILE + 22, TILE, 3), 255, np.uint8)
            tile[22:22 + t.shape[0], :t.shape[1]] = t
            label = f"{w:.0f}px" if k in ("tiny", "missed") else f"IoU {best:.2f}  {score:.0%}" if k != "false" else f"{score:.0%}"
            cv2.putText(tile, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            tiles.append(tile)
        tiles += [np.full((TILE + 22, TILE, 3), 255, np.uint8)] * (PER - len(tiles))
        head = np.full((30, TILE * PER, 3), 235, np.uint8)
        cv2.putText(head, f"{titles[k]}  ({len(cases[k])} plates)" if k != "false" else f"{titles[k]}  ({len(cases[k])} boxes)",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1)
        rows += [head, np.hstack(tiles)]
    out = ROOT / "figures/examples" / f"hbut_issues_{run}.jpg"
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print({k: len(v) for k, v in cases.items()}, "->", out)


if __name__ == "__main__":
    main()
