"""What does real footage teach that our synthetic images do not? Every plate version 8 misses on
development footage, with what the fine-tuned model (version 8 + real footage) does with it.

Usage (from the project root):
    python tools/missed_plates.py            # -> figures/examples/missed_v8_<n>.jpg + a table in the terminal

Development footage only (dev + dev_mixed), only images where every labelled plate is ours,
confidence 0.5, as everywhere. A plate counts as missed if run `v8` gives it 0.5 or less.

Sections, in this order on the sheets:
  A  fine-tuned finds it, image NOT in its training set (validation split): the fair comparison
  B  fine-tuned finds it, image in its training set: it saw this plate's label, so it proves little
  C  fine-tuned misses it too
Each cut-out: thin white = label, coloured = v8's best box on the plate (if any), and the numbers
measured on the plate: width in px (at the 416 px input), tilt, light-bar brightness, scene brightness.
The sheets show real frames: do not publish or commit them.
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402
from check_weak_spots import tilt  # noqa: E402
from finetune_real import OUT as FT_DATA  # noqa: E402

SIDE, COLS, ROWS = 230, 7, 6
BGR = [(255, 150, 40), (70, 70, 255), (200, 200, 200)]
SECTIONS = {"A": "fine-tuned finds it, not trained on this image", "B": "fine-tuned finds it, trained on this image",
            "C": "fine-tuned misses it too"}


def best_box(shared, det, q):
    """(index, overlap) of the detection that overlaps plate q most, or (None, 0)."""
    if not len(det["score"]):
        return None, 0.0
    iou = shared.box_iou(shared.corners_to_boxes(det["corners"].cpu()), shared.corners_to_boxes(torch.from_numpy(q)[None]))[:, 0]
    i = int(iou.argmax())
    return (i, float(iou[i])) if iou[i] > 0.1 else (None, 0.0)


def measure(gray, q):
    """Light-bar brightness (98th percentile inside the plate) and scene brightness (around it), 0-255."""
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, q.round().astype(np.int32), 1)
    c, r = q.mean(0), max(20.0, 3 * float(np.ptp(q, 0).max()))
    y0, y1, x0, x1 = (int(max(0, v)) for v in (c[1] - r, c[1] + r, c[0] - r, c[0] + r))
    inside = gray[mask > 0]
    return (float(np.percentile(inside, 98)) if inside.size else 0.0), float(gray[y0:y1, x0:x1].mean())


def cut_out(img, q, boxes):
    c, r = q.mean(0), max(22.0, 2.0 * float(np.ptp(q, 0).max()))
    m = np.float32([[SIDE / (2 * r), 0, (r - c[0]) * SIDE / (2 * r)], [0, SIDE / (2 * r), (r - c[1]) * SIDE / (2 * r)]])
    cut = cv2.warpAffine(img, m, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    at = lambda p: (p @ m[:, :2].T + m[:, 2]).round().astype(np.int32)
    cv2.polylines(cut, [at(q)], True, (255, 255, 255), 1, cv2.LINE_AA)
    for p, colour in boxes:
        cv2.polylines(cut, [at(p)], True, colour, 2, cv2.LINE_AA)
    return cut


def main():
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {run: E.load_model(classes["model1_aug"], run, "model1_aug", device) for run in ("v8", "ft_v8")}
    val = {p.stem for p in (FT_DATA / "val" / "images").glob("*.jpg")}
    plates, missed = [], []
    for split in ("dev", "dev_mixed"):
        for g in E.SPLITS[split]:
            names = [Path(p).stem for p in shared.ArmorDataset(str(E.REAL / g)).images]
            k = 0
            for images, labels in shared.make_loader(str(E.REAL / g), batch_size=16):
                with torch.no_grad():
                    found = {run: net.decode(net(images.to(device)), 0.02) for run, net in nets.items()}
                for b, (x, gt) in enumerate(zip(images, labels)):
                    name, k = names[k], k + 1
                    if not E.only_ours(gt):
                        continue
                    img = cv2.cvtColor((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    score = {run: [p["score"] for p in E.match_frame(shared, found[run][b], gt)[1]] for run in nets}
                    for j, q in enumerate(gt[:, 2:].reshape(-1, 4, 2).numpy()):
                        bars, scene = measure(gray, q)
                        p = dict(width=E.plate_width(q), tilt=tilt(q), bars=bars, scene=scene, v8=score["v8"][j],
                                 ft=score["ft_v8"][j], colour=int(gt[j, 0]))
                        plates.append(p)
                        if p["v8"] > 0.5:
                            continue
                        trained = f"{g}_{name}" not in val
                        p["section"] = "C" if p["ft"] <= 0.5 else "B" if trained else "A"
                        if not trained:
                            p["val"] = True
                        boxes, text = [], []
                        for run, colour in (("v8", None), ("ft_v8", (90, 220, 90))):
                            d, _ = best_box(shared, found[run][b], q)
                            if d is not None:
                                boxes.append((found[run][b]["corners"][d].cpu().numpy(), colour or BGR[int(found[run][b]["color"][d])]))
                                text.append(f"{'v8' if run == 'v8' else 'ft'} {shared.TYPE_NAMES[int(found[run][b]['type'][d])]} "
                                            f"{100 * float(found[run][b]['score'][d]):.0f}%")
                            else:
                                text.append(f"{'v8' if run == 'v8' else 'ft'} nothing")
                        p["text"] = "  ".join(text)
                        p["cut"] = cut_out(img, q, boxes)
                        missed.append(p)

    print(f"development plates: {len(plates)}, missed by v8: {len(missed)} ({len(missed) / len(plates):.1%})")
    print("sections:", {s: sum(p["section"] == s for p in missed) for s in SECTIONS})
    val_missed = [p for p in missed if p.get("val")]
    print(f"validation split only (fine-tuned never trained on it): v8 missed {len(val_missed)}, "
          f"fine-tuned found {sum(p['ft'] > 0.5 for p in val_missed)} of them")

    def table(name, key, edges):
        print(f"\n{name:22s} {'all plates':>11s} {'missed by v8':>13s} {'missed share':>13s}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            a = sum(lo <= p[key] < hi for p in plates)
            m = sum(lo <= p[key] < hi for p in missed)
            print(f"  {lo:>6g} to {hi:<8g}     {a:>8d} {m:>13d} {m / max(a, 1):>12.1%}")

    table("width, px", "width", [0, 12, 20, 30, 50, 1e9])
    table("tilt, degrees", "tilt", [0, 10, 20, 35, 181])
    table("light bars, 0-255", "bars", [0, 100, 160, 220, 256])
    table("scene around, 0-255", "scene", [0, 20, 40, 70, 256])
    print("\nv8's score on missed plates:", dict(Counter("0.3-0.5 (near miss)" if p["v8"] > 0.3 else "0.02-0.3" if p["v8"] > 0 else "no box at all" for p in missed)))
    print("colour of missed plates:", dict(Counter(("blue", "red", "unlit")[p["colour"]] for p in missed)),
          "| all plates:", dict(Counter(("blue", "red", "unlit")[p["colour"]] for p in plates)))

    missed.sort(key=lambda p: (p["section"], p["width"]))
    n = COLS * ROWS
    for page in range(-(-len(missed) // n)):
        cells = []
        for i, p in enumerate(missed[page * n:(page + 1) * n], page * n + 1):
            top = np.full((56, SIDE, 3), 255, np.uint8)
            cv2.putText(top, f"{i}. {p['section']}  {p['text']}", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(top, f"{p['width']:.0f}px  tilt {p['tilt']:.0f}  bars {p['bars']:.0f}  scene {p['scene']:.0f}",
                        (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.putText(top, SECTIONS[p["section"]], (4, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 130, 130), 1, cv2.LINE_AA)
            cells.append(cv2.copyMakeBorder(np.vstack([top, p["cut"]]), 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255,) * 3))
        cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLS)
        out = E.ROOT / f"figures/examples/missed_v8_{page + 1}.jpg"
        cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", out.relative_to(E.ROOT))


if __name__ == "__main__":
    main()
