"""Where do version 9's extra false alarms come from? Every false alarm (score > 0.5) of v8 and v9 on
development footage, and which of v9's are new.

Usage (from the project root):
    python tools/false_alarms.py                    # -> figures/examples/fa_v9_<n>.jpg + tables in the terminal
    python tools/false_alarms.py --no-reflections   # sheets without the floor reflections (REFLECTIONS below)
    python tools/false_alarms.py --pair v9 v10 --unlabelled   # v10's new ones against v9 -> fa_v10_<n>.jpg

--pair OLD NEW compares OLD with NEW and OLD_seed1 with NEW_seed1 (default v8 v9).
Also writes figures/examples/fa_<NEW>.json: sheet number, run, frame and box of each one shown.
--round1 with --unlabelled uses the round 1 list (the numbering of the first fa_v10 sheets, 2026-12-15).
--pick 3,4,9 draws only those sheet numbers again, keeping their numbers -> fa_<NEW>_picked_<n>.jpg.
--unlabelled leaves out boxes on the real plates the labels miss (unlabelled_plates.json, IoU >= 0.2),
as tools/eval_real.py --unlabelled does, so only what the score counts is shown.

Development footage only (dev + dev_mixed), only images where every labelled plate is ours,
confidence 0.5, matched exactly as tools/eval_real.py does (box IoU 0.5 from the corners; a box on
an ignored plate is not a false alarm). Seeds are compared in pairs: v9 with v8, v9_seed1 with v8_seed1.
A v9 false alarm is "new" if the v8 run of the same seed has no false alarm overlapping it (IoU > 0.3)
in that frame.

Where it is: the nearest labelled plate in the frame, and the false alarm's centre relative to it in
plate widths (right +, down +). On the sheets: red = the false alarm, with its predicted colour /
number / score; labelled plates are green if the same run found them, yellow if it missed them, grey
if the plate is not ours (ignored); the cut-out is 4 false-alarm widths across (at least 90 px).
The sheets show real frames: do not publish or commit them.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402

_p = sys.argv.index("--pair") + 1 if "--pair" in sys.argv else None
OLD, NEW = sys.argv[_p:_p + 2] if _p else ("v8", "v9")
PAIRS = [(OLD, NEW), (OLD + "_seed1", NEW + "_seed1")]
TH = 0.5
SIDE, COLS, ROWS = 300, 5, 4
# New v9 false alarms that are a robot's lights reflected on a shiny floor just below it. Picked by eye
# from the first sheets on 2026-12-15 (numbers 63-76 there); left out with --no-reflections.
REFLECTIONS = {("v9_seed1", "000638"), ("v9", "000825"), ("v9", "001017"), ("v9_seed1", "001227"),
               ("v9_seed1", "001452"), ("v9_seed1", "001932"), ("v9", "003451"), ("v9_seed1", "003490"),
               ("v9_seed1", "004955"), ("v9_seed1", "005178"), ("v9_seed1", "005408")}


def false_alarms(shared, det, gt):
    """(indices of detections above TH that eval_real.match_frame counts as false alarms,
    indices of labelled plates found by a detection above TH)."""
    boxes = shared.corners_to_boxes
    dc, gc = det["corners"].cpu(), gt[:, 2:].reshape(-1, 4, 2)
    tested = gt[:, 1] >= 0
    iou = shared.box_iou(boxes(dc), boxes(gc)) if len(dc) and len(gc) else torch.zeros(len(dc), len(gc))
    used, out, found = set(), [], set()
    for d in det["score"].argsort(descending=True).tolist():
        cand = [(float(iou[d, g]), g) for g in range(len(gc)) if tested[g] and g not in used and iou[d, g] >= 0.5]
        if cand:
            used.add(max(cand)[1])
            if float(det["score"][d]) > TH:
                found.add(max(cand)[1])
        elif not any(not tested[g] and iou[d, g] >= 0.2 for g in range(len(gc))):
            if float(det["score"][d]) > TH:
                out.append(d)
    return out, found


def where(q, gt):
    """(distance in plate widths, dx, dy) of quad q's centre from the nearest labelled plate."""
    if not len(gt):
        return None
    plates = gt[:, 2:].reshape(-1, 4, 2).numpy()
    c = q.mean(0)
    best = None
    for p in plates:
        w = max(E.plate_width(p), 1.0)
        dx, dy = (c - p.mean(0)) / w
        d = float(np.hypot(dx, dy))
        if best is None or d < best[0]:
            best = (d, float(dx), float(dy))
    return best


def place(dist):
    if dist is None:
        return "no plate in frame"
    d, dx, dy = dist
    if d < 0.8:
        return "on/overlapping a plate"
    if d < 3 and abs(dx) < 1.2 and dy < 0:
        return "just above a plate"
    if d < 3 and abs(dx) < 1.2 and dy > 0:
        return "just below a plate"
    if d < 3:
        return "beside a plate"
    return "far from any plate"


def label_colours(gt, found):
    return [(150, 150, 150) if gt[g, 1] < 0 else (60, 220, 60) if g in found else (0, 230, 255) for g in range(len(gt))]


def cut_out(img, q, gt, found):
    """Close-up 8 false-alarm widths across (at least 120 px), above the whole frame shrunk to SIDE."""
    c = q.mean(0)
    r = max(60.0, 4.0 * float(np.ptp(q, 0).max()))
    m = np.float32([[SIDE / (2 * r), 0, (r - c[0]) * SIDE / (2 * r)], [0, SIDE / (2 * r), (r - c[1]) * SIDE / (2 * r)]])
    cut = cv2.warpAffine(img, m, (SIDE, SIDE), flags=cv2.INTER_CUBIC)
    at = lambda p: (p @ m[:, :2].T + m[:, 2]).round().astype(np.int32)
    cols = label_colours(gt, found)
    for p, col in zip(gt[:, 2:].reshape(-1, 4, 2).numpy(), cols):
        cv2.polylines(cut, [at(p)], True, col, 2, cv2.LINE_AA)
    cv2.polylines(cut, [at(q)], True, (40, 40, 255), 2, cv2.LINE_AA)
    k = SIDE / img.shape[1]
    whole = cv2.resize(img, (SIDE, round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
    for p, col in zip(gt[:, 2:].reshape(-1, 4, 2).numpy(), cols):
        cv2.polylines(whole, [(p * k).round().astype(np.int32)], True, col, 2, cv2.LINE_AA)
    x0, y0 = (q.min(0) * k).astype(int) - 6
    x1, y1 = (q.max(0) * k).astype(int) + 6
    cv2.rectangle(whole, (x0, y0), (x1, y1), (40, 40, 255), 2, cv2.LINE_AA)
    return np.vstack([cut, np.full((4, SIDE, 3), 255, np.uint8), whole])


def main():
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [r for pair in PAIRS for r in pair]
    nets = {run: E.load_model(classes["model1_aug"], run, "model1_aug", device) for run in runs}
    fas = {run: [] for run in runs}
    lst = "unlabelled_plates_round1.json" if "--round1" in sys.argv else "unlabelled_plates.json"
    extra = json.loads((E.REAL / lst).read_text()) if "--unlabelled" in sys.argv else {}
    on_extra = lambda q, key: any(float(shared.box_iou(shared.corners_to_boxes(torch.from_numpy(np.float32(q))[None]),
                                                       shared.corners_to_boxes(torch.from_numpy(np.float32(e))[None]))[0, 0]) >= 0.2
                                  for e in extra.get(key, []))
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
                    img = None
                    for run in runs:
                        det = found[run][b]
                        bad, hit = false_alarms(shared, det, gt)
                        for d in bad:
                            q = det["corners"][d].cpu().numpy()
                            if on_extra(q, f"{g}/{name}"):
                                continue
                            if img is None:
                                img = cv2.cvtColor((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                            dist = where(q, gt)
                            fas[run].append(dict(frame=f"{g}/{name}", group=g, q=q, score=float(det["score"][d]),
                                                 colour=("blue", "red", "unlit")[int(det["color"][d])],
                                                 type=shared.TYPE_NAMES[int(det["type"][d])], width=E.plate_width(q),
                                                 dist=dist, place=place(dist), cut=cut_out(img, q, gt, hit),
                                                 missed=int(sum(gt[g, 1] >= 0 and g not in hit for g in range(len(gt))))))

    for old, new in PAIRS:
        for f in fas[new]:
            twins = [o["q"] for o in fas[old] if o["frame"] == f["frame"]]
            f["new"] = not any(float(shared.box_iou(shared.corners_to_boxes(torch.from_numpy(f["q"])[None]),
                                                    shared.corners_to_boxes(torch.from_numpy(t)[None]))[0, 0]) > 0.3 for t in twins)
        n_new = sum(f["new"] for f in fas[new])
        print(f"\n=== {new} vs {old}: false alarms {len(fas[new])} vs {len(fas[old])}; new in {new}: {n_new}, "
              f"gone from {old}: {len(fas[old]) - (len(fas[new]) - n_new)}")
        for key in ("group", "place", "colour", "type"):
            a = Counter(f[key] for f in fas[old])
            b = Counter(f[key] for f in fas[new])
            c = Counter(f[key] for f in fas[new] if f["new"])
            print(f"  by {key}:")
            for v in sorted(set(a) | set(b), key=lambda v: -b[v]):
                print(f"    {v:24s} {old} {a[v]:4d}   {new} {b[v]:4d}   new {c[v]:4d}")
        w = lambda lst, lo, hi: sum(lo <= f["width"] < hi for f in lst)
        print("  by width (px at 416):", {f"{lo}-{hi}": (w(fas[old], lo, hi), w(fas[new], lo, hi)) for lo, hi in ((0, 12), (12, 20), (20, 40), (40, 1e9))})
        frames = Counter(f["frame"] for f in fas[new] if f["new"])
        print(f"  new ones fall in {len(frames)} frames; most in one frame: {frames.most_common(3)}")

    show = sorted([dict(f, run=r) for r in (NEW, NEW + "_seed1") for f in fas[r] if f["new"]],
                  key=lambda f: (f["place"], f["frame"], f["run"]))
    if "--no-reflections" in sys.argv:
        show = [f for f in show if (f["run"], f["frame"][-6:]) not in REFLECTIONS]
    print(f"\nsheets: {len(show)} new {NEW} false alarms; in {sum(f['missed'] > 0 for f in show)} of them the same run "
          f"also missed a labelled plate in that frame")
    out_dir = E.ROOT / "figures/examples"
    out_dir.mkdir(parents=True, exist_ok=True)
    n = COLS * ROWS
    numbered = list(enumerate(show, 1))
    (out_dir / f"fa_{NEW}.json").write_text(json.dumps(
        [dict(number=i, run=f["run"], frame=f["frame"], quad=f["q"].round(2).tolist(), place=f["place"])
         for i, f in numbered], indent=1))
    name = f"fa_{NEW}"
    if "--pick" in sys.argv:
        pick = {int(v) for v in sys.argv[sys.argv.index("--pick") + 1].split(",")}
        numbered = [(i, f) for i, f in numbered if i in pick]
        name += "_picked"
    for page in range(-(-len(numbered) // n)):
        cells = []
        for i, f in numbered[page * n:(page + 1) * n]:
            top = np.full((56, SIDE, 3), 255, np.uint8)
            cv2.putText(top, f"{i}. {f['run']}  {f['colour']} {f['type']} {100 * f['score']:.0f}%  {f['width']:.0f}px",
                        (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.putText(top, f["frame"][-34:], (4, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 90, 90), 1, cv2.LINE_AA)
            cv2.putText(top, f["place"], (4, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 130, 130), 1, cv2.LINE_AA)
            cells.append(cv2.copyMakeBorder(np.vstack([top, f["cut"]]), 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255,) * 3))
        cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLS)
        out = out_dir / f"{name}_{page + 1}.jpg"
        cv2.imwrite(str(out), np.vstack([np.hstack(cells[i:i + COLS]) for i in range(0, len(cells), COLS)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", out.relative_to(E.ROOT))


if __name__ == "__main__":
    main()
