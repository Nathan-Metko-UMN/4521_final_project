"""Do the open-source detectors also fire where our models raise false alarms?

Usage (from the project root, after tools/sota_compare.py run has filled data/sota_cache/):
    python -I tools/fa_vs_sota.py                  # v8 and v10, both seeds -> figures/fa_vs_sota/sheet_<n>.jpg
    python -I tools/fa_vs_sota.py v8 v8_seed1      # other runs of ours

Development footage only (dev + dev_mixed), only images where every labelled plate is ours,
confidence 0.5, matched as tools/eval_real.py --unlabelled does: a box on a labelled plate, an ignored
plate or a plate in data/real/robot_cameras/unlabelled_plates.json (the current list, round 3) is not
a false alarm. A "spot" is one false-alarm box; the same box from several of our runs (IoU > 0.3) is one
spot. For every spot, each external model "fires there" if it has a box above 0.5 with IoU >= 0.3 to it.
External detections come from data/sota_cache/<model>.json (original pixels, made by sota_compare.py);
no external code is run here. Our own detections are made again here in original pixels (sota_compare.Ours).

Teams: related weights are one team, so a spot seen by SZU 0526 and SZU 0708 counts once:
SZU 2024 (0526, 0708), SZU 2026 (v8n, v5n), Tongji yolo11, Tongji yolov8, BIT armor-ulm (640, 416),
AT_NN (4), ShanghaiTech, TUP (2), rm_auto_aim. Tongji yolov5 is left out (the same weights as SZU 0708).

Sheets, one row per spot, most-agreed spots first. First cell: ours (red = the false alarm, with the runs
that raised it, best score, colour and number). Then one cell per external model in COLUMNS: red = its box
at the spot (score, colour, number), yellow = its other boxes above 0.5 in the cut-out, thin white = where
our false alarm is. Green = labelled plates, grey = ignored or excused plates. The cut-out is 4 false-alarm
widths across (at least 90 px in 416 space). Real frames: do not publish or commit the sheets.
Also writes figures/fa_vs_sota/spots.json.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402
import sota_compare as S  # noqa: E402

RUNS = [a for a in sys.argv[1:] if not a.startswith("-")] or ["v8", "v8_seed1", "v10", "v10_seed1"]
TH, SAME = 0.5, 0.3
TEAMS = {"SZU 2024": ["szu_0526", "szu_0708"], "SZU 2026": ["szu26_v8n", "szu26_v5n"],
         "Tongji yolo11": ["tongji_yolo11"], "Tongji yolov8": ["tongji_yolov8"],
         "BIT armor-ulm": ["armor_ulm_640", "armor_ulm_416"],
         "AT_NN": ["praysky_coord_768", "praysky_coord_640", "praysky_c2psa_768", "praysky_c2psa_640"],
         "ShanghaiTech": ["shtech_skd250526"], "TUP": ["wust_opt1208", "tup_opt0527"], "rm_auto_aim": ["rm_auto_aim"]}
EXTERNAL = [m for ms in TEAMS.values() for m in ms]
COLUMNS = [("szu_0526", "SZU 0526"), ("szu26_v8n", "SZU26 v8n"), ("szu26_v5n", "SZU26 v5n"),
           ("praysky_coord_640", "AT_NN coord"), ("tongji_yolo11", "Tongji yolo11"),
           ("armor_ulm_640", "armor-ulm 640"), ("tup_opt0527", "TUP 0527")]
CELL, PER_SHEET = 210, 6
OUT = E.ROOT / "figures/fa_vs_sota"
COLOURS = ("blue", "red", "unlit")
NUMBERS = {0: "S", 1: "1", 2: "3"}


def box(q):
    return torch.from_numpy(np.float32(q)).reshape(-1, 4, 2)


def iou(shared, a, b):
    """box IoU matrix between quads a (N,4,2) and b (M,4,2)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    return shared.box_iou(shared.corners_to_boxes(box(a)), shared.corners_to_boxes(box(b))).numpy()


def to_original(quads, h, w):
    """unlabelled_plates.json quads are in 416 letterbox space -> original pixels."""
    s = min(416 / h, 416 / w)
    left, top = (416 - round(w * s)) // 2, (416 - round(h * s)) // 2
    return [(np.float32(q) - [left, top]) / s for q in quads]


def false_alarms(shared, q, sc, gt, excused):
    """indices of detections above TH counted as false alarms, matched as eval_real.match_frame."""
    gq = gt[:, 2:].reshape(-1, 4, 2)
    tested = gt[:, 1] >= 0
    m = iou(shared, q, gq)
    ex = iou(shared, q, np.float32(excused)) if len(excused) else np.zeros((len(q), 0))
    used, out = set(), []
    for d in np.argsort(-sc, kind="stable"):
        cand = [(m[d, g], g) for g in range(len(gq)) if tested[g] and g not in used and m[d, g] >= 0.5]
        if cand:
            used.add(max(cand)[1])
        elif not any(not tested[g] and m[d, g] >= 0.2 for g in range(len(gq))) and not (ex.shape[1] and ex[d].max() >= 0.2):
            if sc[d] > TH:
                out.append(int(d))
    return out


def describe(c, k):
    return f"{COLOURS[c] if 0 <= c < 3 else '?'} {NUMBERS.get(int(k), 'other')}"


def cut(img, centre, side, draw):
    """square cut-out of `side` original pixels around centre, drawn on by draw(canvas, offset, scale)."""
    h, w = img.shape[:2]
    x0, y0 = int(centre[0] - side / 2), int(centre[1] - side / 2)
    side = int(side)
    pad = cv2.copyMakeBorder(img, side, side, side, side, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    crop = pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side].copy()
    sc = CELL / side
    crop = cv2.resize(crop, (CELL, CELL), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    draw(crop, np.float32([x0, y0]), sc)
    return crop


def poly(canvas, q, off, sc, colour, t):
    cv2.polylines(canvas, [np.int32((np.float32(q) - off) * sc)], True, colour, t, cv2.LINE_AA)


def cell(img, spot, gt, excused, title, boxes_hit, boxes_other, ours):
    q = spot["q"]
    w = float(np.ptp(q[:, 0]))
    s416 = min(416 / img.shape[0], 416 / img.shape[1])
    side = max(4 * w, 90 / s416)

    def draw(c, off, sc):
        for g in gt:
            poly(c, g[2:].reshape(4, 2), off, sc, (0, 200, 0) if g[1] >= 0 else (150, 150, 150), 1)
        for e in excused:
            poly(c, e, off, sc, (150, 150, 150), 1)
        for b in boxes_other:
            poly(c, b, off, sc, (0, 220, 255), 2)
        poly(c, q, off, sc, (0, 0, 255) if ours else (255, 255, 255), 2 if ours else 1)
        for b in boxes_hit:
            poly(c, b, off, sc, (0, 0, 255), 2)

    crop = cut(img, q.mean(0), side, draw)
    head = np.full((34, CELL, 3), 255, np.uint8)
    for i, line in enumerate(title):
        cv2.putText(head, line[:30], (3, 14 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([head, crop])


def main():
    shared, _ = E.load_version("regular")
    unl = json.loads((E.REAL / "unlabelled_plates.json").read_text())
    ext = {m: json.loads((S.CACHE / f"{m}.json").read_text())["det"] for m in EXTERNAL}
    nets = {r: S.Ours(r) for r in RUNS}
    spots, frames = [], {}
    for split in ("dev", "dev_mixed"):
        for g, path, gt in S.frames(S.SPLITS[split]):
            key = f"{g}/{path.stem}"
            img = cv2.imread(str(path))
            excused = to_original(unl.get(key, []), *img.shape[:2])
            here = []
            for r, net in nets.items():
                q, sc, c, k = net(img)
                for d in false_alarms(shared, q, sc, gt, excused):
                    same = [s for s in here if iou(shared, q[d:d + 1], s["q"][None])[0, 0] > SAME]
                    if same:
                        s = same[0]
                        s["runs"].append(r)
                        if sc[d] > s["score"]:
                            s.update(score=float(sc[d]), cls=describe(c[d], k[d]))
                    else:
                        here.append(dict(frame=key, path=str(path), q=np.float32(q[d]), runs=[r],
                                         score=float(sc[d]), cls=describe(c[d], k[d])))
            for s in here:
                s["ext"] = {}
                for m in EXTERNAL:
                    eq, es, ec, ek = ext[m][f"{g}/{path.name}"]
                    eq, es = np.float32(eq).reshape(-1, 4, 2), np.float32(es)
                    keep = es > TH
                    mi = iou(shared, s["q"][None], eq)[0] if len(eq) else np.zeros(0)
                    hit = [i for i in np.flatnonzero(keep) if mi[i] >= SAME]
                    if hit:
                        i = max(hit, key=lambda i: es[i])
                        s["ext"][m] = dict(score=float(es[i]), cls=describe(int(ec[i]), int(ek[i])))
                s["teams"] = [t for t, ms in TEAMS.items() if any(m in s["ext"] for m in ms)]
            spots += here
            if here:
                frames[key] = (path, gt, excused)
            print(f"\r{key}  spots so far {len(spots)}   ", end="", flush=True)
    print()

    spots.sort(key=lambda s: (-len(s["teams"]), s["frame"]))
    for n, s in enumerate(spots, 1):
        s["n"] = n
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spots.json").write_text(json.dumps(
        [dict(n=s["n"], frame=s["frame"], runs=s["runs"], score=round(s["score"], 3), cls=s["cls"],
              quad=np.round(s["q"], 1).tolist(), teams=s["teams"], ext=s["ext"]) for s in spots], indent=1))

    # --- summary in the terminal
    print(f"\nRuns: {', '.join(RUNS)}. False-alarm spots on dev + dev_mixed: {len(spots)}")
    for r in RUNS:
        mine = [s for s in spots if r in s["runs"]]
        print(f"  {r:10s} {len(mine):3d} spots; at least 1 other team fires on {sum(bool(s['teams']) for s in mine)}, "
              f"3 or more teams on {sum(len(s['teams']) >= 3 for s in mine)}")
    print("\nTeams firing at a spot (of 9):", {k: sum(len(s['teams']) == k for s in spots) for k in range(10)})
    print("\nShare of our spots where each external model also fires (box > 0.5, IoU >= 0.3):")
    for m in EXTERNAL:
        print(f"  {m:20s} {sum(m in s['ext'] for s in spots):3d} / {len(spots)}")

    # --- sheets
    rows, sheet = [], 0
    for s in spots:
        path, gt, excused = frames[s["frame"]]
        img = cv2.imread(str(path))
        runs = ",".join(r.replace("_seed1", "s1") for r in s["runs"])
        cells = [cell(img, s, gt, excused, [f"#{s['n']} {len(s['teams'])}/9 teams  {runs}", f"ours {s['score']:.2f} {s['cls']}"],
                      [], [], True)]
        g, name = s["frame"].split("/")
        for m, label in COLUMNS:
            eq, es, ec, ek = ext[m][f"{g}/{Path(path).name}"]
            eq, es = np.float32(eq).reshape(-1, 4, 2), np.float32(es)
            keep = np.flatnonzero(es > TH)
            mi = iou(shared, s["q"][None], eq)[0] if len(eq) else np.zeros(0)
            hit = [eq[i] for i in keep if mi[i] >= SAME]
            gq = gt[:, 2:].reshape(-1, 4, 2)
            on_label = iou(shared, eq, gq).max(1) >= 0.5 if len(gq) and len(eq) else np.zeros(len(eq), bool)
            other = [eq[i] for i in keep if mi[i] < SAME and not on_label[i]]
            info = s["ext"].get(m)
            line = f"yes {info['score']:.2f} {info['cls']}" if info else "no"
            cells.append(cell(img, s, gt, excused, [label, line], hit, other, False))
        rows.append(np.hstack([np.pad(c, ((2, 2), (2, 2), (0, 0)), constant_values=255) for c in cells]))
        if len(rows) == PER_SHEET or s is spots[-1]:
            sheet += 1
            cv2.imwrite(str(OUT / f"sheet_{sheet}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
            rows = []
    print(f"\nwrote {sheet} sheets {OUT}/sheet_<n>.jpg")


if __name__ == "__main__":
    main()
