"""Real armor plates that the development labels leave out, so a model that finds one is not
charged with a false alarm. Development footage only (dev + dev_mixed); test footage is untouched.
See EXPERIMENTS.md, "Unlabelled plates in the development footage".

Usage (from the project root):
    python tools/unlabelled_plates.py collect   # candidates + blind sheets figures/unlabelled/cand_<n>.jpg
    python tools/unlabelled_plates.py decide    # verdicts -> unlabelled_plates.json + figures/unlabelled/review_<n>.jpg
    python tools/unlabelled_plates.py agree     # how often this round's verdicts match round 1's
    python tools/unlabelled_plates.py show      # judged plates and judged not-plates on separate sheets,
                                                # with the judge's reason: figures/unlabelled/{plate,no}_<n>.jpg

Round 1 (v8 and v9 only, judged by Claude) is kept as unlabelled_*_round1.* and
figures/unlabelled/round1/. Round 2 (from 2026-12-15) adds v10 and has a fresh judge.

collect: every false alarm above 0.5 of v8, v9 and v10 (both seeds each) on dev and dev_mixed OURS
frames (counted exactly as tools/eval_real.py does), merged when they overlap (IoU > 0.3) in the same
frame. They are shuffled (seed 0) and drawn with only a number, so the judge cannot tell which model
found which. Writes data/real/robot_cameras/unlabelled_candidates.json.

decide: reads data/real/robot_cameras/unlabelled_verdicts.txt, one line per candidate, "<number> plate"
or "<number> no" (anything else, or a missing line, counts as no), then the user's corrections in
unlabelled_verdicts_user.txt over it ("other" = a plate of a type we do not test, excused too), and writes
data/real/robot_cameras/unlabelled_plates.json: {"<group>/<frame>": [[[x, y] x 4], ...]} in the
416 x 416 letterboxed frame, as the models see it. eval_real.py score --unlabelled uses it.

The sheets show real frames: do not publish or commit them.
"""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402
import false_alarms as F  # noqa: E402

RUNS = ["v8", "v8_seed1", "v9", "v9_seed1", "v10", "v10_seed1"]
CANDS = E.REAL / "unlabelled_candidates.json"
VERDICTS = E.REAL / "unlabelled_verdicts.txt"
USER = E.REAL / "unlabelled_verdicts_user.txt"     # the user's corrections, applied over VERDICTS
OUT = E.REAL / "unlabelled_plates.json"
SHEETS = E.ROOT / "figures/unlabelled"
SIDE, COLS, ROWS = 260, 6, 4


def iou(a, b, shared):
    return float(shared.box_iou(shared.corners_to_boxes(torch.from_numpy(np.float32(a))[None]),
                                shared.corners_to_boxes(torch.from_numpy(np.float32(b))[None]))[0, 0])


def frames():
    """Yields (shared, frame key, image tensor, labels, {run: detections}) for dev + dev_mixed OURS frames."""
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {r: E.load_model(classes["model1_aug"], r, "model1_aug", device) for r in RUNS}
    for split in ("dev", "dev_mixed"):
        for g in E.SPLITS[split]:
            names = iter(Path(p).stem for p in shared.ArmorDataset(str(E.REAL / g)).images)
            for images, labels in shared.make_loader(str(E.REAL / g), batch_size=16):
                with torch.no_grad():
                    found = {r: n.decode(n(images.to(device)), 0.02) for r, n in nets.items()}
                for b, (x, gt) in enumerate(zip(images, labels)):
                    key = f"{g}/{next(names)}"
                    if E.only_ours(gt):
                        yield shared, key, x, gt, {r: found[r][b] for r in RUNS}


def to_bgr(x):
    return cv2.cvtColor((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def draw_sheets(cells, prefix):
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob(f"{prefix}_*.jpg"):
        old.unlink()
    n = COLS * ROWS
    for page in range(-(-len(cells) // n)):
        part = cells[page * n:(page + 1) * n]
        part += [np.full_like(part[0], 255)] * (-len(part) % COLS)
        out = SHEETS / f"{prefix}_{page + 1}.jpg"
        cv2.imwrite(str(out), np.vstack([np.hstack(part[i:i + COLS]) for i in range(0, len(part), COLS)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {-(-len(cells) // n)} sheets {SHEETS.relative_to(E.ROOT)}/{prefix}_<n>.jpg")


def cell(img, q, gt, title, frame_col=(255, 255, 255)):
    F.SIDE = SIDE
    body = F.cut_out(img, np.float32(q), gt, set(range(len(gt))))
    top = np.full((24, SIDE, 3), 255, np.uint8)
    cv2.putText(top, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if len(title) < 20 else 0.42, (20, 20, 20), 1,
                cv2.LINE_AA)
    c = np.vstack([top, body])
    c = cv2.copyMakeBorder(c, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=frame_col)
    return cv2.copyMakeBorder(c, 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def collect():
    cands = []
    for shared, key, x, gt, dets in frames():
        here = []
        for run, det in dets.items():
            for d in F.false_alarms(shared, det, gt)[0]:
                q = det["corners"][d].cpu().numpy()
                same = [c for c in here if iou(c["quad"], q, shared) > 0.3]
                if same:
                    same[0]["runs"].append(run)
                else:
                    here.append(dict(frame=key, quad=q.round(2).tolist(), runs=[run]))
        cands += here
    random.Random(0).shuffle(cands)
    for i, c in enumerate(cands, 1):
        c["id"] = i
    CANDS.write_text(json.dumps(cands, indent=1))
    print(f"{len(cands)} candidates -> {CANDS.relative_to(E.ROOT)}")
    for r in RUNS:
        print(f"  {r}: {sum(r in c['runs'] for c in cands)}")
    draw(cands, "cand", lambda c: f"{c['id']}", lambda c: (255, 255, 255))


def draw(cands, prefix, title, colour):
    by_frame = {}
    for c in cands:
        by_frame.setdefault(c["frame"], []).append(c)
    cells = {}
    for shared, key, x, gt, _ in frames():
        if key in by_frame:
            img = to_bgr(x)
            for c in by_frame[key]:
                cells[c["id"]] = cell(img, c["quad"], gt, title(c), colour(c))
    draw_sheets([cells[c["id"]] for c in cands], prefix)


def read_verdicts():
    """{id: "plate" | "other" | "no"}: the judge's verdicts, then the user's corrections over them."""
    verdict = {}
    for f in (VERDICTS, USER):
        if f.exists():
            for line in f.read_text().splitlines():
                parts = line.split("#")[0].split()
                if len(parts) >= 2:
                    verdict[int(parts[0])] = parts[1] if parts[1] in ("plate", "other") else "no"
    return verdict


def decide():
    cands = json.loads(CANDS.read_text())
    verdict = {k: v != "no" for k, v in read_verdicts().items()}   # "other" plates are excused too
    plates = {}
    for c in cands:
        c["plate"] = verdict.get(c["id"], False)
        if c["plate"]:
            plates.setdefault(c["frame"], []).append(c["quad"])
    OUT.write_text(json.dumps(plates, indent=1))
    n = sum(c["plate"] for c in cands)
    print(f"{n} of {len(cands)} candidates are unlabelled plates, in {len(plates)} frames -> {OUT.relative_to(E.ROOT)}")
    for r in RUNS:
        mine = [c for c in cands if r in c["runs"]]
        print(f"  {r}: {sum(c['plate'] for c in mine)} of its {len(mine)} false alarms")
    draw(cands, "review", lambda c: f"{c['id']} {'PLATE' if c['plate'] else 'no'}",
         lambda c: (60, 200, 60) if c["plate"] else (200, 200, 200))


def show():
    cands = json.loads(CANDS.read_text())
    verdict, reason = {}, {}
    for line in VERDICTS.read_text().splitlines():
        body, _, why = line.partition("#")
        parts = body.split()
        if len(parts) >= 2:
            verdict[int(parts[0])] = parts[1] == "plate"
            reason[int(parts[0])] = why.strip()
    for c in cands:
        c["plate"] = verdict.get(c["id"], False)
    for kind, want, col in (("plate", True, (60, 200, 60)), ("no", False, (200, 200, 200))):
        part = [c for c in cands if c["plate"] == want]
        print(f"{kind}: {len(part)}")
        draw(part, kind, lambda c: f"{c['id']} {reason.get(c['id'], '')}"[:34], lambda c, col=col: col)


def agree():
    """Round 1 candidates matched to this round's (same frame, IoU > 0.3), and whether the judges agree."""
    shared, _ = E.load_version("regular")
    old = json.loads((E.REAL / "unlabelled_candidates_round1.json").read_text())
    old_v = {}
    for line in (E.REAL / "unlabelled_verdicts_round1.txt").read_text().splitlines():
        parts = line.split("#")[0].split()
        if len(parts) >= 2:
            old_v[int(parts[0])] = parts[1] == "plate"
    new = json.loads(CANDS.read_text())
    new_v = {}
    for line in VERDICTS.read_text().splitlines():
        parts = line.split("#")[0].split()
        if len(parts) >= 2:
            new_v[int(parts[0])] = parts[1] == "plate"
    table = {(a, b): [] for a in (True, False) for b in (True, False)}
    for o in old:
        m = [c for c in new if c["frame"] == o["frame"] and iou(c["quad"], o["quad"], shared) > 0.3]
        if m:
            table[(old_v.get(o["id"], False), new_v.get(m[0]["id"], False))].append((o["id"], m[0]["id"]))
    n = sum(len(v) for v in table.values())
    same = len(table[(True, True)]) + len(table[(False, False)])
    print(f"{n} round 1 candidates found again; judges agree on {same} ({100 * same / max(n, 1):.0f}%)")
    for (a, b), v in table.items():
        print(f"  round 1 {'plate' if a else 'no':5s} round 2 {'plate' if b else 'no':5s}: {len(v):3d}  "
              f"(round 2 ids {sorted(x[1] for x in v)})" if a != b else
              f"  round 1 {'plate' if a else 'no':5s} round 2 {'plate' if b else 'no':5s}: {len(v):3d}")


if __name__ == "__main__":
    {"collect": collect, "decide": decide, "agree": agree, "show": show}[sys.argv[1]]()
