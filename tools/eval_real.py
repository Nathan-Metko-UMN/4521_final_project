"""Score the trained models on real robot-camera frames.

Usage (from the project root):
    python tools/eval_real.py convert <downloaded_dir>     # once: -> data/real/robot_cameras/<group>/
    python tools/eval_real.py score --version regular      # -> runs/regular/real_results.json
    python tools/eval_real.py score --version simple
    python tools/eval_real.py sheet --version regular --model model2 --out figures/real_model2.jpg
    python tools/eval_real.py classes --out figures/real_classes.jpg    # check the class table

The frames come from two public datasets (TAber-W/RobomasterDataset and the GKD
five-point dataset). Neither has a license: use them locally, do not redistribute.
They are NOT Northstar footage and show older plates with printed numbers.

Source class = 9 * colour + type, with colours blue, red, unlit, purple and types
sentry, 1, 2, 3, 4, 5, outpost, base, large base. Only 1 and 3 are tested. All
other plates are stored as type -1 and ignored: missing one is not a miss, and
detecting one is not a false alarm. That includes the sentry plates, because this
footage (TAber, GKD) has an older sentry icon with a different shape, mounted upside
down. The rmcv/armor groups have our sentry icon, so there sentry is tested too.

Rules, so the generator is not fitted to the test frames:
  * Real frames are never used for training, for picking the epoch, or for picking
    the score threshold (fixed at 0.5).
  * TAber groups are the development set: choices between generators may use them.
  * GKD groups are scored once for the final generator, and nothing changes after.
    They are not a clean test: frames and brightness/colour statistics from both
    sources were looked at before the generator ranges were chosen.
  * The blind groups (rmcv/armor on Hugging Face) were added after the generator was
    frozen, and their frames and brightness were not inspected. Score them once, at
    the end, for the baseline and the final generator together. "mixed_new" has the
    sequences that share no frame with footage seen before; "mixed_seen", the ones
    that do, belongs to the development set. Each qdu group is one recording, so its
    frames are alike, and its labels were made by a model, not by hand.
Choosing between generators: the one with the higher average precision, averaged over
the dev and dev_mixed splits and over both models, is final. Then heldout and blind
are scored once.
Since 2026-12-14 the main score is "OURS": only images where every labelled plate is one of
our three types. Images that also show a 2, 4, base or other plate are left out, because
unlabelled plates of other robots there count as false alarms. "ALL" is still reported.
--unlabelled (2026-12-15, development footage only): boxes on real plates that the labels leave
out (data/real/robot_cameras/unlabelled_plates.json, made by tools/unlabelled_plates.py) count
neither as found nor as false alarms. Results are kept under "<split>+unl".
Every scoring run is added to real_eval_log.csv, so the number of looks is on record.
"""
import argparse
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
REAL = ROOT / "data/real/robot_cameras"
GROUPS = ["taber_outside1", "taber_inside1", "taber_inside2", "gkd_train", "gkd_test"]
COLOR_ID = {0: 0, 1: 1, 2: 2, 3: -1}      # blue, red, unlit, purple -> model ids
TYPE_ID = {1: 1, 3: 2}                    # 1, 3 -> model ids; everything else is ignored (-1)
SPLITS = {"dev": GROUPS[:3], "dev_mixed": ["mixed_seen"], "heldout": GROUPS[3:],
          "blind": ["mixed_new", "qdu_damo", "qdu_gimbal_0507", "qdu_gimbal_0509"]}
RMCV = ROOT / "data/real/rmcv_armor/data"
SEEN_SEQUENCES = {"seq0002", "seq0006", "seq0037"}        # of mixed_armor: share frames with TAber/GKD
SOURCE_TYPES = ["sentry", "1", "2", "3", "4", "5", "outpost", "base", "big base"]
SIZES = ((0, 12), (12, 30), (30, 80), (80, 1000))


def source_plates(label_file, w, h):
    sys.path.insert(0, str(ROOT / "tools"))
    from measure_bloom import read_quads
    return list(read_quads(label_file, w, h))


def convert(src):
    for g in GROUPS:
        out = REAL / g
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        n = k = 0
        for lf in sorted((Path(src) / g / "labels").glob("*.txt")):
            img_path = Path(src) / g / "images" / (lf.stem + ".jpg")
            img = cv2.imread(str(img_path))
            if img is None:
                print("unreadable", img_path)
                continue
            h, w = img.shape[:2]
            lines = []
            for cls, q in source_plates(lf, w, h):
                lines.append(f"{COLOR_ID[cls // 9]} {TYPE_ID.get(cls % 9, -1)} " + " ".join(f"{v:.2f}" for v in q.ravel()))
            shutil.copyfile(img_path, out / "images" / img_path.name)
            (out / "labels" / lf.name).write_text("\n".join(lines))
            n, k = n + 1, k + len(lines)
        print(f"{g}: {n} images, {k} plates")


def convert_rmcv():
    """Unpack the rmcv/armor tar files into labelled groups. Tested: our sentry, 1 and 3."""
    color_id, type_id = {"blue": 0, "red": 1, "gray": 2}, {"sentry": 0, "1": 1, "3": 2}
    count = {}
    for tar_path in sorted(RMCV.glob("*/*/*.tar")):
        source = tar_path.parent.parent.name
        with tarfile.open(tar_path) as tar:
            names = {m.name: m for m in tar.getmembers()}
            for name in sorted(n for n in names if n.endswith(".json")):
                j = json.loads(tar.extractfile(names[name]).read())
                g = source
                if source == "mixed_armor":
                    g = "mixed_seen" if j["image"]["sequence"] in SEEN_SEQUENCES else "mixed_new"
                lines = []
                for o in j["objects"]:
                    if o.get("role") == "negative":            # confirmed not a plate
                        continue
                    if o.get("corners"):
                        q = np.float32(o["corners"])
                    else:
                        x, y, w, h = o["bbox"]
                        q = np.float32([[x, y], [x, y + h], [x + w, y + h], [x + w, y]])
                    c, k = color_id.get(o.get("color"), -1), type_id.get(o.get("sticker"), -1)
                    if c < 0 or o.get("role") == "ignore" or not o.get("corners"):
                        k = -1
                    lines.append(f"{c} {k} " + " ".join(f"{v:.2f}" for v in q.ravel()))
                out, stem = REAL / g, Path(name).stem
                (out / "images").mkdir(parents=True, exist_ok=True)
                (out / "labels").mkdir(parents=True, exist_ok=True)
                (out / "images" / f"{stem}.jpg").write_bytes(tar.extractfile(names[name[:-5] + ".jpg"]).read())
                (out / "labels" / f"{stem}.txt").write_text("\n".join(lines))
                n = count.setdefault(g, dict(images=0, sentry=0, one=0, three=0, ignored=0))
                n["images"] += 1
                for line in lines:
                    n[{"0": "sentry", "1": "one", "2": "three"}.get(line.split()[1], "ignored")] += 1
    for g, n in count.items():
        print(g, n)


def load_version(version):
    sys.path.insert(0, str(ROOT / "src" / "model" / ("simple" if version == "simple" else "")))
    import shared
    from model1 import Model1
    from model2 import Model2
    classes = {"model1": Model1, "model2": Model2}
    if version == "regular":
        from model1_aug import Model1Aug, Model1LargeAug, Model2Aug
        from model1_large import Model1Large
        classes.update(model1_aug=Model1Aug, model1_large=Model1Large, model1_large_aug=Model1LargeAug, model2_aug=Model2Aug)
    return shared, classes


def trained_model(run):
    """Name of the network trained with random changes in runs/<run> (model1_aug, model1_large_aug or model2_aug)."""
    found = [n for n in ("model1_aug", "model1_large_aug", "model2_aug") if (ROOT / "runs" / run / f"{n}_best.pt").exists()]
    if len(found) != 1:
        sys.exit(f"runs/{run} should hold exactly one of model1_aug, model1_large_aug, model2_aug; found {found}")
    return found[0]


def load_model(cls, run, name, device):
    model = cls().to(device)
    model.load_state_dict(torch.load(ROOT / "runs" / run / f"{name}_best.pt", map_location=device))
    return model.eval()


def plate_width(c):
    """Mean length of the top (TL-TR) and bottom (BL-BR) edges, in pixels."""
    return float(np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2


def only_ours(gt):
    """True if every labelled plate in the frame is a sentry, 1 or 3 of the kind we test."""
    return bool((gt[:, 1] >= 0).all())


def match_frame(shared, det, gt, unlabelled=()):
    """Returns (detections, plates) for one frame. detections: (score, is_hit) without
    those on ignored plates or on the unlabelled plates given (corner quads);
    plates: one dict per tested plate, hit = matching score."""
    boxes = shared.corners_to_boxes
    extra = boxes(torch.tensor(unlabelled, dtype=torch.float32).reshape(-1, 4, 2)) if len(unlabelled) else None
    dc, gc = det["corners"].cpu(), gt[:, 2:].reshape(-1, 4, 2)
    tested = gt[:, 1] >= 0
    iou = shared.box_iou(boxes(dc), boxes(gc)) if len(dc) and len(gc) else torch.zeros(len(dc), len(gc))
    dets, plates, used = [], {}, set()
    for d in det["score"].argsort(descending=True).tolist():
        cand = [(float(iou[d, g]), g) for g in range(len(gc)) if tested[g] and g not in used and iou[d, g] >= 0.5]
        if cand:
            g = max(cand)[1]
            used.add(g)
            plates[g] = dict(score=float(det["score"][d]), color_ok=int(det["color"][d]) == int(gt[g, 0]),
                             type_ok=int(det["type"][d]) == int(gt[g, 1]),
                             color_pred=int(det["color"][d]), type_pred=int(det["type"][d]),
                             corner_err=(dc[d] - gc[g]).norm(dim=1).numpy())
            dets.append((float(det["score"][d]), True))
        elif not any(not tested[g] and iou[d, g] >= 0.2 for g in range(len(gc))) and not (
                extra is not None and float(shared.box_iou(boxes(dc[d:d + 1]), extra).max()) >= 0.2):
            dets.append((float(det["score"][d]), False))
    out = []
    for g in range(len(gc)):
        if tested[g]:
            out.append(dict(plates.get(g, dict(score=-1.0)), width=plate_width(gc[g].numpy()),
                            color=int(gt[g, 0]), type=int(gt[g, 1])))
    return dets, out


def average_precision(dets, n_plates):
    """Area under the precision-recall curve: one number that needs no threshold."""
    if not dets or not n_plates:
        return 0.0
    d = sorted(dets, key=lambda x: -x[0])
    tp = np.cumsum([x[1] for x in d])
    prec, rec = tp / np.arange(1, len(d) + 1), tp / n_plates
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def summarise(dets, plates, th):
    found = [p for p in plates if p["score"] > th]
    tp, fp = len(found), sum(1 for s, hit in dets if not hit and s > th)
    prec, rec = tp / max(tp + fp, 1), tp / max(len(plates), 1)
    r = lambda sel: [sum(p["score"] > th for p in sel), len(sel)]
    return dict(plates=len(plates), tp=tp, fp=fp, precision=prec, recall=rec, f1=2 * prec * rec / max(prec + rec, 1e-9),
                ap=average_precision(dets, len(plates)),
                color_acc=float(np.mean([p["color_ok"] for p in found])) if found else None,
                type_acc=float(np.mean([p["type_ok"] for p in found])) if found else None,
                corner_err_median=float(np.median(np.concatenate([p["corner_err"] for p in found]))) if found else None,
                by_size={f"{a}-{b}": r([p for p in plates if a <= p["width"] < b]) for a, b in SIZES},
                by_color={n: r([p for p in plates if p["color"] == c]) for c, n in enumerate(("blue", "red", "unlit"))},
                by_type={n: r([p for p in plates if p["type"] == c]) for c, n in ((0, "sentry"), (1, "1"), (2, "3"))})


def score(version, run, split, names, thresholds, size=416, unlabelled=False):
    """size: the square the frames are letterboxed to (the models were trained at 416). Results of
    another size are kept under "<split>@<size>"; plate widths for by_size are then at that size.
    unlabelled: also skip boxes on the unlabelled real plates of the development footage."""
    shared, classes = load_version(version)
    tag = split if size == 416 else f"{split}@{size}"
    extra = {}
    if unlabelled:
        if size != 416 or split not in ("dev", "dev_mixed"):
            sys.exit("--unlabelled is only for dev / dev_mixed at size 416")
        extra = json.loads((REAL / "unlabelled_plates.json").read_text())
        tag += "+unl"

    def loader(root):
        if size == 416:
            return shared.make_loader(root, batch_size=16)
        return torch.utils.data.DataLoader(shared.ArmorDataset(root, img_size=size), batch_size=16, num_workers=2,
                                           collate_fn=shared.collate, pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_file = ROOT / "runs" / run / "real_results.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    for name in names:
        model = load_model(classes[name], run, name, device)
        D, P = {}, {}
        ours = ([], [])                                  # only images where every labelled plate is one of ours
        for g in SPLITS[split]:
            D[g], P[g] = [], []
            frames = iter(Path(f).stem for f in shared.ArmorDataset(str(REAL / g)).images)
            for imgs, gts in loader(str(REAL / g)):
                with torch.no_grad():
                    dets = model.decode(model(imgs.to(device)), 0.02)
                for det, gt in zip(dets, gts):
                    d, p = match_frame(shared, det, gt, extra.get(f"{g}/{next(frames)}", ()))
                    D[g] += d
                    P[g] += p
                    if only_ours(gt):
                        ours[0].extend(d)
                        ours[1].extend(p)
        D["ALL"], P["ALL"] = sum(D.values(), []), sum(P.values(), [])
        D["OURS"], P["OURS"] = ours
        for th in thresholds:
            for g in (D if th == thresholds[0] else ["ALL", "OURS"]):
                m = summarise(D[g], P[g], th)
                results[f"{tag}/{name}/{g}/{th}"] = m
                f = lambda v: "  -  " if v is None else f"{v:.3f}"
                print(f"{run} {name} {tag} t={th} {g:15s} n {m['plates']:3d}  AP {m['ap']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  "
                      f"colour {f(m['color_acc'])}  type {f(m['type_acc'])}  corner {f(m['corner_err_median'])}  fp {m['fp']}"
                      + (f"\n      size {m['by_size']}  colour {m['by_color']}  type {m['by_type']}" if g == "ALL" and th == thresholds[0] else ""), flush=True)
            if th == 0.5:
                log = ROOT / "real_eval_log.csv"
                new = not log.exists()
                with log.open("a", encoding="utf-8") as f:
                    if new:
                        f.write("time,run,model,split,threshold,plates,ap,precision,recall,f1\n")
                    for t, m in ((tag, results[f"{tag}/{name}/ALL/{th}"]), (f"{tag}_ours", results[f"{tag}/{name}/OURS/{th}"])):
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M')},{run},{name},{t},{th},{m['plates']},{m['ap']:.3f},{m['precision']:.3f},{m['recall']:.3f},{m['f1']:.3f}\n")
    out_file.write_text(json.dumps(results, indent=1))


def sheet(version, run, name, split, out, thresh, seed):
    """24 randomly drawn frames (not picked by result). White = tested plate, grey = ignored plate, colour = prediction."""
    shared, classes = load_version(version)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(classes[name], run, name, device)
    rng = np.random.default_rng(seed)
    tiles = []
    for g in SPLITS[split]:
        ds = shared.ArmorDataset(str(REAL / g))
        for i in rng.choice(len(ds), 24 // len(SPLITS[split]), replace=False):
            x, gt = ds[int(i)]
            with torch.no_grad():
                det = model.decode(model(x[None].to(device)), thresh)[0]
            img = cv2.cvtColor((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (832, 832), interpolation=cv2.INTER_CUBIC)
            for p in gt.numpy():
                c = p[2:].reshape(4, 2)
                a, b = c.min(0) * 2 - 8, c.max(0) * 2 + 8
                cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 255, 255) if p[1] >= 0 else (110, 110, 110), 2)
            pal = [(255, 150, 40), (70, 70, 255), (0, 220, 220)]
            for c, col, ty, sc in zip(det["corners"].cpu().numpy(), det["color"].tolist(), det["type"].tolist(), det["score"].tolist()):
                cv2.polylines(img, [(c * 2).round().astype(np.int32)], True, pal[col], 3, cv2.LINE_AA)
                pos = (int(c[:, 0].min() * 2), int(c[:, 1].max() * 2 + 26))
                for color, t in (((0, 0, 0), 5), (pal[col], 2)):
                    cv2.putText(img, f"{shared.TYPE_NAMES[ty]} {sc:.2f}", pos, cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, t, cv2.LINE_AA)
            img = img[90:742]
            cv2.putText(img, g, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (460, 360), interpolation=cv2.INTER_AREA))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 24, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def class_sheet(src, out):
    """Four large crops per source class, to check the class table by eye."""
    found = {}
    for g in GROUPS:
        for lf in sorted((Path(src) / g / "labels").glob("*.txt")):
            img = cv2.imread(str(Path(src) / g / "images" / (lf.stem + ".jpg")))
            h, w = img.shape[:2]
            for cls, q in source_plates(lf, w, h):
                c, r = q.mean(0), max(np.ptp(q[:, 0]), np.ptp(q[:, 1])) * 0.8
                x0, y0, x1, y1 = [int(v) for v in (c[0] - r, c[1] - r, c[0] + r, c[1] + r)]
                if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h and r > 12:
                    found.setdefault((g[:3], cls), []).append((r, cv2.resize(img[y0:y1, x0:x1], (110, 110))))
    for src_name in ("tab", "gkd"):
        rows, blank = [], np.zeros((110, 110, 3), np.uint8)
        for ty in range(9):
            row = []
            for col in range(3):
                best = sorted(found.get((src_name, col * 9 + ty), []), key=lambda t: -t[0])[:4]
                tiles = [b[1].copy() for b in best] + [blank] * (4 - len(best))
                cv2.putText(tiles[0], f"{['blue', 'red', 'unlit'][col]} {SOURCE_TYPES[ty]}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 0), 1)
                row += tiles
            rows.append(np.hstack(row))
        cv2.imwrite(out.replace(".jpg", f"_{src_name}.jpg"), np.vstack(rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["convert", "convert_rmcv", "score", "sheet", "classes"])
    p.add_argument("src", nargs="?")
    p.add_argument("--version", choices=["regular", "simple"], default="regular")
    p.add_argument("--run", help="folder under runs/ holding the checkpoints (default: the version name)")
    p.add_argument("--split", choices=list(SPLITS), default="dev")
    p.add_argument("--models", nargs="+", default=["model1", "model2"])
    p.add_argument("--model", default="model2")
    p.add_argument("--out")
    p.add_argument("--thresh", type=float, nargs="+", default=[0.5, 0.3])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=416, help="score: letterbox frames to this size (multiple of 32)")
    p.add_argument("--unlabelled", action="store_true", help="score: dev footage, skip boxes on unlabelled real plates")
    a = p.parse_args()
    a.run = a.run or a.version
    if a.action == "convert":
        convert(a.src)
    elif a.action == "convert_rmcv":
        convert_rmcv()
    elif a.action == "score":
        score(a.version, a.run, a.split, a.models, a.thresh, a.size, a.unlabelled)
    elif a.action == "classes":
        class_sheet(a.src, a.out)
    else:
        sheet(a.version, a.run, a.model, a.split, a.out, a.thresh[0], a.seed)


if __name__ == "__main__":
    main()
