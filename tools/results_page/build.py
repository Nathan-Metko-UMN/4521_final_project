"""Build the illustrated results page from the saved data and scores.

Usage (from the project root):
    python tools/results_page/build.py            -> figures/results/index.html + jpgs
    python tools/results_page/build.py --real     -> runs/v3/real_before_after_model1.jpg (and model2)

Every number on the page is read from runs/*/real_results.json, the image labels and
the image files, so running it again after tools/ablation.py finishes updates the page.

--real draws real frames with both models' detections. Those frames must not be
published, so they go to runs/, which git ignores, and never on the page.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
OUT = ROOT / "figures" / "results"
REAL = ROOT / "data" / "real" / "robot_cameras"
DEV = ["taber_outside1", "taber_inside1", "taber_inside2", "mixed_seen"]
BGR = {"blue": (255, 140, 40), "red": (60, 60, 255), "off": (190, 190, 190)}

# effect, image number in a 16-image batch with seed 77, title, caption
EFFECTS = [("light", 7, "Arena light", "Dark scenes, coloured light, varied LED hue"),
           ("distractors", 5, "Stray lights", "Laser dots, single bars, strips, lamps"),
           ("lookalikes", 14, "Lookalikes", "Bright text, light clusters, rows of bars"),
           ("body", 12, "Robot body", "Dark panels and wheels behind the plate"),
           ("blur", 4, "Blur", "Motion blur and stronger defocus"),
           ("pairs", 14, "Pairs", "Two plates side by side, as on one robot")]


def save(name, img):
    cv2.imwrite(str(OUT / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def grid(tiles, cols):
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def records(folder):
    return json.loads((ROOT / folder / "labels.json").read_text())


def draw_labels(img, plates):
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for p in plates:
        q = (np.array(p["lightbar_tl_bl_br_tr"]) * 2).round().astype(np.int32)
        cv2.polylines(img, [q], True, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.polylines(img, [q], True, BGR[p["color"]], 1, cv2.LINE_AA)
        cv2.circle(img, (int(q[0, 0]), int(q[0, 1])), 4, (0, 255, 255), -1, cv2.LINE_AA)
        at = (int(np.clip(q[:, 0].min(), 4, 740)), int(np.clip(q[:, 1].min() - 8, 26, 820)))
        for colour, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(img, p["type"], at, cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, width, cv2.LINE_AA)
    return img


def share(values, edges):
    n = np.histogram(values, edges)[0]
    return (100 * n / len(values)).round(2).tolist()


def mean_grey(paths):
    return [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).mean() for p in paths]


def scores(run):
    return json.loads((ROOT / "runs" / run / "real_results.json").read_text())


def ablation_data():
    import ablation as A
    full = [s for s in [A.read_scores("v3")] + [A.read_scores(f"ablation/{n}") for n, r in A.RUNS.items() if r[0] is None] if s]
    means = [float(np.mean(s)) for s in full]
    base, spread = float(np.mean(means)), max(means) - min(means)
    rows, waiting = [], []
    for n, (effect, _, _) in A.RUNS.items():
        if effect:
            s = A.read_scores(f"ablation/{n}")
            if s:
                rows.append(dict(name=effect, what=A.MEANING[effect], d=round(float(np.mean(s)) - base, 3)))
            else:
                waiting.append(effect)
    rows.sort(key=lambda r: r["d"])
    clear = [r["name"] for r in rows if r["d"] < -spread]
    title = "Arena light matters most" if rows and rows[0]["name"] == "light" else "Which effect matters"
    if waiting:
        title += " so far"
    intro = ("Each run leaves one effect out, makes a new set of 20,000 images and retrains both models from zero. "
             "Bars show the change in average precision on development footage, averaged over both models. Left means worse without it.")
    caption = (f"With every effect on, the average is {base:.3f}. The grey band is chance: {len(full)} runs that differ only in random seeds "
               f"are {spread:.3f} apart, so bars inside it show no measurable effect. Each effect was left out once.")
    if waiting:
        caption += f" Still running: {', '.join(waiting)}."
    print("ablation:", rows, "clear:", clear, "waiting:", waiting)
    return dict(title=title, intro=intro, caption=caption, spread=round(spread, 4), rows=rows)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    old, new = records("data/synth/train"), records("data/synth3/train")
    for name, folder, recs in (("grid_old", "data/synth/train", old), ("grid_new", "data/synth3/train", new)):
        save(f"{name}.jpg", grid([cv2.resize(cv2.imread(str(ROOT / folder / r["file"])), (300, 300), interpolation=cv2.INTER_AREA) for r in recs[:9]], 3))
    save("samples.jpg", grid([cv2.resize(draw_labels(cv2.imread(str(ROOT / "data/synth3/train" / r["file"])), r["plates"]), (330, 330), interpolation=cv2.INTER_AREA)
                              for r in new[:24]], 6))

    import image_generation as g
    tmp = OUT.parent / "_effects"
    for effect, i, _, _ in EFFECTS:
        g._init_worker(77, ROOT / "data/plates/renders_raw", [ROOT / "data/backgrounds/coco_val2017", ROOT / "data/backgrounds/indoor67"],
                       tmp, (effect, "size") if effect == "blur" else (effect,))
        (tmp / "images").mkdir(parents=True, exist_ok=True)
        (tmp / "labels").mkdir(exist_ok=True)
        rec = g.make_image(i)
        save(f"fx_{effect}.jpg", cv2.imread(str(tmp / rec["file"])))

    real_files = [p for d in DEV for p in sorted((REAL / d / "images").iterdir())]
    b_edges = list(range(0, 201, 10)) + [256]
    bright = dict(cats=[f"{a}–{b}" for a, b in zip(b_edges, b_edges[1:])],
                  old=share(mean_grey(ROOT / "data/synth/train" / r["file"] for r in old[:3000]), b_edges),
                  new=share(mean_grey(ROOT / "data/synth3/train" / r["file"] for r in new[:3000]), b_edges),
                  real=share(mean_grey(real_files), b_edges))
    s_edges = [0, 6, 9, 13, 19, 28, 41, 60, 88, 130, 190, 420]
    real_w = []
    for d in DEV:
        for lf in (REAL / d / "labels").glob("*.txt"):
            plates = [v for v in (line.split() for line in lf.read_text().splitlines()) if v and v[1] != "-1"]
            if plates:
                h, w = cv2.imread(str(REAL / d / "images" / f"{lf.stem}.jpg"), cv2.IMREAD_GRAYSCALE).shape
                for v in plates:
                    q = np.float32(v[2:]).reshape(4, 2) * 416 / max(h, w)
                    real_w.append(float(np.linalg.norm((q[0] + q[1]) / 2 - (q[2] + q[3]) / 2)))
    width = lambda recs: [p["gap_px"] for r in recs for p in r["plates"]]
    size = dict(cats=[f"{a}–{b}" for a, b in zip(s_edges, s_edges[1:])], old=share(width(old), s_edges), new=share(width(new), s_edges), real=share(real_w, s_edges))

    r0, r1 = scores("regular"), scores("v3")
    tests = [("mixed_new", "blind/{}/mixed_new", "varied, blind"), ("GKD", "heldout/{}/ALL", "seen earlier"), ("qdu_damo", "blind/{}/qdu_damo", "one recording"),
             ("qdu_0507", "blind/{}/qdu_gimbal_0507", "one recording"), ("qdu_0509", "blind/{}/qdu_gimbal_0509", "one recording")]
    ap, rec = [], []
    for m in ("model1", "model2"):
        ap.append([dict(name=n, note=f"{r1[k.format(m) + '/0.5']['plates']:,} plates", old=r0[k.format(m) + "/0.5"]["ap"], new=r1[k.format(m) + "/0.5"]["ap"]) for n, k, _ in tests])
        a, b = r0[f"blind/{m}/mixed_new/0.5"], r1[f"blind/{m}/mixed_new/0.5"]
        groups = [("Type", "by_type", {"sentry": "Sentry", "1": "1", "3": "3"}), ("Light bars", "by_color", {"blue": "Blue", "red": "Red", "unlit": "Unlit"}),
                  ("Width in the image", "by_size", {"0-12": "Under 12 px", "12-30": "12–30 px", "30-80": "30–80 px", "80-1000": "Over 80 px"})]
        rec.append([dict(group=t, rows=[dict(name=lab, n=a[key][k][1], old=a[key][k][0] / a[key][k][1], new=b[key][k][0] / b[key][k][1]) for k, lab in names.items()])
                    for t, key, names in groups])
    head = [r["blind/model1/mixed_new/0.5"]["recall"] for r in (r0, r1)]
    data = dict(head=head, fx=[(e, t, c) for e, _, t, c in EFFECTS], bright=bright, size=size, ap=ap, rec=rec, abl=ablation_data())
    html = (Path(__file__).parent / "template.html").read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print("median brightness old/new/real:", *(round(float(np.median(v)), 1) for v in (mean_grey(ROOT / "data/synth/train" / r["file"] for r in old[:3000]),
          mean_grey(ROOT / "data/synth3/train" / r["file"] for r in new[:3000]), mean_grey(real_files))))
    print("wrote", OUT / "index.html")


def real_sheets(group="mixed_new", n=10):
    """Random frames of one group: original model's detections on top, new model's below."""
    import torch
    import eval_real as E
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = shared.ArmorDataset(str(REAL / group))
    order = np.random.default_rng(0).permutation(len(ds))
    frames = []
    for i in order:
        img, gt = ds[int(i)][:2]
        if (gt[:, 1] >= 0).any():
            frames.append((img, gt))
        if len(frames) == n:
            break
    for name in ("model1", "model2"):
        rows = []
        for run, title in (("regular", "original data"), ("v3", "new data")):
            model = E.load_model(classes[name], run, name, device)
            for img, gt in frames:
                with torch.no_grad():
                    det = model.decode(model(img[None].to(device)), 0.5)[0]
                pic = cv2.cvtColor((img.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
                pic = cv2.resize(pic, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
                gc = gt[:, 2:].reshape(-1, 4, 2)
                for p, q in zip(gt, gc):
                    box = cv2.boundingRect((q.numpy() * 1.5).astype(np.float32))
                    cv2.rectangle(pic, (box[0] - 6, box[1] - 6), (box[0] + box[2] + 6, box[1] + box[3] + 6), (255, 255, 255) if p[1] >= 0 else (120, 120, 120), 1)
                dc = det["corners"].cpu()
                iou = shared.box_iou(shared.corners_to_boxes(dc), shared.corners_to_boxes(gc)) if len(dc) else None
                for k in range(len(dc)):
                    ignored = any(float(iou[k, j]) >= 0.2 and gt[j, 1] < 0 for j in range(len(gc)))
                    hit = any(float(iou[k, j]) >= 0.5 and gt[j, 1] >= 0 for j in range(len(gc)))
                    colour = (90, 230, 90) if hit else (150, 150, 150) if ignored else (70, 70, 255)
                    cv2.polylines(pic, [(dc[k].numpy() * 1.5).round().astype(np.int32)], True, colour, 2, cv2.LINE_AA)
                cv2.putText(pic, title, (8, 616), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                rows.append(cv2.resize(pic, (380, 380), interpolation=cv2.INTER_AREA))
        half = n // 2                                        # original above new for each block of frames
        sheet = np.vstack([np.hstack(rows[a:a + half]) for a in (0, n, half, n + half)])
        bar = np.full((36, sheet.shape[1], 3), 25, np.uint8)
        cv2.putText(bar, f"{name}, {n} random {group} frames. White box: tested plate, grey: ignored. Outline green: correct, red: false alarm.", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        out = ROOT / "runs" / "v3" / f"real_before_after_{name}.jpg"
        cv2.imwrite(str(out), np.vstack([bar, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--real", action="store_true", help="draw detections on real frames instead (local only)")
    real_sheets() if p.parse_args().real else build()
