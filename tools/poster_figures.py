"""Figures for the poster, drawn at their printed size (48 x 36 in poster, 200 dpi).

Usage (from the project root):
    .venv/Scripts/python.exe tools/poster_figures.py measure   # re-run the saved models on real dev footage -> runs/poster_real.json
    .venv/Scripts/python.exe tools/poster_figures.py losses    # -> Report_Poster/figures/loss_model1.png, loss_model2.png
    .venv/Scripts/python.exe tools/poster_figures.py bars      # -> Report_Poster/figures/bars_synth_vs_real.png
    .venv/Scripts/python.exe tools/poster_figures.py confusion # -> Report_Poster/figures/confusion_{colour,type}_model{1,2}.png
    .venv/Scripts/python.exe tools/poster_figures.py widths    # -> Report_Poster/figures/width_recall.png, width_corner.png
    .venv/Scripts/python.exe tools/poster_figures.py versions  # -> Report_Poster/figures/versions.png (every data version, Model 1)
    .venv/Scripts/python.exe tools/poster_figures.py finetune  # -> Report_Poster/figures/finetune.png (from results/finetune_real.md)
Add the word `compact` to `losses` or `bars` for the small versions the poster's layout C uses
(`loss_model1_compact.png`, `loss_model2_compact.png`, 444 pt wide; `bars_synth_vs_real_compact.png`, 900 x 240 pt).
Add a data version to draw from other runs, e.g. `measure v11` then `bars v11`: Model 1 = runs/v11 and
v11_seed1, Model 2 = runs/v11_model2 and v11_model2_seed1 (both must exist). The default is v10,
the version the poster uses since 2026-12-16 (it was v7 before).

Which runs: Model 1 = model1_aug, Model 2 = model2_aug, both trained on the same version 10 images
with the same settings (runs v10, v10_seed1, v10_model2, v10_model2_seed1), so the two networks are
compared fairly. Bars are the mean of the two runs (seeds 0 and 1).

Synthetic = the synthetic validation images (val_metrics written at the end of training).
Real = the development footage (dev + dev_mixed), only images where every labelled plate is a
sentry, 1 or 3, with the round 3 list of unlabelled plates skipped. Confidence 0.5, a plate is
found when a box overlaps it by IoU >= 0.5: the same rules as tools/eval_real.py and as the
synthetic validation. PCK@3px = share of corners within 3 px (in the 416 x 416 input) of the label.

`measure` scores nothing new for choosing anything: it re-runs saved models on footage they were
already scored on, and stops if its totals differ from the stored scores. It is needed only
because the stored real scores have no PCK.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Report_Poster/figures"
REAL_FILE = ROOT / "runs/poster_real.json"
COMPACT = "compact" in sys.argv[2:]
VERSION = next((a for a in sys.argv[2:] if a != "compact"), "v10")
RUNS = {"Model 1": [VERSION, f"{VERSION}_seed1"], "Model 2": [f"{VERSION}_model2", f"{VERSION}_model2_seed1"]}
COLOR_LABELS, TYPE_LABELS = ["blue", "red", "unlit"], ["sentry", "1", "3"]      # model ids 0, 1, 2
DPI = 200

# colours, checked with the dataviz palette validator (colour-blind and normal-vision separation)
TERMS = [("corner", "corners", "#257de0"), ("prob", "plate", "#f47230"),
         ("color", "color", "#00b894"), ("type", "type", "#f2a600"), ("total", "total", "#404040")]
BARS = {("Model 1", "synthetic"): "#6aabf1", ("Model 1", "real"): "#1757ac",
        ("Model 2", "synthetic"): "#f59a5f", ("Model 2", "real"): "#b94a0c"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    cloud = Path.home() / "AppData/Local/Microsoft/FontCache/4/CloudFonts/Aptos"     # the poster's font, from Office
    for f in cloud.glob("*.ttf"):
        fm.fontManager.addfont(str(f))
    family = "Aptos" if any(f.name == "Aptos" for f in fm.fontManager.ttflist) else "Calibri"
    plt.rcParams.update({"font.family": family, "font.size": 22, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
                         "legend.frameon": False, "savefig.dpi": DPI})
    return plt


# ---- measure ----------------------------------------------------------------------------------
def measure():
    import torch
    sys.path.insert(0, str(ROOT / "tools"))
    import eval_real as ev
    shared, classes = ev.load_version("regular")
    unl = json.loads((ev.REAL / "unlabelled_plates.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = json.loads(REAL_FILE.read_text()) if REAL_FILE.exists() else {}
    for run in sum(RUNS.values(), []):
        if run in out and "color_pred" in out[run]["per_plate"][0]:      # older entries lack the predictions
            print(run, "already measured")
            continue
        name = ev.trained_model(run)
        model = ev.load_model(classes[name], run, name, device)
        stored = json.loads((ROOT / "runs" / run / "real_results.json").read_text())
        dets, plates = [], []
        for split in ("dev", "dev_mixed"):
            d_plain, d_unl, p_split = [], [], []
            for g in ev.SPLITS[split]:
                frames = iter(Path(f).stem for f in shared.ArmorDataset(str(ev.REAL / g)).images)
                for imgs, gts in shared.make_loader(str(ev.REAL / g), batch_size=16):
                    with torch.no_grad():
                        found = model.decode(model(imgs.to(device)), 0.02)
                    for det, gt in zip(found, gts):
                        key = f"{g}/{next(frames)}"
                        if not ev.only_ours(gt):
                            continue
                        d0, p = ev.match_frame(shared, det, gt)
                        d1, _ = ev.match_frame(shared, det, gt, unl.get(key, ()))
                        d_plain += d0
                        d_unl += d1
                        p_split += p
            dets += d_unl
            # the totals must equal the stored scores. Runs up to version 9 stored the plain score ("dev"), later runs
            # the score with boxes on unlabelled real plates skipped ("dev+unl"); each is checked against its own kind.
            checked = 0
            for tag, d in ((split, d_plain), (f"{split}+unl", d_unl)):
                s = stored.get(f"{tag}/{name}/OURS/0.5")
                if s is None:
                    continue
                m = ev.summarise(d, p_split, 0.5)
                if (m["tp"], m["fp"], m["plates"]) != (s["tp"], s["fp"], s["plates"]):
                    sys.exit(f"{run} {tag}: {m['tp']} {m['fp']} {m['plates']} differs from stored {s['tp']} {s['fp']} {s['plates']}")
                checked += 1
            if not checked:
                sys.exit(f"{run} {split}: no stored score to check against")
            plates += p_split
        m = ev.summarise(dets, plates, 0.5)
        hit = [p for p in plates if p["score"] > 0.5]
        errs = np.concatenate([p["corner_err"] for p in hit])
        out[run] = dict(model=name, plates=m["plates"], tp=m["tp"], fp=m["fp"], f1=m["f1"], type_acc=m["type_acc"],
                        color_acc=m["color_acc"], pck3=float(np.mean(errs <= 3)), corner_err_median=float(np.median(errs)),
                        per_plate=[dict(width=p["width"], score=p["score"], color=p["color"], type=p["type"],
                                        color_ok=p.get("color_ok"), type_ok=p.get("type_ok"),
                                        color_pred=p.get("color_pred"), type_pred=p.get("type_pred"),
                                        corner_err=[float(e) for e in p["corner_err"]] if "corner_err" in p else None)
                                   for p in plates])
        print(f"{run}: plates {m['plates']}  F1 {m['f1']:.3f}  type {m['type_acc']:.3f}  PCK@3 {out[run]['pck3']:.3f}  (totals match stored scores)")
        REAL_FILE.write_text(json.dumps(out))


# ---- losses -----------------------------------------------------------------------------------
def losses():
    plt = style()
    from matplotlib import transforms
    from matplotlib.ticker import FuncFormatter
    hist = {m: json.loads((ROOT / "runs" / runs[0] / f"{json_name(runs[0])}_results.json").read_text())["history"]
            for m, runs in RUNS.items()}
    vals = [h[f"{s}_{k}"] for H in hist.values() for h in H for k, _, _ in TERMS for s in ("train", "val")]
    lo, hi = min(vals) * 0.7, max(vals) * 1.4                   # the same y-axis for both models
    OUT.mkdir(parents=True, exist_ok=True)
    # compact: 444 x 208 pt, two side by side in one poster column; text and lines sized for that
    size, F, W = ((444, 208), dict(end=13, title=16, legend=12, tick=12), 0.6) if COMPACT else ((900, 430), dict(end=22, title=28, legend=22, tick=22), 1.0)
    for m, H in hist.items():
        fig, ax = plt.subplots(figsize=(size[0] / 72, size[1] / 72))
        ep = [h["epoch"] + 1 for h in H]
        ends = []
        for k, label, col in TERMS:
            w = (3.5 if k == "total" else 2.6) * W
            ax.plot(ep, [h[f"train_{k}"] for h in H], color=col, lw=w)
            ax.plot(ep, [h[f"val_{k}"] for h in H], color=col, lw=w, ls=(0, (4, 2.5)))
            ends.append([np.log10(H[-1][f"train_{k}"] * H[-1][f"val_{k}"]) / 2, label, k])
        # names at the line ends, pushed apart where lines finish close together (in log10 units)
        ends.sort()
        need = (0.27 if COMPACT else 0.21) * np.log10(hi / lo) / 2.9
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + need)
        at = transforms.blended_transform_factory(ax.transAxes, ax.transData)
        for y, label, k in ends:
            ax.text(1.012, 10 ** y, label, transform=at, va="center", fontsize=F["end"], color=INK,
                    fontweight="bold" if k == "total" else "normal")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(1, max(len(h) for h in hist.values()))
        ax.set_xlabel("epoch", fontsize=F["tick"], labelpad=1 if COMPACT else 4)
        ax.set_ylabel("loss (log scale)", fontsize=F["tick"])
        ax.tick_params(labelsize=F["tick"])
        ax.grid(axis="y", which="major", color=GRID, lw=1.2 * W)
        ax.set_axisbelow(True)
        ax.set_title(f"{m}  ·  {RUN_LABEL[m]}", loc="left", fontsize=F["title"], color=INK, pad=5 if COMPACT else 14)
        ax.plot([], [], color=INK2, lw=2.6 * W, label="training")
        ax.plot([], [], color=INK2, lw=2.6 * W, ls=(0, (4, 2.5)), label="validation (synthetic)")
        ax.legend(loc="upper right", ncol=2, fontsize=F["legend"], handlelength=2.6, borderaxespad=0.1, columnspacing=1.0)
        if COMPACT:
            fig.subplots_adjust(left=0.125, right=0.86, top=0.88, bottom=0.2)
        else:
            fig.subplots_adjust(left=0.11, right=0.88, top=0.86, bottom=0.17)
        f = OUT / f"loss_{m.replace(' ', '').lower()}{'_compact' if COMPACT else ''}.png"
        fig.savefig(f)
        plt.close(fig)
        print("wrote", f)


RUN_LABEL = {"Model 1": "heatmap detector", "Model 2": "grid detector"}


def json_name(run):
    return "model2_aug" if "model2" in run else "model1_aug"


# ---- bars -------------------------------------------------------------------------------------
def bars():
    plt = style()
    real = json.loads(REAL_FILE.read_text())
    metrics = [("f1", "F1"), ("type_acc", "type accuracy"), ("pck3", "PCK @ 3 px")]
    val = {}
    for m, runs in RUNS.items():
        syn = [json.loads((ROOT / "runs" / r / f"{json_name(r)}_results.json").read_text())["val_metrics"] for r in runs]
        for k, _ in metrics:
            val[(m, "synthetic", k)] = float(np.mean([s[k] for s in syn]))
            val[(m, "real", k)] = float(np.mean([real[r][k] for r in runs]))
    fig, ax = plt.subplots(figsize=(900 / 72, (240 if COMPACT else 520) / 72))
    order = list(BARS)
    width, gap = 0.19, 0.02
    for i, key in enumerate(order):
        xs = np.arange(len(metrics)) + (i - 1.5) * (width + gap)
        ys = [val[(*key, k)] for k, _ in metrics]
        synthetic = key[1] == "synthetic"
        ax.bar(xs, ys, width, color=BARS[key], edgecolor="white" if synthetic else BARS[key], lw=0,
               hatch="//" if synthetic else None, label=f"{key[0]}, {key[1]}")
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=18 if COMPACT else 20, color=INK)
    ax.set_xticks(range(len(metrics)), [n for _, n in metrics], fontsize=22 if COMPACT else 26)
    ax.tick_params(axis="x", length=0, pad=4 if COMPACT else 10)
    ax.set_ylim(0, 1.2 if COMPACT else 1.12)
    ax.set_yticks([0, 0.5, 1.0] if COMPACT else [0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    if COMPACT:
        ax.tick_params(axis="y", labelsize=17)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=4, fontsize=18, handlelength=1.4, columnspacing=1.2)
        fig.subplots_adjust(left=0.06, right=0.995, top=0.8, bottom=0.14)
    else:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4, fontsize=21, handlelength=1.4, columnspacing=1.2)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.11)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / ("bars_synth_vs_real_compact.png" if COMPACT else "bars_synth_vs_real.png")
    fig.savefig(f)
    plt.close(fig)
    print("wrote", f)
    for (m, s, k), v in sorted(val.items()):
        print(f"  {m:8s} {s:9s} {k:9s} {v:.3f}")


# ---- confusion --------------------------------------------------------------------------------
def confusion():
    """One 3 x 3 matrix per model and task, on real footage, plates found only (confidence > 0.5).
    Cell = % of the found plates of that true class given that predicted class, averaged over the
    two runs; each row sums to 100. n = found plates of that class (average of the two runs)."""
    plt = style()
    real = json.loads(REAL_FILE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for m, runs in RUNS.items():
        for key, names, word in (("color", COLOR_LABELS, "colour"), ("type", TYPE_LABELS, "type")):
            k = len(names)
            pct, found = [], np.zeros(k)
            for r in runs:
                recs = real[r]["per_plate"]
                if "color_pred" not in recs[0]:
                    sys.exit(f"{r}: no predictions stored, run `measure {VERSION}` first")
                c = np.zeros((k, k))
                for p in recs:
                    if p["score"] > 0.5:
                        c[p[key], p[f"{key}_pred"]] += 1
                found += c.sum(1) / len(runs)
                pct.append(100 * c / np.maximum(c.sum(1, keepdims=True), 1))
            P = np.mean(pct, axis=0)
            fig, ax = plt.subplots(figsize=(300 / 72, 300 / 72))
            ax.imshow(P, cmap="Blues", vmin=0, vmax=100)
            for i in range(k):
                for j in range(k):
                    v = P[i, j]
                    txt = "-" if found[i] == 0 else "0" if v == 0 else "100" if v == 100 else f"{v:.1f}"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=21,
                            color="white" if v > 55 else INK)
            ax.set_xticks(range(k), names, fontsize=19)
            ax.set_yticks(range(k), [f"{n}\nn={f:.0f}" for n, f in zip(names, found)], fontsize=17)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlabel("predicted", fontsize=19, color=INK2)
            ax.set_ylabel("true", fontsize=19, color=INK2)
            fig.subplots_adjust(left=0.27, right=0.98, top=0.98, bottom=0.2)
            f = OUT / f"confusion_{word}_{m.replace(' ', '').lower()}.png"
            fig.savefig(f)
            plt.close(fig)
            print("wrote", f)
            for n, row, cnt in zip(names, P, found):
                print(f"  {m} {word:6s} true {n:6s} n={cnt:6.1f}  " + "  ".join(f"{v:5.1f}" for v in row))


# ---- widths -----------------------------------------------------------------------------------
WIDTH_EDGES = [0, 12, 16, 24, 32, 48, 64, 96, 10000]        # plate width in the 416 x 416 input
LINES = {"Model 1": "#1757ac", "Model 2": "#b94a0c"}         # the "real" colours of the bar chart


def widths():
    """Recall and median corner error by plate width on real footage, the mean of the two runs.
    The first bin starts at 0 because only 13 plates are under 8 px."""
    plt = style()
    real = json.loads(REAL_FILE.read_text())
    bins = list(zip(WIDTH_EDGES, WIDTH_EDGES[1:]))
    names = [f"< {b}" if a == 0 else f"{a}+" if b == 10000 else f"{a}-{b}" for a, b in bins]
    res, n = {}, None
    for m, runs in RUNS.items():
        rec, err = [], []
        for r in runs:
            P = real[r]["per_plate"]
            w = np.array([p["width"] for p in P])
            idx = [[i for i in range(len(P)) if a <= w[i] < b] for a, b in bins]
            n = [len(i) for i in idx]
            rec.append([np.mean([P[i]["score"] > 0.5 for i in ii]) for ii in idx])
            err.append([np.median([e for i in ii if P[i]["score"] > 0.5 for e in P[i]["corner_err"]]) for ii in idx])
        res[m] = (np.mean(rec, 0), np.mean(err, 0))
    x = np.arange(len(bins))
    ticks = [f"{a}\nn={k}" for a, k in zip(names, n)]
    OUT.mkdir(parents=True, exist_ok=True)
    for which, ylabel, fname in ((0, "recall", "width_recall.png"),
                                 (1, "median corner error (px)", "width_corner.png")):
        fig, ax = plt.subplots(figsize=(900 / 72, 420 / 72))
        for m, col in LINES.items():
            ax.plot(x, res[m][which], color=col, lw=3, marker="o", ms=10, mec="white", mew=2, label=m, zorder=3)
        if which == 0:
            ax.set_ylim(0, 1.05)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        else:
            top = max(max(v[1]) for v in res.values())
            ax.set_ylim(0, max(4.5, top * 1.15))
            ax.axhline(3, color=INK2, lw=1.6, ls=(0, (4, 3)), zorder=2)
            ax.text(-0.3, 3.08, "3 px (the PCK limit)", color=INK2, fontsize=19, va="bottom")
        ax.set_xticks(x, ticks, fontsize=18)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.set_xlim(-0.4, len(bins) - 0.6)
        ax.set_xlabel("plate width (px, in the 416 x 416 input)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=1.2)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right" if which == 0 else "upper left", ncol=2, fontsize=21, handlelength=1.8)
        fig.subplots_adjust(left=0.1, right=0.98, top=0.96, bottom=0.27)
        f = OUT / fname
        fig.savefig(f)
        plt.close(fig)
        print("wrote", f)
    for m, (r, e) in res.items():
        print(f"  {m}: recall " + " ".join(f"{v:.2f}" for v in r) + "  | median err " + " ".join(f"{v:.2f}" for v in e))


# ---- versions ---------------------------------------------------------------------------------
# One row per data version, Model 1 only (the only model trained on every version). What each version added is in
# EXPERIMENTS.md, "Generator versions" and the sections "Version 7" to "Version 11".
# Two groups, because the training recipe changed once: versions 1 to 6 were trained for 10 epochs (model1), versions
# 6 to 11 for up to 40 epochs with random color and scale changes (model1_aug). Version 6 is in both, so the step
# between the groups is the recipe and every other step is the data (version 7 also adds random tilt in training).
# Score = the poster's real-footage score: development footage (dev + dev_mixed), images with only our three plate
# types, boxes on unlabelled real plates skipped, confidence 0.5. Runs without that score yet are scored with
#   python tools/eval_real.py score --run <run> --split dev --models <model> --unlabelled   (and --split dev_mixed)
VERSION_ROWS = [
    ("Trained for 10 epochs", [
        ("1", "exposure and bloom only", "model1", ["regular"]),
        ("2", "+ arena light, distractor lights, blur, plate pairs", "model1", ["v2_all"]),
        ("3", "+ lookalikes; plates too small to read left out", "model1", ["v3"]),
        ("4", "plate sizes follow one smooth spread", "model1", ["v4"]),
        ("5", "+ mounting angles, dark frames, worn stickers", "model1", ["v5"]),
        ("6", "+ whole robots, balls on the floor", "model1", ["v6"])]),
    ("Up to 40 epochs, with random color and scale changes", [
        ("6", "same images, new training recipe", "model1_aug", ["v6_long", "v6_long_seed1"]),
        ("7", "+ very dark images; random tilt in training", "model1_aug", ["v7", "v7_seed1"]),
        ("8", "+ other icons, lamp rows, plate-free images", "model1_aug", ["v8", "v8_seed1"]),
        ("9", "+ referee-system lights on the robots", "model1_aug", ["v9", "v9_seed1"]),
        ("10", "fewer unlit plates, only readable ones", "model1_aug", ["v10", "v10_seed1"]),
        ("11", "+ clutter behind the robots, team-color lights", "model1_aug", ["v11", "v11_seed1"])]),
]
POSTER_VERSION = "10"


def version_score(run, name):
    stored = json.loads((ROOT / "runs" / run / "real_results.json").read_text())
    tp = fp = plates = 0
    for split in ("dev+unl", "dev_mixed+unl"):
        key = f"{split}/{name}/OURS/0.5"
        if key not in stored:
            sys.exit(f"{run}: no {key} score yet (see the comment above VERSION_ROWS)")
        tp, fp, plates = tp + stored[key]["tp"], fp + stored[key]["fp"], plates + stored[key]["plates"]
    return dict(f1=2 * tp / (2 * tp + fp + plates - tp), found=tp / plates, fp=fp, plates=plates)


def versions():
    plt = style()
    rows, y = [], 0.0
    for group, items in VERSION_ROWS:
        rows.append((y, group, None))
        y += 0.82
        for v, what, name, runs in items:
            rows.append((y, (v, what), [version_score(r, name) for r in runs]))
            y += 1
        y += 0.3
    height = 27 * (y - 0.3) + 44
    fig, ax = plt.subplots(figsize=(900 / 72, height / 72))
    X0, X1 = 0.0, 1.0
    for yy, label, scores in rows:
        if scores is None:
            ax.text(-1.585, yy, label, va="center", ha="left", fontsize=18, color=INK2, style="italic")
            continue
        f1 = float(np.mean([s["f1"] for s in scores]))
        bold = "bold" if label[0] == POSTER_VERSION and len(scores) > 1 else "normal"
        ax.barh(yy, f1, 0.66, color="#1757ac", lw=0)
        if len(scores) > 1:                                    # the single runs, where there are two
            ax.plot([s["f1"] for s in scores], [yy] * len(scores), "o", ms=6.5, mfc="white", mec=INK, mew=1.4, zorder=3)
        ax.text(-1.585, yy, label[0], va="center", ha="left", fontsize=20, color=INK, fontweight="bold")
        ax.text(-1.47, yy, label[1], va="center", ha="left", fontsize=19, color=INK, fontweight=bold)
        ax.text(max(s["f1"] for s in scores) + 0.04, yy, f"{f1:.2f}", va="center", ha="left", fontsize=19, color=INK, fontweight=bold)
        ax.text(1.36, yy, f"{100 * np.mean([s['found'] for s in scores]):.0f}%", va="center", ha="right", fontsize=19, color=INK)
        ax.text(1.62, yy, f"{np.mean([s['fp'] for s in scores]):g}", va="center", ha="right", fontsize=19, color=INK)
        print(f"  version {label[0]:>2s} {'+'.join(r for r in next(i[3] for g in VERSION_ROWS for i in g[1] if (i[0], i[1]) == label)):22s} "
              f"F1 {f1:.3f} ({', '.join(f'{s['f1']:.3f}' for s in scores)})  found {100 * np.mean([s['found'] for s in scores]):.1f}%  "
              f"false alarms {np.mean([s['fp'] for s in scores]):.1f}  plates {scores[0]['plates']}")
    for x, t, ha in ((0.012, "F1 on real footage", "left"), (1.36, "found", "right"), (1.62, "false", "right")):
        ax.text(x, -0.75, t, va="center", ha=ha, fontsize=18, color=INK2)
    ax.axvline(0, color=INK2, lw=1.2)
    ax.set_xlim(-1.6, 1.64)
    ax.set_ylim(y - 0.3 - 0.4, -1.2)
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "versions.png"
    fig.savefig(f)
    plt.close(fig)
    print("wrote", f, f"({900} x {height:.0f} pt)")


# ---- finetune ---------------------------------------------------------------------------------
# Synthetic only, real only, and synthetic then real, Model 1, on mixed_new: TEST footage that none of the three was
# trained on (results/finetune_real.md, written by tools/finetune_real.py score; two-run averages). The real images are
# 1,084 development images. Synthetic only and synthetic-then-real are version 10; the real-only runs use no synthetic
# images, so they have no version.
FINETUNE_ROWS = [("Synthetic only", ["v10", "v10_seed1"]), ("Real only (1,084 images)", ["real_only", "real_only_seed1"]),
                 ("Synthetic, then real", ["ft_v10", "ft_v10_seed1"])]


def finetune():
    plt = style()
    table = {}
    for line in (ROOT / "results/finetune_real.md").read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) == 7 and c[1] == "mixed_new":
            table[c[0]] = dict(plates=int(c[3]), found=float(c[5].rstrip("%")), fp=int(c[6]))
    fig, ax = plt.subplots(figsize=(900 / 72, 126 / 72))
    for i, (label, runs) in enumerate(FINETUNE_ROWS):
        found, fp = np.mean([table[r]["found"] for r in runs]), np.mean([table[r]["fp"] for r in runs])
        ax.barh(i, found, 0.66, color="#1757ac", lw=0)
        ax.plot([table[r]["found"] for r in runs], [i] * len(runs), "o", ms=6.5, mfc="white", mec=INK, mew=1.4, zorder=3)
        ax.text(-98, i, label, va="center", ha="left", fontsize=20, color=INK)
        ax.text(max(table[r]["found"] for r in runs) + 4, i, f"{found:.1f}% found, {fp:g} false alarms", va="center", ha="left", fontsize=19, color=INK)
        print(f"  {label:26s} found {found:.2f}% ({', '.join(str(table[r]['found']) for r in runs)})  false alarms {fp:.1f}  plates {table[runs[0]]['plates']}")
    ax.axvline(0, color=INK2, lw=1.2)
    ax.set_xlim(-100, 190)
    ax.set_ylim(len(FINETUNE_ROWS) - 0.5, -0.5)
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    f = OUT / "finetune.png"
    fig.savefig(f)
    plt.close(fig)
    print("wrote", f)


if __name__ == "__main__":
    if sys.argv[1] in ("versions", "finetune"):
        {"versions": versions, "finetune": finetune}[sys.argv[1]]()
        sys.exit()
    missing = [r for r in sum(RUNS.values(), []) if not (ROOT / "runs" / r / f"{json_name(r)}_best.pt").exists()]
    if missing:
        sys.exit(f"not trained yet: {', '.join(missing)}")
    {"measure": measure, "losses": losses, "bars": bars, "confusion": confusion, "widths": widths}[sys.argv[1]]()
