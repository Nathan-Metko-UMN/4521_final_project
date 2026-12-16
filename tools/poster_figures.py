"""Figures for the poster, drawn at their printed size (48 x 36 in poster, 200 dpi).

Usage (from the project root):
    .venv/Scripts/python.exe tools/poster_figures.py measure   # re-run the saved models on real dev footage -> runs/poster_real.json
    .venv/Scripts/python.exe tools/poster_figures.py losses    # -> Report_Poster/figures/loss_model1.png, loss_model2.png
    .venv/Scripts/python.exe tools/poster_figures.py bars      # -> Report_Poster/figures/bars_synth_vs_real.png

Which runs: Model 1 = model1_aug, Model 2 = model2_aug, both trained on the same version 7 images
with the same settings (runs v7, v7_seed1, v7_model2, v7_model2_seed1), so the two networks are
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
RUNS = {"Model 1": ["v7", "v7_seed1"], "Model 2": ["v7_model2", "v7_model2_seed1"]}
DPI = 200

# colours, checked with the dataviz palette validator (colour-blind and normal-vision separation)
TERMS = [("corner", "corners", "#257de0"), ("prob", "plate", "#f47230"),
         ("color", "colour", "#00b894"), ("type", "type", "#f2a600"), ("total", "total", "#404040")]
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
        if run in out:
            print(run, "already measured")
            continue
        name = ev.trained_model(run)
        model = ev.load_model(classes[name], run, name, device)
        stored = json.loads((ROOT / "runs" / run / "real_results.json").read_text())
        dets, plates = [], []
        for split in ("dev", "dev_mixed"):
            d_plain, p_split = [], []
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
                        dets += d1
                        p_split += p
            m, s = ev.summarise(d_plain, p_split, 0.5), stored[f"{split}/{name}/OURS/0.5"]
            if (m["tp"], m["fp"], m["plates"]) != (s["tp"], s["fp"], s["plates"]):
                sys.exit(f"{run} {split}: {m['tp']} {m['fp']} {m['plates']} differs from stored {s['tp']} {s['fp']} {s['plates']}")
            plates += p_split
        m = ev.summarise(dets, plates, 0.5)
        hit = [p for p in plates if p["score"] > 0.5]
        errs = np.concatenate([p["corner_err"] for p in hit])
        out[run] = dict(model=name, plates=m["plates"], tp=m["tp"], fp=m["fp"], f1=m["f1"], type_acc=m["type_acc"],
                        color_acc=m["color_acc"], pck3=float(np.mean(errs <= 3)), corner_err_median=float(np.median(errs)),
                        per_plate=[dict(width=p["width"], score=p["score"], color=p["color"], type=p["type"],
                                        color_ok=p.get("color_ok"), type_ok=p.get("type_ok"),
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
    for m, H in hist.items():
        fig, ax = plt.subplots(figsize=(900 / 72, 430 / 72))
        ep = [h["epoch"] + 1 for h in H]
        ends = []
        for k, label, col in TERMS:
            w = 3.5 if k == "total" else 2.6
            ax.plot(ep, [h[f"train_{k}"] for h in H], color=col, lw=w)
            ax.plot(ep, [h[f"val_{k}"] for h in H], color=col, lw=w, ls=(0, (4, 2.5)))
            ends.append([np.log10(H[-1][f"train_{k}"] * H[-1][f"val_{k}"]) / 2, label, k])
        # names at the line ends, pushed apart where lines finish close together (in log10 units)
        ends.sort()
        need = 0.21 * np.log10(hi / lo) / 2.9
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + need)
        at = transforms.blended_transform_factory(ax.transAxes, ax.transData)
        for y, label, k in ends:
            ax.text(1.012, 10 ** y, label, transform=at, va="center", fontsize=22, color=INK,
                    fontweight="bold" if k == "total" else "normal")
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(1, max(len(h) for h in hist.values()))
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (log scale)")
        ax.grid(axis="y", which="major", color=GRID, lw=1.2)
        ax.set_axisbelow(True)
        ax.set_title(f"{m}  ·  {RUN_LABEL[m]}", loc="left", fontsize=28, color=INK, pad=14)
        ax.plot([], [], color=INK2, lw=2.6, label="training")
        ax.plot([], [], color=INK2, lw=2.6, ls=(0, (4, 2.5)), label="validation (synthetic)")
        ax.legend(loc="upper right", ncol=2, fontsize=22, handlelength=2.6)
        fig.subplots_adjust(left=0.11, right=0.88, top=0.86, bottom=0.17)
        f = OUT / f"loss_{m.replace(' ', '').lower()}.png"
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
    fig, ax = plt.subplots(figsize=(900 / 72, 520 / 72))
    order = list(BARS)
    width, gap = 0.19, 0.02
    for i, key in enumerate(order):
        xs = np.arange(len(metrics)) + (i - 1.5) * (width + gap)
        ys = [val[(*key, k)] for k, _ in metrics]
        synthetic = key[1] == "synthetic"
        ax.bar(xs, ys, width, color=BARS[key], edgecolor="white" if synthetic else BARS[key], lw=0,
               hatch="//" if synthetic else None, label=f"{key[0]}, {key[1]}")
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=20, color=INK)
    ax.set_xticks(range(len(metrics)), [n for _, n in metrics], fontsize=26)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color=GRID, lw=1.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4, fontsize=21, handlelength=1.4, columnspacing=1.2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.11)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "bars_synth_vs_real.png"
    fig.savefig(f)
    plt.close(fig)
    print("wrote", f)
    for (m, s, k), v in sorted(val.items()):
        print(f"  {m:8s} {s:9s} {k:9s} {v:.3f}")


if __name__ == "__main__":
    {"measure": measure, "losses": losses, "bars": bars}[sys.argv[1]]()
