"""Training graphs and confusion matrices for every finished run, as PNG files.

Usage (from the project root):
    .venv_yolo/Scripts/python.exe tools/charts.py count    # run the models, count the mix-ups -> runs/confusion.json
    .venv/Scripts/python.exe tools/charts.py draw          # -> figures/charts/*.png

count skips what it has already counted, so after a new run only that run is added. It needs
.venv_yolo only for the YOLO runs. It scores nothing new: same frames, same threshold (0.5) and
same matching as tools/eval_real.py, and it stops if a total differs from the stored score. The charts and results/real_scores.md use
only the real images where every labelled plate is a sentry, 1 or 3.

Reading a confusion matrix: each row is a real plate, each column what the model said.
"missed" = no box on that plate. The last row holds false alarms: boxes where there is no plate.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import numpy as np  # noqa: E402

COUNTS, OUT = ROOT / "runs/confusion.json", ROOT / "figures/charts"
VERSIONS = [("regular", "1, original", "synth"), ("v2_all", "2", "synth2"), ("v3", "3", "synth3"),
            ("v4", "4, current", "synth4"), ("v5", "5, rejected", "synth5"), ("v6", "6, rejected", "synth6")]
ABLATION = [("repeat_1", "all effects, repeat 1"), ("repeat_2", "all effects, repeat 2"), ("no_light", "no arena light"),
            ("no_distractors", "no distractors"), ("no_body", "no robot body"), ("no_blur", "no blur"), ("no_size", "no size range"),
            ("no_pairs", "no plate pairs"), ("no_legible", "no legible limit"), ("no_lookalikes", "no lookalikes")]
YOLO = [("yolo26n_scratch_v4", "YOLO26 nano,\nfrom scratch, v4"), ("yolo26n_v4", "YOLO26 nano,\npretrained, v4"),
        ("yolo26s_v4", "YOLO26 small,\npretrained, v4"), ("yolo26n_v6", "YOLO26 nano,\npretrained, v6")]
MODELS = {"model1": "Model 1", "model2": "Model 2", "model1_large": "Model 1 Large", "model1_aug": "Model 1 Aug",
          "model1_large_aug": "Model 1 Large Aug", "model2_aug": "Model 2 Aug"}
NAMES = {"type": ["sentry", "1", "3"], "color": ["blue", "red", "unlit"]}


# ---- count ----------------------------------------------------------------------------------
def jobs():
    """(run, model, footage) for every finished run and the footage it was scored on."""
    out = []
    for run, _, data in VERSIONS + [(f"ablation/{r}", "", "") for r, _ in ABLATION] + [(r, "", "") for r in ("v6_seed1", "v7", "v7_seed1", "v6_long", "v6_long_seed1", "v7_more_lr0.0003", "v7_more_lr0.0003_seed1",
            "v7_large", "v7_large_seed1", "v7_model2", "v7_model2_seed1", "v8", "v8_seed1")]:
        for m in MODELS:
            if (ROOT / "runs" / run / f"{m}_results.json").exists():           # written when training is finished
                out += [(run, m, s) for s in ("dev", "dev_mixed")]
                if run in ("regular", "v3") and m in ("model1", "model2"):
                    out += [(run, m, s) for s in ("blind", "heldout")]
                if run in ("v4", "v6"):
                    out.append((run, m, data))
    for run, _ in YOLO:
        if (ROOT / "runs" / run / "compare.json").exists():
            out += [(run, "yolo", s) for s in ("dev", "dev_mixed", "synth6" if run.endswith("v6") else "synth4")]
    return out


def stored(run, model, footage):
    """The (found, false alarms, plates) already on record, or None."""
    for file, split in (("real_results.json", footage), ("compare.json", "synthetic val" if footage.startswith("synth") else footage)):
        path = ROOT / "runs" / run / file
        m = json.loads(path.read_text()).get(f"{split}/{model}/ALL/0.5") if path.exists() else None
        if m:
            return m["tp"], m["fp"], m["plates"]
    return None


def mix_ups(shared, det, gt, table):
    """Add one frame to the tables. Same matching rules as eval_real.match_frame."""
    boxes, dc, gc = shared.corners_to_boxes, det["corners"].cpu(), gt[:, 2:].reshape(-1, 4, 2)
    iou = shared.box_iou(boxes(dc), boxes(gc)).numpy() if len(dc) and len(gc) else np.zeros((len(dc), len(gc)))
    tested, used = (gt[:, 1] >= 0).tolist(), set()
    for d in det["score"].argsort(descending=True).tolist():
        if det["score"][d] <= 0.5:
            break
        said = dict(type=int(det["type"][d]), color=int(det["color"][d]))
        cand = [(iou[d, g], g) for g in range(len(gc)) if tested[g] and g not in used and iou[d, g] >= 0.5]
        if cand:
            g = max(cand)[1]
            used.add(g)
            table["type"][int(gt[g, 1])][said["type"]] += 1
            table["color"][int(gt[g, 0])][said["color"]] += 1
        elif not any(not tested[g] and iou[d, g] >= 0.2 for g in range(len(gc))):
            for k in table:
                table[k][3][said[k]] += 1
    for g in range(len(gc)):
        if tested[g] and g not in used:
            table["type"][int(gt[g, 1])][3] += 1
            table["color"][int(gt[g, 0])][3] += 1


def blank():
    return dict(type=[[0] * 4 for _ in range(4)], color=[[0] * 4 for _ in range(4)])


def count():
    import torch

    import eval_real as E
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    done = json.loads(COUNTS.read_text()) if COUNTS.exists() else {}
    todo = [j for j in jobs() if "|".join(j) not in done]
    for footage in sorted({j[2] for j in todo}):
        nets, tables = {}, {}
        for run, model, f in todo:
            if f != footage:
                continue
            if model == "yolo":
                from yolo_compare import Yolo
                nets[run, model] = Yolo(run, shared)
            else:
                net = E.load_model(classes[model], run, model, device)
                nets[run, model] = lambda x, net=net: net.decode(net(x.to(device)), 0.02)
            tables[run, model] = dict(every=blank(), ours=blank(), dets=[], plates=[])
        folders = [ROOT / "data" / footage / "val"] if footage.startswith("synth") else [E.REAL / g for g in E.SPLITS[footage]]
        print(footage, len(nets), "models", flush=True)
        for folder in folders:
            for images, labels in shared.make_loader(str(folder), batch_size=16):
                for key, net in nets.items():
                    with torch.no_grad():
                        found = net(images)
                    for det, gt in zip(found, labels):
                        t = tables[key]
                        mix_ups(shared, det, gt, t["every"])
                        if E.only_ours(gt):
                            mix_ups(shared, det, gt, t["ours"])
                            d, p = E.match_frame(shared, det, gt)
                            t["dets"] += d
                            t["plates"] += p
        for (run, model), t in tables.items():
            a = np.array(t["every"]["type"])
            got, want = (int(a[:3, :3].sum()), int(a[3].sum()), int(a[:3].sum())), stored(run, model, footage)
            print(f"  {run:24s} {model:12s} found {got[0]} false alarms {got[1]} plates {got[2]}  "
                  + ("same as stored" if got == want else f"STORED {want}"), flush=True)
            assert want is None or max(abs(g - w) for g, w in zip(got, want)) <= 1, "totals differ from the stored score"
            done["|".join((run, model, footage))] = dict(t["ours"], ap=E.average_precision(t["dets"], len(t["plates"])))
        COUNTS.write_text(json.dumps(done))


def table(counts):
    """results/real_scores.md: every run on the images that only show our plates."""
    rows = []
    names = [(r, f"images version {n.split(',')[0]}") for r, n, _ in VERSIONS] + [("v6_seed1", "images version 6, second seed"),
        ("v7", "version 7: tilt, very dark images, 40 epochs"), ("v7_seed1", "version 7, second seed"),
        ("v6_long", "version 6, 40 epochs (MSI)"), ("v6_long_seed1", "version 6, 40 epochs, second seed (MSI)"),
        ("v7_more_lr0.0003", "version 7 + 20 epochs at lr 0.0003 (MSI)"), ("v7_more_lr0.0003_seed1", "version 7 + 20 epochs at lr 0.0003, second seed (MSI)"),
        ("v7_large", "version 7 images (MSI)"), ("v7_large_seed1", "version 7 images, second seed (MSI)"),
        ("v7_model2", "version 7 images (MSI)"), ("v7_model2_seed1", "version 7 images, second seed (MSI)"),
        ("v8", "version 8: other icons, lamps, plate-free images"), ("v8_seed1", "version 8, second seed")]
    names += [(f"ablation/{r}", f"version 3, {n}") for r, n in ABLATION] + [(r, n.replace("\n", " ")) for r, n in YOLO]
    for run, name in names:
        for m in (*MODELS, "yolo"):
            got = [counts.get("|".join((run, m, s))) for s in ("dev", "dev_mixed")]
            if all(got):
                t = np.sum([g["type"] for g in got], 0)
                c = np.sum([g["color"] for g in got], 0)
                rows.append((np.mean([g["ap"] for g in got]), f"| {MODELS.get(m, 'YOLO26')} | {name} | {got[0]['ap']:.3f} | {got[1]['ap']:.3f} | "
                             f"**{np.mean([g['ap'] for g in got]):.3f}** | {t[:3, :3].sum()} of {t[:3].sum()} | {t[3].sum()} | {c[1, 0]} of {c[1].sum()} |"))
    out = ROOT / "results/real_scores.md"
    out.write_text("""# Scores on real footage, only images with our plates

Made by `tools/charts.py draw`. Only images where every labelled plate is a sentry, 1 or 3 are
used: 1,348 of 3,662 development images. AP is average precision, 1 is perfect. Counts are at
confidence 0.5. Best first. Development footage: it guided choices, so it is not a clean test.

| Model | Trained on | dev AP | dev_mixed AP | Average | Plates found | False alarms | Red called blue |
|---|---|---|---|---|---|---|---|
""" + "\n".join(r for _, r in sorted(rows, key=lambda r: -r[0])) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(ROOT))


# ---- draw -----------------------------------------------------------------------------------
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
TRAIN, VAL = "#257de0", "#f47230"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#bbbbbb", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlesize": 11, "axes.titlecolor": INK, "savefig.facecolor": "white"})
    return plt


def header(fig, title, note):
    """Title and note at a fixed distance from the top, whatever the figure's height."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.10 / h, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.46 / h, note, fontsize=10, color=SOFT, va="top", linespacing=1.4)


def save(plt, fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT))


def history(run, model, part="total"):
    path = ROOT / "runs" / run / f"{model}_results.json"
    if not path.exists():
        return None
    h = json.loads(path.read_text())["history"]
    return tuple([e[s][part] if s in e else e[f"{s}_{part}"] for e in h] for s in ("train", "val"))


def curve(ax, train, val, kept, ticks=(1, 2, 5, 10)):
    x = range(1, len(train) + 1)
    ax.plot(x, train, color=TRAIN, lw=2, label="training images")
    ax.plot(x, val, color=VAL, lw=2, label="validation images (synthetic, not trained on)")
    ax.plot([kept + 1], [val[kept]], "o", ms=8, color=VAL, mec="white", mew=2, label="epoch kept")
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks([1, 4, 7, 10])
    ax.set_xlim(0.6, len(train) + 0.4)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curves(plt, name, title, note, panels, cols, part="total", ylim=(0.17, 26), ticks=(0.5, 1, 2, 5, 10), w=2.55, rh=2.45):
    """panels: list of (panel title, run, model, part or None)."""
    rows = -(-len(panels) // cols)
    H = rows * rh + 1.75
    fig, axes = plt.subplots(rows, cols, figsize=(cols * w + 0.5, H), sharex=True, sharey=True, squeeze=False)
    for ax, (head, run, model, p) in zip(axes.flat, panels):
        train, val = history(run, model, p or part)
        curve(ax, train, val, int(np.argmin(history(run, model)[1])), ticks)
        ax.set_ylim(*ylim)
        ax.set_title(head, loc="left")
        low, high = sorted((val[-1], train[-1]))                   # the higher line gets its number above, the lower below
        ax.annotate(f"{high:.2g}", (10, high), (0, 7), textcoords="offset points", ha="right", fontsize=9, color=INK)
        ax.annotate(f"{low:.2g}", (10, low), (0, -15), textcoords="offset points", ha="right", fontsize=9, color=INK)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("loss (log scale)")
    header(fig, title, note)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 1 - 0.88 / H), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.2 / H))
    save(plt, fig, name)


def version7(plt, counts):
    """Training graph and mix-ups of every finished version 7 run (40 epochs, so not in the 10-epoch graphs)."""
    runs = [(r, n) for r, n in (("v7", "first run"), ("v7_seed1", "second run")) if (ROOT / "runs" / r / "model1_aug_results.json").exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs) + 4, 5.4), sharey=True, squeeze=False)
    for ax, (run, name) in zip(axes[0], runs):
        train, val = history(run, "model1_aug")
        kept = int(np.argmin(val))
        curve(ax, train, val, kept, (1, 2, 5, 10))
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.set_xlim(0.4, len(train) + 3.6)
        ax.set_ylim(1, 16)
        ax.set_title(f"Version 7, {name}", loc="left")
        for y in (train, val):
            ax.annotate(f"{y[-1]:.2f}", (len(y), y[-1]), (9, 0), textcoords="offset points", va="center", color=INK)
        ax.annotate(f"epoch {kept + 1} kept", (kept + 1, val[kept]), (0, -19), textcoords="offset points", ha="center", color=INK)
        ax.set_xlabel("epoch")
    axes[0, 0].set_ylabel("loss (log scale, lower is better)")
    header(fig, "Training, version 7", "Training loss is higher because only the training images get random colour, scale and tilt changes.\n"
           "Memorising would show as the orange line turning back up.")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.005, 1 - 0.88 / 5.4), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.2 / 5.4))
    save(plt, fig, "training_v7.png")

    dev = ["dev", "dev_mixed"]
    shown = [("v6", "current model")] + [(r, f"version 7, {n}") for r, n in runs if f"{r}|model1_aug|dev_mixed" in counts]
    matrices(plt, counts, "confusion_v7.png", "Real footage, current model against version 7",
             "Rows: the real plate. Columns: what the model said. Percentages: share of the row.\n"
             "Images with only our plates, confidence above 0.5.\nLast row: boxes where there is no plate.",
             [(f"{word}, {n}", r, "model1_aug", dev, kind) for kind, word in (("type", "Plate type"), ("color", "Colour")) for r, n in shown], len(shown))


def yolo_curves(plt):
    import csv
    runs = [(r, n) for r, n in YOLO if (ROOT / "runs" / r / "compare.json").exists()]
    fig, axes = plt.subplots(2, len(runs), figsize=(len(runs) * 2.9 + 0.5, 6.4), sharex=True, sharey="row", squeeze=False)
    for (run, name), (top, low) in zip(runs, axes.T):
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader((ROOT / "runs" / run / "results.csv").open())]
        x = range(1, len(rows) + 1)
        loss = [sum(v for k, v in r.items() if k.startswith("train/")) for r in rows]
        ap = [r["metrics/mAP50-95(P)"] for r in rows]
        for ax, y, c, f in ((top, loss, TRAIN, "{:.1f}"), (low, ap, VAL, "{:.2f}")):
            ax.plot(x, y, color=c, lw=2)
            ax.annotate(f.format(y[-1]), (len(rows), y[-1]), (0, 7), textcoords="offset points", ha="right", fontsize=9, color=INK)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_xticks([1, 4, 7, 10])
        top.set_title(name, loc="left")
        low.set_xlabel("epoch")
        top.set_ylim(bottom=0)
        low.set_ylim(0, 1.08)
    axes[0, 0].set_ylabel("training loss")
    axes[1, 0].set_ylabel("validation score")
    header(fig, "YOLO26 training", "Top: YOLO's own training loss (not comparable with our models' loss). "
           "Bottom: YOLO's corner score on synthetic validation images (mAP50-95, 1 is perfect).")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.85 / 6.4))
    save(plt, fig, "training_yolo.png")


def matrix(ax, table, kind, cmap):
    t = np.array(table, float)
    share = t / np.maximum(t.sum(1, keepdims=True), 1)
    shown = share.copy()
    shown[3] = 0                                                   # false alarms are counts, not a share of plates
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=1)
    for r in range(4):
        for c in range(4):
            if r == 3 and c == 3:
                continue
            empty = t[r].sum() == 0 and r < 3
            text = "–" if empty else f"{t[r, c]:.0f}" if r == 3 else f"{100 * share[r, c]:.0f}%\n{t[r, c]:.0f}"
            ax.text(c, r, text, ha="center", va="center", fontsize=9, linespacing=1.15, color="white" if shown[r, c] > 0.5 else INK)
    ax.set_xticks(range(4), NAMES[kind] + ["missed"], fontsize=9)
    ax.set_yticks(range(4), NAMES[kind] + ["false alarm"], fontsize=9)
    ax.set_xticks(np.arange(0.5, 3), minor=True)
    ax.set_yticks(np.arange(0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.axhline(2.5, color="#999999", lw=1)
    ax.axvline(2.5, color="#999999", lw=1)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def matrices(plt, counts, name, title, note, panels, cols):
    """panels: list of (title, run, model, [footage added together], "type" or "color")."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    rows = -(-len(panels) // cols)
    H = rows * 2.95 + 1.5
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.95 + 0.4, H), squeeze=False)
    for ax, (head, run, model, footage, kind) in zip(axes.flat, panels):
        matrix(ax, np.sum([counts["|".join((run, model, f))][kind] for f in footage], 0), kind, cmap)
        ax.set_title(head, loc="left")
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    header(fig, title, note)
    fig.tight_layout(rect=(0, 0, 1, 1 - 1.15 / H), w_pad=1.4, h_pad=1.6)
    save(plt, fig, name)


def draw():
    plt = setup()
    counts = json.loads(COUNTS.read_text())
    table(counts)
    two = ("model1", "model2")
    log = "Each panel is one training run. A gap that opens between the lines means the model is memorising its training images.\n"
    curves(plt, "training_versions.png", "Training, image versions 1 to 6",
           log + "Every version has its own validation images, so compare the two lines in a panel, not the loss between versions.",
           [(f"{MODELS[m]}, version {n.split(',')[0]}", r, m, None) for m in two for r, n, _ in VERSIONS], 6)
    parts = [("prob", "is there a plate"), ("corner", "corner position"), ("color", "colour"), ("type", "plate type")]
    curves(plt, "training_parts_v4.png", "What each part of the loss does, version 4 (current)",
           "The total loss is the sum of these four. Lower is better. The kept epoch is the one with the lowest total on validation images.\n",
           [(f"{MODELS[m]}: {n}", "v4", m, p) for m in two for p, n in parts], 4, ylim=(0.0006, 20), ticks=(0.001, 0.01, 0.1, 1, 10), w=3.2)
    ran = [(r, n) for r, n in ABLATION if (ROOT / "runs/ablation" / r / "model2_results.json").exists()]
    for m in two:
        curves(plt, f"training_ablation_{m}.png", f"Training, leave-one-out runs (version 3 images), {MODELS[m]}",
               log + "", [(n, f"ablation/{r}", m, None) for r, n in ran], 5)
    if (ROOT / "runs/simple/model2_results.json").exists():
        curves(plt, "training_simple.png", "Training, the simple code version",
               "Version 1 images. Compare with version 1 in the first graph.\n", [(MODELS[m], "simple", m, None) for m in two], 2, w=4.2)
    large = [r for r in ("v4", "v6") if (ROOT / "runs" / r / "model1_large_results.json").exists()]
    if large:
        curves(plt, "training_large.png", "Training, Model 1 against its two variants",
               log + "Large: a bigger network. Aug: random colour and scale changes, which make training images harder but not the validation images.",
               [(f"{MODELS[m]}, {r}", r, m, None) for r in large for m in ("model1", "model1_large", "model1_aug")
                if (ROOT / "runs" / r / f"{m}_results.json").exists()], 3, w=3.6)
    yolo_curves(plt)
    version7(plt, counts)

    dev = ["dev", "dev_mixed"]
    read = "Rows: the real plate. Columns: what the model said. Dark diagonal = right. "
    foot = read + f"Percentages are shares of the row.\nReal development images that only show our three plate types, {sum(np.sum(counts[f'v4|model1|{s}']['type'][:3]) for s in dev):,} plates, confidence above 0.5. The last row counts boxes where there is no plate."
    for kind, word in (("type", "Plate type"), ("color", "Colour")):
        matrices(plt, counts, f"confusion_{kind}_versions.png", f"{word} on real footage, image versions 1 to 6", foot,
                 [(f"{MODELS[m]}, version {n.split(',')[0]}", r, m, dev, kind) for m in two for r, n, _ in VERSIONS], 6)
        for m in two:
            matrices(plt, counts, f"confusion_{kind}_ablation_{m}.png", f"{word} on real footage, leave-one-out runs, {MODELS[m]}", foot,
                     [(n, f"ablation/{r}", m, dev, kind) for r, n in ran], 5)
        ours = [(f"{MODELS[m]},\nversion {r[1]}", r, m, dev, kind) for r in ("v4", "v6") for m in MODELS if "|".join((r, m, "dev")) in counts]
        matrices(plt, counts, f"confusion_{kind}_yolo.png", f"{word} on real footage, our models and YOLO26", foot,
                 ours + [(n, r, "yolo", dev, kind) for r, n in YOLO if f"{r}|yolo|dev" in counts], 4)
        matrices(plt, counts, f"confusion_{kind}_final.png", f"{word} on the final test footage, version 1 against version 3",
                 read + "Percentages are shares of the row.\nImages with only our three plate types. This footage was used once, after version 3 was chosen. "
                 "Blind: most frames are three recordings where frames look alike.",
                 [(f"{MODELS[m]}, version {v}\n{t}", r, m, [s], kind) for s, t in (("blind", "blind footage"), ("heldout", "held-out (GKD)"))
                  for m in two for r, v in (("regular", 1), ("v3", 3))], 4)
    matrices(plt, counts, "confusion_synthetic_vs_real_v4.png", "The same models on synthetic and on real images, version 4 (current)",
             read + "Percentages are shares of the row.\nSynthetic: validation images. Real: development images that only show our three plate types.",
             [(f"{MODELS[m]}, {t}\n{k}", "v4", m, f, kk) for kk, k in (("type", "plate type"), ("color", "colour"))
              for m in two for f, t in ((["synth4"], "synthetic"), (dev, "real"))], 4)


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1:] == ["count"]:
        count()
    elif sys.argv[1:] == ["draw"]:
        draw()
    else:
        sys.exit(__doc__)
