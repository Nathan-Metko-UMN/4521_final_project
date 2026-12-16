"""Poster figure: how each model turns one picture into plates, step by step.

Usage (from the project root):
    .venv/Scripts/python.exe tools/poster_steps.py                      # version 10 models (the poster's version), the default picture
    .venv/Scripts/python.exe tools/poster_steps.py v8                   # runs/v8 and runs/v8_model2
    .venv/Scripts/python.exe tools/poster_steps.py v10 some_picture.jpg # another picture
Writes Report_Poster/figures/steps_model1.png and steps_model2.png, drawn at their printed size
(11.4 in wide on the 48 x 36 in poster, 200 dpi).

Each figure has four columns, the same four for both models so they can be read side by side:
    input   the 416 x 416 picture the network gets
    1       the plate score of every output cell, drawn over the picture (brighter = surer)
            Model 1: 104 x 104 cells of 4 x 4 pixels.  Model 2: 26 x 26 cells of 16 x 16 pixels.
    2       which cells are kept
            Model 1: a cell that is the highest of its 3 x 3 neighbours and above 0.5 (white ring).
                     Grey rings are peaks below 0.5, which are dropped.
            Model 2: every cell above 0.5 proposes a plate. Proposals that overlap a surer one
                     (IoU above 0.3) are removed (dashed grey); the surest stays (white).
    3       the kept cell's corners, colour and type
Top row: the whole picture. Bottom row: zoomed on the dashed square, so single cells can be seen.
The figures have no titles; the column names are text boxes on the poster.

The picture is a SYNTHETIC validation picture of version 10, picked because both models find the same plates in it
and Model 2 has a duplicate proposal to remove, so every step has something to show. It is an
illustration of how the models work, not a result. Nothing here is scored or tuned.
A real frame would work too, but its figure must stay on this PC (never publish or commit real footage).
"""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib import patheffects  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "model"))
sys.path.insert(0, str(ROOT / "tools"))
from model1_aug import Model1Aug, Model2Aug  # noqa: E402
from shared import C_COLOR, C_CORNER, C_PROB, C_TYPE, COLOR_NAMES, IMG_SIZE, TYPE_NAMES, corners_to_boxes, nms, raw_to_rows  # noqa: E402
from show_heatmap import HEAT, PLATE, to_input  # noqa: E402

OUT = ROOT / "Report_Poster/figures"
DEFAULT = ROOT / "data/synth10/val/images/000577.jpg"       # version 10 validation picture: a red 3, a red 1, a blue sentry
CONF = 0.5
ZOOM = 128                                   # the bottom row shows this many pixels across
WIDTH_IN, GAP_IN = 820 / 72, 10 / 72         # printed width of the figure and the gap between panels
EDGE = [patheffects.withStroke(linewidth=4, foreground="black")]
THIN = [patheffects.withStroke(linewidth=2.5, foreground="black")]


def load(cls, run, name):
    ckpt = ROOT / "runs" / run / f"{name}_best.pt"
    if not ckpt.exists():
        sys.exit(f"No {name} at {ckpt}")
    net = cls()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net.eval()


def plate(row):
    """one output row (15 numbers) -> corners (4, 2), colour name, type name, score"""
    return (row[C_CORNER].reshape(4, 2), COLOR_NAMES[int(row[C_COLOR].argmax())], TYPE_NAMES[int(row[C_TYPE].argmax())], float(row[C_PROB]))


def steps_model1(net, x):
    """-> score map (104, 104), kept cells, dropped cells, rows (104, 104, 15). Same steps as Model1.decode."""
    with torch.no_grad():
        out = net(x)
        prob = torch.sigmoid(out[:, C_PROB:C_PROB + 1])
        peak = (prob == F.max_pool2d(prob, 3, stride=1, padding=1))[0, 0].numpy()
        rows = raw_to_rows(out, net.stride)[0].reshape(prob.shape[2], prob.shape[3], -1).numpy()
    score = prob[0, 0].numpy()
    kept = sorted(zip(*np.nonzero(peak & (score > CONF))), key=lambda c: -score[c])
    dropped = list(zip(*np.nonzero(peak & (score > 0.05) & (score <= CONF))))
    return score, kept, dropped, rows


def steps_model2(net, x):
    """-> score map (26, 26), kept cells, removed cells, rows (26, 26, 15). Same steps as Model2.decode."""
    with torch.no_grad():
        out = net(x)
        rows = raw_to_rows(out, net.stride)[0]
    G = IMG_SIZE // net.stride
    score = rows[:, C_PROB].reshape(G, G).numpy()
    cand = torch.nonzero(rows[:, C_PROB] > CONF)[:, 0]
    keep = cand[nms(corners_to_boxes(rows[cand][:, C_CORNER].reshape(-1, 4, 2)), rows[cand, C_PROB], net.cfg["nms_iou"])] if len(cand) else cand
    cells = lambda idx: [(int(i) // G, int(i) % G) for i in idx]                      # noqa: E731
    kept = sorted(cells(keep), key=lambda c: -score[c])
    removed = [c for c in cells(cand) if c not in kept]
    return score, kept, removed, rows.reshape(G, G, -1).numpy()


def draw(model, rgb, score, kept, other, rows, stride, x0, y0, out):
    grey = np.repeat(rgb.mean(2, keepdims=True), 3, 2) / 255 * 0.45                   # dim grey picture under the scores
    big = np.kron(score, np.ones((stride, stride)))
    over = grey * (1 - big[..., None]) + HEAT(big)[..., :3] * big[..., None]

    def centre(cell):
        return (cell[1] + 0.5) * stride, (cell[0] + 0.5) * stride

    panel = (WIDTH_IN - 3 * GAP_IN) / 4
    fig = plt.figure(figsize=(WIDTH_IN, 2 * panel + GAP_IN), dpi=200)
    for r in range(2):
        for step in range(4):
            zoomed = r == 1
            ax = fig.add_axes([step * (panel + GAP_IN) / WIDTH_IN, (1 - r) * (panel + GAP_IN) / (2 * panel + GAP_IN),
                               panel / WIDTH_IN, panel / (2 * panel + GAP_IN)])
            ax.imshow(rgb if step in (0, 3) else over, interpolation="nearest", extent=(0, IMG_SIZE, IMG_SIZE, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if zoomed:
                ax.set_xlim(x0, x0 + ZOOM)
                ax.set_ylim(y0 + ZOOM, y0)
                if step in (1, 2):                            # cell borders
                    for v in np.arange(0, ZOOM + 1, stride):
                        ax.axvline(x0 + v, color="white", lw=0.5, alpha=0.3)
                        ax.axhline(y0 + v, color="white", lw=0.5, alpha=0.3)
            else:
                ax.add_patch(plt.Rectangle((x0, y0), ZOOM, ZOOM, fill=False, ec="white", lw=1.6, ls="--"))
            big_text, small_text = (17, 14) if zoomed else (12.5, 11)
            if step == 2 and model == 1:
                for c in other:                               # peaks below the confidence: dropped
                    ax.plot(*centre(c), "o", ms=13 if zoomed else 7, mfc="none", mec="#c4c4c4", mew=2 if zoomed else 1.3)
                for c in kept:
                    px, py = centre(c)
                    if zoomed:                                # the 3 x 3 cells that are compared
                        ax.add_patch(plt.Rectangle((px - 1.5 * stride, py - 1.5 * stride), 3 * stride, 3 * stride, fill=False, ec="white", lw=2.5, path_effects=THIN))
                    else:
                        ax.plot(px, py, "o", ms=11, mfc="none", mec="white", mew=2.2, path_effects=THIN)
                    ax.annotate(f"{score[c]:.2f}", (px, py), xytext=(11 if zoomed else 8, -11 if zoomed else -8), textcoords="offset points",
                                color="white", fontsize=big_text, weight="bold", path_effects=EDGE, annotation_clip=True)
            if step == 2 and model == 2:
                for c, is_kept in [(c, False) for c in other] + [(c, True) for c in kept]:
                    px, py = centre(c)
                    colour = "white" if is_kept else "#c4c4c4"
                    ax.add_patch(plt.Rectangle((px - stride / 2, py - stride / 2), stride, stride, fill=False, ec=colour, lw=(2.5 if zoomed else 1.5), path_effects=THIN))
                    if zoomed:                                # the plate this cell proposes
                        ax.add_patch(plt.Polygon(plate(rows[c])[0], closed=True, fill=False, ec=colour, lw=2.2, ls="-" if is_kept else (0, (4, 3)), path_effects=THIN))
                        ax.annotate(f"{score[c]:.2f}", (px, py), ha="center", va="center", color=colour, fontsize=small_text,
                                    weight="bold", path_effects=EDGE, annotation_clip=True)
                    elif is_kept:
                        ax.annotate(f"{score[c]:.2f}", (px, py), xytext=(9, -9), textcoords="offset points", color="white",
                                    fontsize=big_text, weight="bold", path_effects=EDGE, annotation_clip=True)
            if step == 3:
                for c in kept:
                    corners, colour, kind, sc = plate(rows[c])
                    px, py = centre(c)
                    ax.add_patch(plt.Polygon(corners, closed=True, fill=False, ec=PLATE[colour], lw=4 if zoomed else 2.4, path_effects=THIN))
                    if zoomed:                                # arrows: from the kept cell to its four corners
                        for qx, qy in corners:
                            ax.annotate("", (qx, qy), (px, py), arrowprops=dict(arrowstyle="->", color="white", lw=2.2, path_effects=THIN))
                        ax.plot(px, py, "s", ms=8, color="white", mec="black")
                    mx, my = corners.mean(axis=0)
                    if not zoomed and x0 <= mx <= x0 + ZOOM and y0 <= my <= y0 + ZOOM:
                        continue                              # this plate's label is in the zoom below
                    right = corners[:, 0].max() > 0.7 * IMG_SIZE and not zoomed       # near the right edge: the label ends at the plate
                    low = corners[:, 1].min() - (y0 if zoomed else 0) < (22 if zoomed else 45)        # near the top: the label goes below
                    ax.annotate(f"{colour} {kind}  {100 * sc:.0f}%",
                                (corners[:, 0].max() if right else corners[:, 0].min(), corners[:, 1].max() if low else corners[:, 1].min()),
                                xytext=(0, -8 if low else 8), textcoords="offset points", ha="right" if right else "left", va="top" if low else "bottom",
                                color="white", fontsize=big_text, weight="bold", path_effects=EDGE, annotation_clip=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "v10"
    picture_file = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT
    picture = cv2.imdecode(np.fromfile(str(picture_file), np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        sys.exit(f"could not read {picture_file}")
    cloud = Path.home() / "AppData/Local/Microsoft/FontCache/4/CloudFonts/Aptos"       # the poster's font, from Office
    for f in cloud.glob("*.ttf"):
        fm.fontManager.addfont(str(f))
    plt.rcParams["font.family"] = "Aptos" if any(f.name == "Aptos" for f in fm.fontManager.ttflist) else "Calibri"
    rgb, x = to_input(picture)
    found = []
    for cls, run, name, steps in [(Model1Aug, version, "model1_aug", steps_model1), (Model2Aug, f"{version}_model2", "model2_aug", steps_model2)]:
        net = load(cls, run, name)
        found.append((run, net.stride) + steps(net, x))
    # zoom window, the same square in both figures: on the plate where Model 2 removes a duplicate proposal if there
    # is one (so that step has something to show), else on Model 1's surest plate. Snapped to Model 2's 16-pixel cells.
    m1, m2 = found
    if m2[4]:
        cx, cy = plate(m2[5][m2[4][0]])[0].mean(axis=0)
    elif m1[3]:
        cx, cy = plate(m1[5][m1[3][0]])[0].mean(axis=0)
    else:
        cx = cy = IMG_SIZE / 2
    x0 = int(np.clip(round((cx - ZOOM / 2) / 16) * 16, 0, IMG_SIZE - ZOOM))
    y0 = int(np.clip(round((cy - ZOOM / 2) / 16) * 16, 0, IMG_SIZE - ZOOM))
    for model, (run, stride, score, kept, other, rows) in enumerate(found, start=1):
        out = OUT / f"steps_model{model}.png"
        draw(model, rgb, score, kept, other, rows, stride, x0, y0, out)
        names = ", ".join("{1} {2} {3:.2f}".format(*plate(rows[c])) for c in kept) or "none"
        print(f"Model {model} (runs/{run}) on {picture_file.name}: kept {names}; {'peaks below 0.5 dropped' if model == 1 else 'overlapping proposals removed'}: {len(other)} -> {out}")

if __name__ == "__main__":
    main()
