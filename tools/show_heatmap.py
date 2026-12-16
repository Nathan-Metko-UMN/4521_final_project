"""Draw how Model 1 (the CenterNet-style network) finds plates in one picture, step by step.

Usage (from the project root):
    python tools/show_heatmap.py                          # a synthetic picture, model runs/v8
    python tools/show_heatmap.py photo.jpg --run v10      # any picture, any Model 1 run
    python tools/show_heatmap.py photo.jpg --plate 1      # zoom on the second-surest plate

Writes figures/heatmap/<picture>_<run>.png. Top row: the whole picture. Bottom row: zoomed on one
plate, so single cells of the output grid can be seen.

What the network gives (src/model/model1.py): the 416 x 416 picture goes in, a 104 x 104 grid comes
out (one cell per 4 x 4 pixels). Every cell holds 15 numbers:
    1   how sure it is that a plate CENTRE lies in this cell     -> the heat map
    8   where the four corners are, as offsets from this cell
    3   the colour (blue, red, unlit)
    3   the type (sentry, 1, 3)
A plate is found in three steps, exactly as Model1.decode does:
    1. heat map: the sureness of every cell
    2. peaks: keep a cell if no cell next to it (3 x 3) is surer and it is above the confidence (0.5)
    3. read that one cell's corner offsets, colour and type
The numbers drawn here are the model's own output; nothing is tuned or scored. Only Model 1 works
this way; Model 2 uses a coarser 26 x 26 grid without a heat map of this kind.

A real frame can be used too, but its figure must stay on this PC (never publish or commit real footage).
"""
import argparse
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "model"))
from model1_aug import Model1Aug  # noqa: E402
from shared import C_COLOR, C_PROB, C_TYPE, COLOR_NAMES, IMG_SIZE, TYPE_NAMES, letterbox, raw_to_rows  # noqa: E402

DEFAULT = ROOT / "data/synth8/val/images/000373.jpg"          # synthetic: a red and a blue sentry plate
OUT = ROOT / "figures/heatmap"
HEAT = LinearSegmentedColormap.from_list("heat", ["#1b1b1b", "#7a3b00", "#e8850c", "#ffe066"])   # one hue, dark to light
PLATE = {"blue": "#3aa0ff", "red": "#ff4b4b", "grey": "#e6e6e6"}
INK, EDGE = "#222222", [patheffects.withStroke(linewidth=3, foreground="black")]
ZOOM = 24                                                     # the bottom row shows this many cells across


def load_net(run):
    ckpt = ROOT / "runs" / run / "model1_aug_best.pt"
    if not ckpt.exists():
        sys.exit(f"No Model 1 at {ckpt}. Model 1 runs: " + " ".join(sorted(p.parent.name for p in (ROOT / "runs").glob("*/model1_aug_best.pt"))))
    net = Model1Aug()
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return net.eval()


def to_input(picture):
    """BGR picture of any size -> the letterboxed 416 x 416 picture (RGB) and the tensor the network gets."""
    boxed = letterbox(picture)[0]
    return boxed[..., ::-1], torch.from_numpy(np.ascontiguousarray(boxed[..., ::-1])).permute(2, 0, 1).float()[None] / 255


def run_model(run, picture):
    """-> the letterboxed picture (RGB), heat map (104, 104), kept-peak mask, rows (104, 104, 15)."""
    net = load_net(run)
    rgb, x = to_input(picture)
    with torch.no_grad():
        out = net(x)                                          # (1, 16, 104, 104)
        prob = torch.sigmoid(out[:, C_PROB:C_PROB + 1])
        peak = prob == F.max_pool2d(prob, 3, stride=1, padding=1)          # as Model1.decode
        rows = raw_to_rows(out, net.stride)[0].reshape(prob.shape[2], prob.shape[3], -1)
    return rgb, prob[0, 0].numpy(), peak[0, 0].numpy(), rows.numpy(), net.stride


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("picture", nargs="?", default=str(DEFAULT))
    p.add_argument("--run", default="v8")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--plate", type=int, default=0, help="which plate the bottom row zooms on (0 = the surest)")
    args = p.parse_args()
    picture = cv2.imdecode(np.fromfile(args.picture, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        sys.exit(f"could not read {args.picture}")
    rgb, heat, peak, rows, stride = run_model(args.run, picture)
    G = heat.shape[0]
    kept = sorted(zip(*np.nonzero(peak & (heat > args.conf))), key=lambda c: -heat[c])        # (row, col), surest first
    weak = [c for c in zip(*np.nonzero(peak & (heat > 0.05) & (heat <= args.conf)))]           # peaks that are dropped
    grey = np.repeat(rgb.mean(2, keepdims=True), 3, 2) / 255 * 0.45                            # dim grey picture under the heat
    big = np.kron(heat, np.ones((stride, stride)))                                             # one cell = 4 x 4 pixels
    over = grey * (1 - big[..., None]) + HEAT(big)[..., :3] * big[..., None]

    def centre(cell):
        return (cell[1] + 0.5) * stride, (cell[0] + 0.5) * stride

    def plate_of(cell):
        r = rows[cell]
        return r[:8].reshape(4, 2), COLOR_NAMES[int(r[C_COLOR].argmax())], TYPE_NAMES[int(r[C_TYPE].argmax())]

    fig, axes = plt.subplots(2, 4, figsize=(17, 9.4), dpi=200)
    titles = ["Input picture, 416 x 416 pixels\n",
              f"1. Heat map: how sure each of the {G} x {G}\ncells is that a plate centre lies in it",
              f"2. Peaks: keep a cell if no neighbour is surer\nand it is above {args.conf:g} (grey rings: dropped)",
              "3. The kept cell also gives four corner\noffsets, a colour and a type"]
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=11.5, color=INK, loc="left")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    def draw(ax, step, zoomed):
        ax.imshow(rgb if step in (0, 3) else over, interpolation="nearest", extent=(0, IMG_SIZE, IMG_SIZE, 0))
        size = 1.8 if zoomed else 1.0
        if step == 2:
            for c in weak:
                ax.plot(*centre(c), "o", ms=9 * size, mfc="none", mec="#bdbdbd", mew=1.3 * size, ls="none")
            for c in kept:
                if not zoomed:                                # in the zoom the white 3 x 3 square marks it instead
                    ax.plot(*centre(c), "o", ms=12, mfc="none", mec="white", mew=2.2, ls="none", path_effects=EDGE)
                ax.annotate(f"{heat[c]:.2f}", centre(c), xytext=(9 * size, -9 * size), textcoords="offset points",
                            color="white", fontsize=10 * size ** 0.5, weight="bold", path_effects=EDGE)
        if step == 3:
            for c in kept:
                corners, colour, kind = plate_of(c)
                cx, cy = centre(c)
                ax.add_patch(plt.Polygon(corners, closed=True, fill=False, ec=PLATE[colour], lw=2.2 * size, path_effects=EDGE))
                for x, y in corners:
                    ax.annotate("", (x, y), (cx, cy), arrowprops=dict(arrowstyle="->", color="white", lw=1.3 * size, path_effects=EDGE))
                ax.plot(cx, cy, "s", ms=5 * size, color="white", mec="black")
                right = corners[:, 0].max() > 0.7 * IMG_SIZE            # near the right edge: the label ends at the plate
                ax.annotate(f"{colour} {kind}  {100 * heat[c]:.0f}%", (corners[:, 0].max() if right else corners[:, 0].min(), corners[:, 1].min()),
                            xytext=(0, 7 * size), textcoords="offset points", ha="right" if right else "left", color="white",
                            fontsize=10 * size ** 0.5, weight="bold", path_effects=EDGE, annotation_clip=True)

    for step in range(4):
        draw(axes[0, step], step, False)
    # ---- bottom row: the same four steps around one plate, single cells visible ----
    if kept:
        cell = kept[min(args.plate, len(kept) - 1)]
        half = ZOOM // 2
        r0, c0 = int(np.clip(cell[0] - half, 0, G - ZOOM)), int(np.clip(cell[1] - half, 0, G - ZOOM))
        x0, y0, x1, y1 = c0 * stride, r0 * stride, (c0 + ZOOM) * stride, (r0 + ZOOM) * stride
        for step in range(4):
            ax = axes[1, step]
            draw(ax, step, True)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
            if step in (1, 2):                                # cell borders
                ax.set_xticks(np.arange(x0, x1 + 1, stride), minor=True)
                ax.set_yticks(np.arange(y0, y1 + 1, stride), minor=True)
                ax.grid(which="minor", color="white", lw=0.3, alpha=0.25)
                ax.tick_params(which="minor", length=0)
            axes[0, step].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.2, ls="--"))
        cx, cy = centre(cell)
        axes[1, 2].add_patch(plt.Rectangle((cx - 1.5 * stride, cy - 1.5 * stride), 3 * stride, 3 * stride, fill=False, ec="white", lw=1.6))
        axes[1, 0].set_title(f"Zoom on the dashed square ({ZOOM} x {ZOOM} cells)", fontsize=11.5, color=INK, loc="left")
        axes[1, 1].set_title("One small square = one cell = 4 x 4 pixels", fontsize=11.5, color=INK, loc="left")
        axes[1, 2].set_title("White square: the 3 x 3 cells that are compared", fontsize=11.5, color=INK, loc="left")
        axes[1, 3].set_title("Arrows: from the kept cell to its four corners", fontsize=11.5, color=INK, loc="left")
    else:
        for ax in axes[1]:
            ax.axis("off")
        axes[1, 0].text(0, 0.5, f"No cell is above {args.conf:g}: no plate found.", fontsize=13, color=INK)
    fig.subplots_adjust(left=0.01, right=0.93, top=0.93, bottom=0.02, wspace=0.04, hspace=0.14)
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=HEAT), cax=fig.add_axes([0.945, 0.25, 0.012, 0.5]))
    bar.set_label("how sure (0 to 1)", fontsize=11, color=INK)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{Path(args.picture).stem}_{args.run}.png"
    fig.savefig(out, facecolor="white")
    names = ", ".join(f"{plate_of(c)[1]} {plate_of(c)[2]} {heat[c]:.2f}" for c in kept) or "none"
    print(f"plates kept: {names}; peaks dropped (0.05 to {args.conf:g}): {len(weak)} -> {out}")


if __name__ == "__main__":
    main()
