"""Draw what Model 1's encoder does to one picture, stage by stage.

Usage (from the project root):
    python tools/show_encoder.py                          # a synthetic picture, model runs/v8
    python tools/show_encoder.py photo.jpg --run v10      # any picture, any Model 1 run

Writes figures/heatmap/<picture>_<run>_encoder.png. Companion of tools/show_heatmap.py, which draws
what happens after the encoder.

The encoder (src/model/shared.py, class Encoder) is four stages. Each halves the picture's width and
height and doubles the number of feature maps:
    stem     one 3 x 3 convolution, step 2            3 -> 32 maps,   208 x 208
    down 1   two 3 x 3 convolutions, the first step 2  -> 64 maps,   104 x 104   (f1, goes to the decoder)
    down 2   the same                                  -> 128 maps,   52 x 52    (f2, goes to the decoder)
    down 3   the same                                  -> 256 maps,   26 x 26    (f3, goes to the decoder)
A feature map is one channel of a stage's output: a picture of where one learned pattern was found.

What is drawn:
    top row    the input, a zoom with squares showing how much of the picture ONE cell of each stage
               can see (3, 15, 39 and 87 pixels: worked out from the kernel sizes and steps), and the
               32 filters of the first layer (each 3 x 3 pixels, drawn in colour)
    one row per stage: all its maps averaged, then the four maps that respond most to the plates in
               this picture compared with the rest of it (mean inside the plates the model itself
               finds / mean over the whole map). Each map is scaled to its own highest value.
The maps are the model's own activations; nothing is tuned or scored.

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from show_heatmap import DEFAULT, EDGE, HEAT, INK, OUT, load_net, to_input  # noqa: E402

IMG = 416
STAGES = [  # name, what it does, how many pixels across one cell sees
    ("Stem", "one 3 x 3 convolution, step 2", 3),
    ("Down block 1", "two 3 x 3 convolutions,\nthe first with step 2", 15),
    ("Down block 2", "two 3 x 3 convolutions,\nthe first with step 2", 39),
    ("Down block 3", "two 3 x 3 convolutions,\nthe first with step 2", 87),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("picture", nargs="?", default=str(DEFAULT))
    p.add_argument("--run", default="v8")
    args = p.parse_args()
    picture = cv2.imdecode(np.fromfile(args.picture, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        sys.exit(f"could not read {args.picture}")
    net = load_net(args.run)
    rgb, x = to_input(picture)
    with torch.no_grad():
        stem = net.encoder.stem(x)
        f1 = net.encoder.down1(stem)
        f2 = net.encoder.down2(f1)
        f3 = net.encoder.down3(f2)
        found = net.decode(net(x), 0.5)[0]
    maps = [m[0].numpy() for m in (stem, f1, f2, f3)]
    quads = found["corners"].numpy()                          # plates the model itself finds, in input pixels
    mask = np.zeros((IMG, IMG), np.uint8)
    for q in quads:
        cv2.fillPoly(mask, [q.round().astype(np.int32)], 1)

    fig = plt.figure(figsize=(17, 14.6), dpi=200)
    grid = fig.add_gridspec(5, 6, left=0.01, right=0.99, top=0.965, bottom=0.01, wspace=0.05, hspace=0.16)

    def panel(row, col, title, span=1):
        ax = fig.add_subplot(grid[row, col:col + span])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=11.5, color=INK, loc="left")
        return ax

    def outline(ax):
        for q in quads:
            ax.add_patch(plt.Polygon(q, closed=True, fill=False, ec="white", lw=0.9, ls=(0, (3, 2))))

    # ---- top row: input, what one cell sees, first-layer filters ----
    ax = panel(0, 0, "Input, 416 x 416 pixels, 3 colours\n")
    ax.imshow(rgb, extent=(0, IMG, IMG, 0))
    ax = panel(0, 1, "What one cell of each stage sees:\n3, 15, 39 and 87 pixels across")
    cx, cy = (quads[0].mean(0) if len(quads) else (IMG / 2, IMG / 2))
    half = 60
    x0, y0 = float(np.clip(cx - half, 0, IMG - 2 * half)), float(np.clip(cy - half, 0, IMG - 2 * half))
    ax.imshow(rgb, extent=(0, IMG, IMG, 0), interpolation="nearest")
    ax.set_xlim(x0, x0 + 2 * half)
    ax.set_ylim(y0 + 2 * half, y0)
    for i, (name, _, see) in enumerate(STAGES):
        ax.add_patch(plt.Rectangle((cx - see / 2, cy - see / 2), see, see, fill=False, ec="white", lw=1.6, path_effects=EDGE))
        if see > 30:                                          # the two small squares are named in the title only
            ax.annotate(f"{name.lower().replace('down ', '')}: {see} px", (cx - see / 2, cy - see / 2), xytext=(2, 3),
                        textcoords="offset points", color="white", fontsize=9, weight="bold", path_effects=EDGE)
    ax = panel(0, 2, "The 32 filters of the first layer, each 3 x 3 pixels: what the stem looks for (edges, bright bars, colours)", span=4)
    w = net.encoder.stem[0].weight.detach().numpy()            # (32, 3, 3, 3), input channels are red, green, blue
    tiles = [np.kron(0.5 + 0.5 * f.transpose(1, 2, 0) / np.abs(f).max(), np.ones((8, 8, 1))) for f in w]
    tiles = [np.pad(t, ((2, 2), (2, 2), (0, 0)), constant_values=1) for t in tiles]
    ax.imshow(np.vstack([np.hstack(tiles[:16]), np.hstack(tiles[16:])]), interpolation="nearest")
    ax.set_anchor("N")
    ax.text(0, -0.12, "Rows below: one row per stage. Dashed outlines = the plates the model finds in this picture.\n"
            "\"23x\" = that map is 23 times stronger inside the outlines than on average over the picture.\n"
            "Each map is scaled to its own highest value (dark = 0).", fontsize=11.5, color=INK, va="top", linespacing=1.35, transform=ax.transAxes)

    # ---- one row per stage ----
    for row, (m, (name, does, see)) in enumerate(zip(maps, STAGES), start=1):
        n, size = m.shape[0], m.shape[1]
        ax = panel(row, 0, "")
        ax.axis("off")
        goes = "" if row == 1 else f"\n\ngoes to the decoder as f{row - 1}"
        ax.text(0.04, 0.5, f"{name}\n\n{does}\n\n{n} maps of {size} x {size}\none cell = {IMG // size} x {IMG // size} pixels\none cell sees {see} x {see} pixels{goes}",
                fontsize=12.5, color=INK, va="center", linespacing=1.25, transform=ax.transAxes)
        small = cv2.resize(mask, (size, size), interpolation=cv2.INTER_AREA if size < IMG else cv2.INTER_NEAREST) > 0
        inside = m[:, small].mean(1) if small.any() else m.mean((1, 2))
        focus = inside / (m.mean((1, 2)) + 1e-6)              # how much stronger on the plates than on average
        focus[m.max((1, 2)) <= 0] = 0
        best = np.argsort(-focus)[:4]
        mean = m.mean(0)
        ax = panel(row, 1, f"All {n} maps averaged")
        ax.imshow(mean, cmap=HEAT, vmin=0, vmax=max(float(mean.max()), 1e-6), extent=(0, IMG, IMG, 0), interpolation="nearest")
        outline(ax)
        for col, k in enumerate(best, start=2):
            ax = panel(row, col, f"Map {k}: {focus[k]:.0f}x on the plates" if len(quads) else f"Map {k}")
            ax.imshow(m[k], cmap=HEAT, vmin=0, vmax=max(float(m[k].max()), 1e-6), extent=(0, IMG, IMG, 0), interpolation="nearest")
            outline(ax)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{Path(args.picture).stem}_{args.run}_encoder.png"
    fig.savefig(out, facecolor="white")
    print(f"plates the model finds (dashed outlines): {len(quads)} -> {out}")


if __name__ == "__main__":
    main()
