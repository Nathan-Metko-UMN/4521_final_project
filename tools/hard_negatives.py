"""Make images without any plate and keep the ones that fool a trained model.

Usage (from the project root):
    python tools/hard_negatives.py --run v7 --out data/synth8_empty/train --n 2000 --candidates 16000 --seed 41 --bg-split train

Every candidate is an ordinary photo with the generator's lights, balls and lamps but no robot, so
whatever the model finds is wrong. The images with the surest wrong boxes are kept, with an empty
label file. Only synthetic images are used, never the real test footage.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import eval_real as E  # noqa: E402
import image_generation as G  # noqa: E402

# share of the candidates, generator options
MIX = [(0.7, []), (0.15, ["faint"]), (0.15, ["faint", "black"])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="v7")
    p.add_argument("--model", default="model1_aug")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--candidates", type=int, default=16000)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--bg-split", choices=["train", "val"], default="train")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = ROOT / a.out
    if out.exists():
        sys.exit(f"{out} already exists")
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = E.load_model(classes[a.model], a.run, a.model, device)
    scored = []
    for k, (share, extra) in enumerate(MIX):
        part = out / f"candidates_{k}"
        G.generate(part, round(share * a.candidates), a.seed + k, ROOT / "data/plates/renders_raw",
                   [ROOT / "data/backgrounds/coco_val2017", ROOT / "data/backgrounds/indoor67"], a.workers,
                   G.VERSION_6 + extra + ["shutter", "lamps", "empty"], a.bg_split)
        files = sorted((part / "images").glob("*.jpg"))
        best = []
        for images, labels in shared.make_loader(str(part), batch_size=32):
            assert not any(len(gt) for gt in labels)
            with torch.no_grad():
                best += [float(d["score"].max()) if len(d["score"]) else 0.0 for d in net.decode(net(images.to(device)), 0.05)]
        assert len(best) == len(files)
        print(f"{' '.join(extra) or 'normal'}: {len(files)} images, {sum(b > 0.5 for b in best)} with a false alarm", flush=True)
        scored += list(zip(best, [k] * len(files), files))
    scored.sort(key=lambda t: -t[0])
    (out / "images").mkdir()
    (out / "labels").mkdir()
    for i, (score, k, file) in enumerate(scored[:a.n]):
        shutil.move(str(file), str(out / "images" / f"{i:06d}.jpg"))
        (out / "labels" / f"{i:06d}.txt").write_text("")
    (out / "chosen.json").write_text(json.dumps([dict(score=round(s, 3), kind=" ".join(MIX[k][1]) or "normal") for s, k, _ in scored[:a.n]]))
    for k in range(len(MIX)):
        shutil.rmtree(out / f"candidates_{k}")
    print(f"kept {min(a.n, len(scored))}, the model was {100 * scored[0][0]:.0f}% to {100 * scored[min(a.n, len(scored)) - 1][0]:.0f}% sure of a plate")


if __name__ == "__main__":
    main()
