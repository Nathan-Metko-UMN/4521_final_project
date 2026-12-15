"""Train and score the models from one of the two code versions, without touching them.

Usage (from the project root):
    python tools/train_trial.py --version regular --epochs 10
    python tools/train_trial.py --version simple  --epochs 10 --models model1
    python tools/train_trial.py --version regular --models model1_large --run v4 --train data/synth4/train --val data/synth4/val

Models: model1, model2, model1_large, and with random colour/zoom/tilt changes while training
model1_aug, model1_large_aug, model2_aug (see src/model/model1_aug.py).

--version regular uses src/model, simple uses src/model/simple. Each version's own
make_loader / train / evaluate are called, so this only chooses folders and epochs.
Checkpoints and results go to runs/<--run, or the version>/ (the versions' own scripts would both
write model1_best.pt to the current folder and overwrite each other).

Scores are on the synthetic validation set: there are no real test frames yet.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["regular", "simple"], required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--models", nargs="+", default=["model1", "model2"])
    p.add_argument("--train", nargs="+", default=["data/synth/train"], help="one or more folders, mixed together")
    p.add_argument("--val", nargs="+", default=["data/synth/val"])
    p.add_argument("--patience", type=int, help="stop when validation has not improved for this many epochs")
    p.add_argument("--tilt", type=float, default=0, help="*_aug models: also turn half of the images by up to this many degrees")
    p.add_argument("--run", help="folder under runs/ for the checkpoints (default: the version name)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0, help="random seed for the starting weights and batch order")
    p.add_argument("--lr", type=float, default=1e-3, help="highest learning rate; it rises over the first epoch, then falls to 0")
    p.add_argument("--init", help="start from these saved weights instead of random ones (to train a finished model further)")
    p.add_argument("--overfit-only", action="store_true", help="only run the one-batch bug check")
    p.add_argument("--workers", type=int, help="*_aug models: image loading processes, kept between epochs "
                                               "(default: 10, new ones every epoch, as before)")
    args = p.parse_args()

    src = ROOT / "src" / "model" / ("simple" if args.version == "simple" else "")
    sys.path.insert(0, str(src))
    import shared
    from model1 import Model1
    from model2 import Model2
    classes = {"model1": Model1, "model2": Model2}
    if args.version == "regular":
        from model1_aug import Model1Aug, Model1LargeAug, Model2Aug
        from model1_large import Model1Large
        classes.update(model1_aug=Model1Aug, model1_large=Model1Large, model1_large_aug=Model1LargeAug, model2_aug=Model2Aug)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / "runs" / (args.run or args.version)
    out.mkdir(parents=True, exist_ok=True)

    def loader_for(folders, shuffle=False):
        data = torch.utils.data.ConcatDataset([shared.ArmorDataset(str(ROOT / f)) for f in folders])
        return torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=shuffle, num_workers=2,
                                           collate_fn=shared.collate, pin_memory=torch.cuda.is_available(),
                                           persistent_workers=bool(args.workers))

    train_loader, val_loader = loader_for(args.train, shuffle=True), loader_for(args.val)
    fps_fn = getattr(shared, "benchmark_fps", None) or shared.measure_fps

    for name in args.models:
        torch.manual_seed(args.seed)
        model = classes[name]().to(device)
        if args.init:
            model.load_state_dict(torch.load(ROOT / args.init, map_location=device))
            print("starting from", args.init, flush=True)
        print(f"\n=== {args.version} {name} ===", flush=True)
        if args.overfit_only:
            shared.overfit_one_batch(model, val_loader, device)
            continue
        ckpt = str(out / f"{name}_best.pt")
        t0 = time.time()
        loader = train_loader
        if name.endswith("_aug"):                    # same images, with random colour and scale changes
            from model1_aug import make_train_loader
            loader = make_train_loader([str(ROOT / f) for f in args.train], batch_size=args.batch, tilt=args.tilt,
                                       **(dict(num_workers=args.workers, persistent=True) if args.workers else {}))
        history = shared.train(model, loader, val_loader, device, epochs=args.epochs,
                               lr=args.lr, ckpt=ckpt, **(dict(patience=args.patience) if args.patience else {}))
        minutes = (time.time() - t0) / 60
        model.load_state_dict(torch.load(ckpt, map_location=device))
        metrics, records = shared.evaluate(model, val_loader, device)
        metrics = {k: float(v) for k, v in metrics.items()}
        metrics["fps"] = float(fps_fn(model, device))
        metrics["train_minutes"] = minutes
        # Recall by plate size (pixels between the light bars).
        by_size = {}
        for lo, hi in ((0, 12), (12, 30), (30, 80), (80, 1000)):
            sel = [r for r in records if lo <= r["width"] < hi]
            by_size[f"{lo}-{hi}px"] = dict(n=len(sel), recall=sum(r["matched"] for r in sel) / max(len(sel), 1))
        print(json.dumps(metrics, indent=1), json.dumps(by_size), flush=True)
        (out / f"{name}_results.json").write_text(json.dumps(
            dict(epochs=args.epochs, lr=args.lr, init=args.init, history=history, val_metrics=metrics, recall_by_size=by_size), indent=1))


if __name__ == "__main__":
    main()
