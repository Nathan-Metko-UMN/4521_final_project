"""Train YOLO26 on our synthetic images and score it exactly like our own models.

Why: if a modern detector trained on the same images is much better on real footage, our
models are the limit. If it is not, the synthetic images are.

This is a comparison only, not part of the project's models: YOLO26 is someone else's
network, and its "pretrained" weights have seen real photos (COCO). It is trained on our
synthetic images only, with no real robot footage.

Usage (from the project root; a separate environment, so .venv stays as it is):
    .venv_yolo/Scripts/python.exe tools/yolo_compare.py train --data synth4 --run yolo26n_v4
    .venv_yolo/Scripts/python.exe tools/yolo_compare.py train --data synth4 --run yolo26n_scratch_v4 --scratch
    .venv_yolo/Scripts/python.exe tools/yolo_compare.py score --run yolo26n_v4
    .venv_yolo/Scripts/python.exe tools/yolo_compare.py score --run v4        our models, same table

What is the same as for our models: images, 10 epochs, 416 x 416, batch 32, seed 0, the epoch
chosen on synthetic validation images, the test frames, the matching and the score.
What differs, besides the network: YOLO's own loss, optimiser and colour and scale
augmentation. Mirroring is off (a mirrored 3 is not a 3) and mosaic is off (as in ours).
The four light-bar corners are YOLO "pose" keypoints; class = 3 * colour + type.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".venv_yolo"))
sys.path.insert(0, str(ROOT / "tools"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import eval_real as E  # noqa: E402

SIZE = 416


def convert(data):
    """data/<data>/{train,val} -> data/yolo/<data>/..., images as hard links (no extra space)."""
    out = ROOT / "data/yolo" / data
    for part in ("train", "val"):
        src, dst = ROOT / "data" / data / part, out / part
        if (dst / "done").exists():
            continue
        (dst / "images").mkdir(parents=True, exist_ok=True)
        (dst / "labels").mkdir(exist_ok=True)
        plates = cut = 0
        for image in sorted((src / "images").iterdir()):
            link = dst / "images" / image.name
            if not link.exists():
                os.link(image, link)
            lines = []
            for line in (src / "labels" / f"{image.stem}.txt").read_text().splitlines():
                v = line.split()
                q = np.float64(v[2:]).reshape(4, 2) / SIZE
                lo, hi = q.min(0).clip(0, 1), q.max(0).clip(0, 1)
                if (hi - lo).min() <= 0:
                    continue
                inside = ((q >= 0) & (q <= 1)).all(1)
                plates, cut = plates + 1, cut + (not inside.all())
                points = np.where(inside[:, None], q, -0.005)       # negative = not visible, left out of the loss
                lines.append(" ".join([str(3 * int(v[0]) + int(v[1]))] + [f"{x:.6f}" for x in (*(lo + hi) / 2, *(hi - lo), *points.ravel())]))
            (dst / "labels" / f"{image.stem}.txt").write_text("\n".join(lines))
        print(f"{data}/{part}: {plates} plates, {cut} with a corner outside the image", flush=True)
        (dst / "done").touch()
    names = [f"{c} {t}" for c in ("blue", "red", "unlit") for t in ("sentry", "1", "3")]
    file = out / "data.yaml"
    import yaml
    file.write_text(yaml.safe_dump(dict(path=out.as_posix(), train="train/images", val="val/images", kpt_shape=[4, 2],
                                        flip_idx=[3, 2, 1, 0], names=dict(enumerate(names)))))
    return file


def train(a):
    from ultralytics import YOLO, settings
    settings.update(dict(sync=False))                                # no usage reports
    name = f"yolo26{a.size}-pose"
    model = YOLO(f"{name}.yaml" if a.scratch else str(ROOT / "runs/yolo_weights" / f"{name}.pt"))
    model.train(data=str(convert(a.data)), epochs=a.epochs, imgsz=SIZE, batch=32, seed=0, workers=8, fliplr=0.0, flipud=0.0,
                mosaic=0.0, fraction=a.fraction, project=str(ROOT / "runs"), name=a.run, exist_ok=True, plots=False)


class Yolo:
    """Gives YOLO's output the same form as Model1.decode and Model2.decode."""

    def __init__(self, run, shared):
        from ultralytics import YOLO
        self.net, self.shared = YOLO(str(ROOT / "runs" / run / "weights/best.pt")), shared

    def __call__(self, images):
        frames = [cv2.cvtColor((x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR) for x in images]
        out = []
        for r in self.net.predict(frames, imgsz=SIZE, conf=0.02, iou=0.7, max_det=100, verbose=False):
            score, cls = r.boxes.conf.cpu(), r.boxes.cls.cpu().long()
            corners = r.keypoints.xy.cpu().float().reshape(-1, 4, 2)
            # One box per plate, whatever its class: overlap limit 0.3, as in model 2.
            keep = []
            if len(score):
                iou = self.shared.box_iou(self.shared.corners_to_boxes(corners), self.shared.corners_to_boxes(corners))
                for i in score.argsort(descending=True).tolist():
                    if all(iou[i, j] < 0.3 for j in keep):
                        keep.append(i)
            out.append(dict(corners=corners[keep], score=score[keep], color=cls[keep] // 3, type=cls[keep] % 3))
        return out


def score(a):
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (ROOT / "runs" / a.run / "weights/best.pt").exists():
        nets = {"yolo": Yolo(a.run, shared)}
    else:
        def ours(net):
            return lambda images: net.decode(net(images.to(device)), 0.02)
        nets = {m: ours(E.load_model(classes[m], a.run, m, device)) for m in a.models}
    groups = {"synthetic val": [ROOT / "data" / a.synthetic / "val"], "dev": [E.REAL / g for g in E.SPLITS["dev"]],
              "dev_mixed": [E.REAL / g for g in E.SPLITS["dev_mixed"]]}
    results = {}
    for name, net in nets.items():
        for split, folders in groups.items():
            dets, plates = [], []
            for folder in folders:
                for images, labels in shared.make_loader(str(folder), batch_size=16):
                    with torch.no_grad():
                        found = net(images)
                    for det, gt in zip(found, labels):
                        d, p = E.match_frame(shared, det, gt)
                        dets, plates = dets + d, plates + p
            m = results[f"{split}/{name}/ALL/0.5"] = E.summarise(dets, plates, 0.5)
            print(f"{a.run} {name} {split:13s} n {m['plates']:5d}  AP {m['ap']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  colour {m['color_acc'] or 0:.3f}  "
                  f"type {m['type_acc'] or 0:.3f}  wrong {m['fp']}  size {m['by_size']}  colour {m['by_color']}", flush=True)
            if name == "yolo" and split != "synthetic val":
                with (ROOT / "real_eval_log.csv").open("a", encoding="utf-8") as f:
                    f.write(f"{time.strftime('%Y-%m-%d %H:%M')},{a.run},{name},{split},0.5,{m['plates']},{m['ap']:.3f},{m['precision']:.3f},{m['recall']:.3f},{m['f1']:.3f}\n")
        print(f"{a.run} {name} average of dev and dev_mixed: {np.mean([results[f'{s}/{name}/ALL/0.5']['ap'] for s in ('dev', 'dev_mixed')]):.3f}", flush=True)
    file = ROOT / "runs" / a.run / "compare.json"
    old = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps({**old, **results}, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "score"])
    p.add_argument("--run", required=True, help="folder under runs/")
    p.add_argument("--data", default="synth4", help="folder under data/")
    p.add_argument("--synthetic", default="synth4", help="score: whose validation images to use")
    p.add_argument("--models", nargs="+", default=["model1", "model2"], help="score: which of our models")
    p.add_argument("--size", choices=list("nsmlx"), default="n")
    p.add_argument("--scratch", action="store_true", help="random starting weights instead of COCO ones")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--fraction", type=float, default=1.0, help="share of the training images (for a quick check)")
    a = p.parse_args()
    train(a) if a.action == "train" else score(a)


if __name__ == "__main__":
    main()
