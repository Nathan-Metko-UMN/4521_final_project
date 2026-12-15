"""Fine-tuning test: does training the synthetic model further on a little real footage help?

Usage (from the project root):
    python tools/finetune_real.py make                      # build data/real/finetune/{train,val}
    python tools/train_trial.py ...                         # train: see EXPERIMENTS.md, "Fine-tuning on real footage"
    python tools/finetune_real.py score v8 v8_seed1 ft_v8 ft_v8_seed1 real_only real_only_seed1
                                                            # -> results/finetune_real.md

The real images used for training are the development footage only (TAber and mixed_seen), and only
images where every plate is a sentry, 1 or 3 with a known colour: the training loss has no way to
skip the plates we ignore. Whole recordings are kept apart for validation (choosing the epoch):

    train  taber_outside1, taber_inside1, mixed_seen seq0002
    val    taber_inside2, mixed_seen seq0006 and seq0037

mixed_seen contains frames copied from GKD and mixed_new (test footage). Every development image that
looks like any test image (correlation of 32 x 24 grey thumbnails >= SAME_LOOK) is left out of both.

Test footage, never trained on:
    qdu        three recordings by another team (QDU): the cleanest test
    mixed_new  the same rmcv/armor collection as mixed_seen, other sequences
    gkd        GKD: training still holds other frames of the same recordings, so this one flatters
               the fine-tuned models
"""
import json
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402

OUT = E.REAL.parent / "finetune"
TRAIN = {"taber_outside1": None, "taber_inside1": None, "mixed_seen": {"seq0002"}}
VAL = {"taber_inside2": None, "mixed_seen": {"seq0006", "seq0037"}}
TEST = {"qdu": ["qdu_damo", "qdu_gimbal_0507", "qdu_gimbal_0509"], "mixed_new": ["mixed_new"],
        "gkd": ["gkd_train", "gkd_test"]}
SAME_LOOK = 0.8


def sequences():
    """mixed_armor image name -> its sequence, from the rmcv/armor tar files."""
    seq = {}
    for tar_path in sorted(E.RMCV.glob("mixed_armor/*/*.tar")):
        with tarfile.open(tar_path) as tar:
            for m in tar.getmembers():
                if m.name.endswith(".json"):
                    seq[Path(m.name).stem] = json.loads(tar.extractfile(m).read())["image"]["sequence"]
    return seq


def thumb(path):
    t = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = (t - t.mean()).ravel()
    return t / (np.linalg.norm(t) + 1e-6)


def make():
    shared, _ = E.load_version("regular")
    seq = sequences()
    tests = np.stack([thumb(p) for groups in TEST.values() for g in groups for p in sorted((E.REAL / g / "images").glob("*.jpg"))])
    if OUT.exists():
        shutil.rmtree(OUT)
    report = []
    for split, chosen in (("train", TRAIN), ("val", VAL)):
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)
        n, dropped = Counter(), Counter()
        for g, keep_seq in chosen.items():
            for img in sorted((E.REAL / g / "images").glob("*.jpg")):
                if keep_seq and seq.get(img.stem) not in keep_seq:
                    continue
                label = E.REAL / g / "labels" / f"{img.stem}.txt"
                lab = shared.load_labels(str(label))
                if not len(lab) or (lab[:, :2] < 0).any():           # an ignored plate or unknown colour
                    continue
                if float((tests @ thumb(img)).max()) >= SAME_LOOK:     # looks like a test image
                    dropped[g] += 1
                    continue
                shutil.copyfile(img, OUT / split / "images" / f"{g}_{img.name}")
                shutil.copyfile(label, OUT / split / "labels" / f"{g}_{img.stem}.txt")
                n[g] += 1
        line = f"{split}: {sum(n.values())} images {dict(n)}; left out, like a test image: {dict(dropped)}"
        print(line)
        report.append(line)
    (OUT / "SOURCE.txt").write_text("Made by tools/finetune_real.py make. Real frames: never commit or share.\n"
                                    + "\n".join(report) + "\n", encoding="utf-8")


def score(runs):
    shared, classes = E.load_version("regular")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups = dict(TEST, val=None)
    rows = []
    for run in runs:
        name = E.trained_model(run)
        net = E.load_model(classes[name], run, name, device)
        for split, gs in groups.items():
            D, P, images = [], [], 0
            for folder in ([OUT / "val"] if gs is None else [E.REAL / g for g in gs]):
                for imgs, gts in shared.make_loader(str(folder), batch_size=16):
                    with torch.no_grad():
                        found = net.decode(net(imgs.to(device)), 0.02)
                    for det, gt in zip(found, gts):
                        if E.only_ours(gt):
                            d, p = E.match_frame(shared, det, gt)
                            D, P, images = D + d, P + p, images + 1
            s = E.summarise(D, P, 0.5)
            rows.append((run, split, images, s))
            print(f"{run:16s} {split:9s} images {images:5d} plates {s['plates']:5d}  AP {s['ap']:.3f}  found {s['recall']:.3f}"
                  f"  false alarms {s['fp']}", flush=True)
    lines = ["# Fine-tuning on real footage", "",
             "Made by `tools/finetune_real.py score`. Only images where every labelled plate is a sentry, 1 or 3.",
             "AP at IoU 0.5; found and false alarms at confidence 0.5. qdu is the cleanest test; gkd flatters",
             "the models trained on real footage (same recordings); val chose their epoch.", "",
             "| Run | Footage | Images | Plates | AP | Found | False alarms |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r} | {sp} | {n} | {s['plates']} | {s['ap']:.3f} | {s['recall']:.1%} | {s['fp']} |" for r, sp, n, s in rows]
    out = E.ROOT / "results/finetune_real.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(E.ROOT))


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"]:
        make()
    elif sys.argv[1:2] == ["score"] and len(sys.argv) > 2:
        score(sys.argv[2:])
    else:
        sys.exit(__doc__)
