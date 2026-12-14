"""Find out which generator effects matter: leave one out, retrain, compare.

Usage (from the project root):
    python tools/ablation.py            run everything that is not finished yet
    python tools/ablation.py --table    only rewrite results/ablation.md

It can be stopped at any time. Running the same command again continues with the
first unfinished step.

What it does for each run in RUNS:
    1. generate 20,000 training and 1,000 validation images without one effect
                                              -> data/ablation/<run>/{train,val}
    2. save ten labelled example images       -> runs/ablation/<run>/samples.jpg
    3. train model 1 and model 2, 10 epochs   -> runs/ablation/<run>/*_best.pt
    4. score them on the DEVELOPMENT footage  -> runs/ablation/<run>/real_results.json
    5. update the table                       -> results/ablation.md
All printed output of a run goes to runs/ablation/<run>/log.txt.

The two "repeat" runs use every effect, like version 3, but other random seeds. They
show how much the score moves by chance; a smaller change than that means nothing.
The blind and held-out footage is never used here.
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from image_generation import FEATURES  # noqa: E402

TABLE = ROOT / "results" / "ablation.md"
MEANING = {
    "light": "dark scenes, coloured arena light, varied LED hue",
    "distractors": "unlabelled laser dots, single light bars, strips, lamps",
    "body": "dark robot-like panels behind plates",
    "blur": "motion blur and stronger defocus",
    "size": "mostly small plates instead of an even spread",
    "pairs": "two plates side by side, as on one robot",
    "legible": "no plates too small to read",
    "lookalikes": "unlabelled text, light clusters, rows of bars",
}
# name -> (effect left out or None, data seed, training seed). Version 3 used seeds 11 and 0.
RUNS = {"repeat_1": (None, 21, 1)}
RUNS.update({f"no_{f}": (f, 11, 0) for f in FEATURES})
RUNS["repeat_2"] = (None, 31, 2)

SCORES = [("dev", "model1"), ("dev", "model2"), ("dev_mixed", "model1"), ("dev_mixed", "model2")]


def read_scores(run):
    """Average precision in the order of SCORES, or None if the run is not scored yet."""
    f = ROOT / "runs" / run / "real_results.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    keys = [f"{split}/{model}/ALL/0.5" for split, model in SCORES]
    return [r[k]["ap"] for k in keys] if all(k in r for k in keys) else None


def write_table(running=None, step=""):
    full = {"version 3": read_scores("v3")}
    full.update({n: read_scores(f"ablation/{n}") for n, (f, _, _) in RUNS.items() if f is None})
    done_full = [np.mean(s) for s in full.values() if s]
    base, spread = float(np.mean(done_full)), float(max(done_full) - min(done_full))
    finished = sum(read_scores(f"ablation/{n}") is not None for n in RUNS)
    state = "All runs finished." if finished == len(RUNS) else (
        f"**Running now:** `{running}` ({step})." if running else "Not running.")

    def row(label, s, what, change):
        cells = [f"{v:.3f}" for v in s] + [f"**{np.mean(s):.3f}**"] if s else ["" for _ in range(5)]
        return f"| {label} | {what} | " + " | ".join(cells) + f" | {change} |"

    lines = [
        "# Which generator effects matter?", "",
        "Written by `tools/ablation.py`; do not edit by hand.", "",
        f"Updated {time.strftime('%Y-%m-%d %H:%M')}. Finished {finished} of {len(RUNS)} runs. {state}", "",
        "Each row leaves out one effect, makes a new training set, and retrains both models from zero.",
        "Numbers are average precision (0 to 1, higher is better) on the development footage only.",
        "A negative change means the models got worse without the effect, so the effect helps.", "",
        "| Run | Effect | TAber, model 1 | TAber, model 2 | mixed_seen, model 1 | mixed_seen, model 2 | Average | Change |",
        "|---|---|---|---|---|---|---|---|"]
    for n, s in full.items():
        lines.append(row(n, s, "every effect on", "reference" if s else "waiting"))
    left_out = [(n, f, read_scores(f"ablation/{n}")) for n, (f, _, _) in RUNS.items() if f]
    for n, f, s in sorted(left_out, key=lambda x: np.mean(x[2]) if x[2] else 9):
        lines.append(row(f"without {f}", s, MEANING[f], f"{np.mean(s) - base:+.3f}" if s else "waiting"))
    lines += ["", "## How to read it", "",
              f"- Reference: the mean of the finished runs with every effect on, {base:.3f}."]
    if len(done_full) > 1:
        lines.append(f"- Chance: those {len(done_full)} runs differ by up to {spread:.3f} although only the random seeds changed. "
                     f"Treat any change smaller than that as no measurable effect.")
    else:
        lines.append("- Chance: not known until a repeat run finishes.")
    lines += ["- Each effect is left out once, so even larger changes are evidence, not proof.",
              "- Effects can cover for each other, so the changes do not add up to the total gain."]
    TABLE.parent.mkdir(exist_ok=True)
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_samples(data, out):
    tiles = []
    for rec in json.loads((data / "labels.json").read_text())[:10]:
        img = cv2.imread(str(data / rec["file"]))
        for p in rec["plates"]:
            cv2.polylines(img, [np.int32(p["lightbar_tl_bl_br_tr"])], True, (0, 255, 255), 1)
        tiles.append(img)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])]))


def call(log, *args):
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n$ python {' '.join(map(str, args))}\n")
        f.flush()
        subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", action="store_true", help="only rewrite results/ablation.md")
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    if a.table:
        write_table()
        return
    if sys.platform == "win32":                      # keep the PC awake while this script runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for k, (name, (left_out, data_seed, train_seed)) in enumerate(RUNS.items(), 1):
        run = f"ablation/{name}"
        data, out = ROOT / "data" / "ablation" / name, ROOT / "runs" / run
        out.mkdir(parents=True, exist_ok=True)
        log, t0 = out / "log.txt", time.time()
        if read_scores(run):
            print(f"[{k}/{len(RUNS)}] {name}: already finished", flush=True)
            continue
        effects = [f for f in FEATURES if f != left_out]

        write_table(name, "making images")
        for split, n, seed in (("train", 20000, data_seed), ("val", 1000, data_seed - 1)):
            if not (data / split / "labels.json").exists():      # written last, so it marks a complete set
                call(log, "image_generation.py", "--out", f"data/ablation/{name}/{split}", "--n", n, "--seed", seed,
                     "--workers", a.workers, "--bg-split", split, "--features", *effects)
        save_samples(data / "val", out / "samples.jpg")

        write_table(name, "training")
        if not (out / "model2_results.json").exists():
            call(log, "tools/train_trial.py", "--version", "regular", "--run", run, "--epochs", 10, "--seed", train_seed,
                 "--train", f"data/ablation/{name}/train", "--val", f"data/ablation/{name}/val")

        write_table(name, "scoring")
        for split in ("dev", "dev_mixed"):
            call(log, "tools/eval_real.py", "score", "--run", run, "--split", split, "--thresh", "0.5")
        write_table()
        s = read_scores(run)
        print(f"[{k}/{len(RUNS)}] {name}: average AP {np.mean(s):.3f}  {[round(v, 3) for v in s]}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print("all finished, see results/ablation.md", flush=True)


if __name__ == "__main__":
    main()
