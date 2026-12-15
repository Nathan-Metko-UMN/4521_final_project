"""Pack the code and chosen synthetic image sets into one file for MSI. Run on the PC.

    python msi/pack.py synth6 synth7_dark        # -> msi/armor_msi.tar
    python msi/pack.py --runs v7 v7_seed1        # -> msi/armor_update.tar: new code + these trained models

Only files listed here go in: code, the MSI scripts and data/<set>/{train,val}. Real footage
(data/real), checkpoints and everything else stay on the PC.
"""
import io
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP = "armor"                                                 # folder name on MSI


def main():
    runs = sys.argv[2:] if sys.argv[1:2] == ["--runs"] else None
    sets = [] if runs is not None else sys.argv[1:]
    if runs is None and not sets or not all(re.fullmatch(r"synth\w*", s) for s in sets):
        sys.exit("Name one or more synthetic sets under data/, for example: synth6 synth7_dark")
    code = [*ROOT.glob("src/model/*.py"), ROOT / "tools/train_trial.py", *ROOT.glob("msi/*.sh"), *ROOT.glob("msi/*.sbatch")]
    data = []
    for s in sets:
        found = [f for part in ("train", "val") for kind, ext in (("images", "*.jpg"), ("labels", "*.txt"))
                 for f in sorted((ROOT / "data" / s / part / kind).glob(ext))]
        if not found:
            sys.exit(f"data/{s} has no images")
        print(f"{s}: {sum(f.suffix == '.jpg' for f in found)} images")
        data += found
    for run in runs or []:
        data.append(ROOT / "runs" / run / "model1_aug_best.pt")
        if not data[-1].exists():
            sys.exit(f"no model in runs/{run}")
    out = ROOT / ("msi/armor_update.tar" if runs is not None else "msi/armor_msi.tar")
    with tarfile.open(out, "w") as tar:
        for f in code:                                        # Linux needs plain line ends
            text = f.read_bytes().replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(f"{TOP}/{f.relative_to(ROOT).as_posix()}")
            info.size, info.mode = len(text), 0o755 if f.suffix == ".sh" else 0o644
            tar.addfile(info, io.BytesIO(text))
        for f in data:
            info = tarfile.TarInfo(f"{TOP}/{f.relative_to(ROOT).as_posix()}")
            info.size, info.mode = f.stat().st_size, 0o644
            with f.open("rb") as h:
                tar.addfile(info, h)
    print(f"wrote {out.relative_to(ROOT)}, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
