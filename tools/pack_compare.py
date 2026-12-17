"""Pack the weight files compare.py needs into four zips, for a second PC (they are not in git).

    .venv/Scripts/python.exe tools/pack_compare.py      -> runs/compare_models_1_ours.zip, _2_lab.zip,
                                                           _3_open_source.zip, _4_openvino.zip

Several files, not one, so that each stays under 30 MB (the size limit for sending a file through Claude).
On the other PC: clone the repository, then unzip all of them INTO the project folder, so that runs/, data/
and lab/ end up beside compare.py. Then set up Python as the message at the end says.

What goes in (weights only: no pictures, no real frames):
    runs/v8, runs/v10                 our two models trained on synthetic images only
    lab/...                           the lab's three models, and the file that defines the student's network
    data/external_models/...          the four open-source detectors in compare.py's default list
    runs/openvino/...                 our five models as OpenVINO files, for a PC without an NVIDIA card
                                      (made here first if missing; compare.py can also make them itself)
TensorRT engines are not packed: an engine only works on the graphics card it was built on. The other PC
runs without them, or builds its own with `python -I compare.py build`.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = {"1_ours": "runs/v", "2_lab": "lab/", "3_open_source": "data/", "4_openvino": "runs/openvino/"}   # zip -> files starting with this
OURS = ["v8", "v10", "lab_v10bias", "lab_ft", "lab_student"]                    # our models in compare.py's default list
FILES = [
    "runs/v8/model1_aug_best.pt",
    "runs/v10/model1_aug_best.pt",
    "lab/surgery/ckpt/v10_platebias_m030.pt",
    "lab/finetune/ckpt/r5_syn_v8s1_s0/last.pt",
    "lab/student/ckpt/ft1/l_nokd.pt",
    "lab/student/archs.py",
    "data/external_models/rmcs_auto_aim_v2/models/shenzhen-0526.onnx",
    "data/external_models/rmcs_auto_aim_v2/models/shenzhen-0708.onnx",
    "data/external_models/szu_26_nn/所有模型/onnx/Infantry-v8n-fp16-20260726-D1.8w-B16.onnx",
    "data/external_models/at_nn_detector/common/praysky_c2psa_e2e_0228_576x768.onnx",
]

if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.path.insert(0, str(ROOT))
    import compare as C                                             # makes runs/openvino/<name>_<tag>.xml and .bin where missing
    C.NET.update(ours_ov=True, device="CPU")
    for name in OURS:
        made = C.Entry(name, "cpu")
        if made.backend == "cpu":
            sys.exit(f"{name}: no OpenVINO file made ({made.why})")
    keep = {f"{n}_" for n in OURS}
    FILES += sorted(f"runs/openvino/{q.name}" for q in (ROOT / "runs/openvino").iterdir()
                    if q.suffix in (".xml", ".bin") and any(q.name.startswith(k) for k in keep))
    missing = [f for f in FILES if not (ROOT / f).exists()]
    if missing:
        sys.exit("missing here, nothing packed:\n  " + "\n  ".join(missing))
    for part, start in PARTS.items():
        out = ROOT / "runs" / f"compare_models_{part}.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in [f for f in FILES if f.startswith(start)]:
                z.write(ROOT / f, f)
                print(f"  {(ROOT / f).stat().st_size / 1e6:6.1f} MB  {f}")
        print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
    print("On the other PC, in the project folder:\n"
          "  1. unzip all of them here (runs/, data/ and lab/ beside compare.py)\n"
          "  2. py -3.12 -m venv .venv\n"
          "  3. .venv\\Scripts\\python.exe -m pip install -r requirements.txt openvino\n"
          "  4. .venv\\Scripts\\python.exe -I compare.py webcam      (or drop a video on compare.bat)")
