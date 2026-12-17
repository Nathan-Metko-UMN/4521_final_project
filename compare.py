"""Run our synthetic-trained models and open-source RoboMaster detectors side by side on one video feed.

Every model gets the same frame at the same time. The window shows one tile per model with its
detections, its name, its time for that frame and how many plates it drew.

Usage (from the project root; -I because downloaded weight files are loaded):
    python -I compare.py clip.mp4            video  -> window + detections/clip_compare.mp4
    python -I compare.py photo.jpg           image  -> window + detections/photo_compare.jpg
    python -I compare.py webcam              live from a camera (also: obs, a camera number, part of a name)
    python -I compare.py list                the model names that --models accepts
    python -I compare.py build               make TensorRT engines (see below); add --models to build only some

On Windows you can also drop a video on compare.bat, or double-click it for the webcam.

Options:
    --models v8 v10 szu_0526 ...   which models, in tile order. Default: our two best models trained on
                                   synthetic images only (v8 = the frozen model, v10), the lab's three
                                   models if the lab folder is on this PC (see "Lab models"), and four
                                   strong open-source detectors that can run as TensorRT engines (SZU 0526,
                                   SZU 2026 v8n, HEBUST c2psa 768, SZU 0708). Ours = any folder under runs/.
    --conf 0.5         lowest confidence to draw, the same for every model
    --detail 416       longer side, in pixels, of the picture every model is given (see "Same detail").
                       Default: the smallest input size among the chosen models
    --native           every model resizes the original frame to its own input size instead
    --deployed         open-source models use the threshold their own repository uses instead
    --no-trt           do not use TensorRT engines: ours on the graphics card with PyTorch, the
                       open-source models on the CPU with OpenVINO, as in tools/sota_compare.py
    --device cpu       do not use the NVIDIA graphics card at all (implies --no-trt)
    --ov gpu           where OpenVINO runs its networks: cpu, gpu (an Intel graphics chip), npu, or a device
                       name such as GPU.1. Default: see "Without an NVIDIA card"
    --threads 4        processor threads for each open-source model (default: half the processor's
                       threads, shared out evenly, so the models do not fight over the same cores)
    --tile 640         width of one tile in pixels
    --every 2          video: use only every 2nd frame
    --frames 300       stop after this many frames
    --save             also record the webcam
    --no-show          no window, only save

Keys in the window:
    q or Esc  quit        space  pause        + / -  confidence        s  save the current picture

Colours: blue, red, grey for an unlit plate, purple. Text: plate type and confidence. "other" is a
plate type outside this project (not sentry, 1 or 3); only the open-source models can say that.

Same detail for every model: the networks take different input sizes (ours 416 x 416, the open-source
ones 416 to 768). If each resized the original frame itself, a 768 network would see a far plate with
almost twice as many pixels across as a 416 network, and would look better for that reason alone. So
by default the frame is first reduced once, so that its longer side is --detail pixels, and that same
reduced picture goes to every model. A larger network enlarges it again to its own input size, but
enlarging adds no detail. The reduction is the one src/model/shared.py does (same rounding, same
interpolation), so our models get exactly the input they get everywhere else in the project. The
tiles still show the original frame; the bottom line says what the models were given. Two limits:
a network trained on sharp 640 or 768 pictures now gets a softer, enlarged one, which it was not
trained on; and a frame already smaller than --detail is not enlarged. --native gives the old way.

Without an NVIDIA card (a laptop): every model runs through OpenVINO, ours included (read from
runs/openvino/, or converted from PyTorch on the first start if the files are not there; the results
differ from PyTorch only by rounding). A tile that says "cpu" in small letters is one of our models
still in PyTorch: the start-up list says why OpenVINO was not used. If the PC has an
Intel graphics chip, OpenVINO uses it and the tile says "OV GPU"; otherwise the processor, one thread
per model so they do not fight over the cores. The first start on a graphics chip takes a minute or
two while OpenVINO prepares each network; that is saved in runs/openvino_cache and later starts are
quick. A network that cannot be loaded on the chip falls back to the processor and the start-up list
says so. With an NVIDIA card nothing changes unless you pass --ov or --device cpu.

TensorRT engines: `build` compiles each network for this graphics card (half precision) into
runs/engines/<name>.engine, a few minutes per model, once. After that every model with an engine runs
on the graphics card; the tile says TRT. Four open-source models come only as OpenVINO files
(tongji_yolov5, tongji_yolo11, tongji_yolov8, szu26_v5n): no engine can be built, they stay on the CPU.
`build` also runs each engine and the original side by side on 20 synthetic pictures and prints how
far the detections differ (runs/engines/build_log.txt). Code: tools/trt_engine.py.

The times are a rough guide only: all models run at the same moment and share the graphics card and
the processor. Measured speeds are in lab/final/RESULT.md. The counts printed at the end are counts,
not accuracy: a video has no labels.

Lab models: the three final candidates of the side experiment in lab/ (lab/final/CANDIDATES.md). The
lab folder is not in git, so they are only offered where their weight files exist.
    lab_v10bias   version 10 with its plate bias lowered by 0.30 (the same as v10 at threshold 0.574).
                  Trained on synthetic images only; the amount was chosen on real development footage.
    lab_ft        Model 1 fine-tuned on real development footage (the lab's primary candidate).
    lab_student   the slim student L: a smaller network (0.74 million weights), also fine-tuned on real
                  development footage.
lab_ft and lab_student have been trained on real frames. On a clip from the development recordings they
are looking at footage they have seen, so only a recording none of the models saw is a fair look. They
run here at full precision; the lab timed 8-bit OpenVINO versions on the CPU, so the times on the
tiles are not the lab's times.

How it works: the models and their pre- and post-processing come unchanged from tools/sota_compare.py
(MODELS for the open-source ones, Ours for a folder under runs/). No code from the downloaded
repositories is run.
"""
import argparse
import hashlib
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import detect  # noqa: E402
import sota_compare as S  # noqa: E402
import trt_engine as T  # noqa: E402

DEFAULT = ["v8", "v10", "lab_v10bias", "lab_ft", "lab_student",       # lab ones are left out where their files are missing
           "szu_0526", "szu26_v8n", "praysky_c2psa_768", "szu_0708"]  # all can run as TensorRT engines
LAB = {   # the side experiment's final candidates: name -> (label on the tile, network, weights file). See "Lab models".
    "lab_v10bias": ("lab: v10 + plate bias (synthetic only)", "model1_aug", "lab/surgery/ckpt/v10_platebias_m030.pt"),
    "lab_ft": ("lab: Model 1 fine-tuned on real frames", "model1_aug", "lab/finetune/ckpt/r5_syn_v8s1_s0/last.pt"),
    "lab_student": ("lab: slim student L (real frames)", "student_l", "lab/student/ckpt/ft1/l_nokd.pt"),
}
COLORS = ["blue", "red", "grey", "purple"]                    # colour ids as tools/sota_compare.py returns them
TYPES = {0: "sentry", 1: "1", 2: "3"}                         # every other id is a plate type outside the project
BGR = {"blue": (255, 170, 0), "red": (40, 40, 255), "grey": (235, 235, 235), "purple": (255, 70, 220)}
DARK_TEXT = {"blue", "grey"}                                  # label text is black on these, white on the others
WINDOW = "Compare models"
BUILD_OURS = ["v8", "v10", "v8_model2", "v10_model2"]         # engines `build` makes for our runs if no --models is given
SMALL_NETS = {"tiny_resnet", "mlp"}                           # number classifiers called once per plate: left on the CPU
NET = dict(threads=4, trt="off", name="", used="CPU", device="CPU", why="", ours_ov=False)   # how the next network is loaded
OV_OURS = ROOT / "runs" / "openvino"                          # our networks as OpenVINO files (see OursOpenVINO)
OV_CACHE = ROOT / "runs" / "openvino_cache"                   # networks prepared for a graphics chip, kept between starts


def ov_device(wanted, cuda):
    """Where OpenVINO should run. wanted: --ov as typed, or None = choose: with an NVIDIA card in use the
    processor (as before); without one an Intel graphics chip if OpenVINO sees one, else the processor."""
    if wanted:
        return wanted.upper()
    if cuda:
        return "CPU"
    try:
        import openvino as ov
        core = ov.Core()
        for d in core.available_devices:
            if d.startswith("GPU") and "intel" in core.get_property(d, "FULL_DEVICE_NAME").lower():
                return d
    except Exception:
        pass
    return "CPU"


def ov_compile(model, small=False):
    """An OpenVINO network ready to call, on NET["device"] (small ones always on the processor).
    -> the network, and "CPU" or "OV <device>" for the tile. If the device refuses the network, the
    processor is used and NET["why"] says so."""
    import openvino as ov
    core = ov.Core()
    device = "CPU" if small else NET["device"]
    if device != "CPU":
        try:
            OV_CACHE.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(OV_CACHE)})
            return core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"}), f"OV {device.split('.')[0]}"
        except Exception as e:
            NET["why"] = f"{device} could not load it, on the processor instead: {str(e).splitlines()[0][:90]}"
    return core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": NET["threads"]}), "CPU"


class OursOpenVINO:
    """Stands in for one of our networks inside tools/sota_compare.py's Ours when there is no NVIDIA card:
    OpenVINO computes the raw output, our own decode() turns it into plates as before.

    The network is read from runs/openvino/<name>_<tag>.xml (tag = a fingerprint of the weights, so a
    re-trained model never picks up an old file). If that file is missing it is made here from the
    PyTorch network; tools/pack_compare.py also packs these files, so a second PC does not have to."""

    def __init__(self, net, size, name):
        import openvino as ov
        self.net = net.cpu().float().eval()
        tag = hashlib.sha1(b"".join(v.cpu().numpy().tobytes() for v in self.net.state_dict().values())).hexdigest()[:8]
        xml = OV_OURS / f"{name}_{tag}.xml"
        if not xml.exists():
            OV_OURS.mkdir(parents=True, exist_ok=True)
            ov.save_model(self.convert(size, xml.with_suffix(".onnx")), str(xml), compress_to_fp16=True)
        self.run, self.used = ov_compile(ov.Core().read_model(str(xml)))

    def convert(self, size, onnx):
        """PyTorch network -> OpenVINO network. First OpenVINO's own converter; if that fails, by way of an ONNX file."""
        import warnings
        import openvino as ov
        x = torch.zeros(1, 3, size, size)
        with warnings.catch_warnings():                       # both ways trace the network; PyTorch warns that tracing is old
            warnings.simplefilter("ignore")
            try:
                model = ov.convert_model(self.net, example_input=x)
            except Exception as first:
                try:
                    torch.onnx.export(self.net, x, str(onnx), input_names=["x"], output_names=["out"], opset_version=17, dynamo=False)
                    model = ov.Core().read_model(str(onnx))
                except Exception as second:
                    raise RuntimeError(f"could not convert the network: {str(first).splitlines()[0][:70]} / "
                                       f"{str(second).splitlines()[0][:70]}") from second
                finally:
                    onnx.unlink(missing_ok=True)
        model.reshape([1, 3, size, size])
        return model

    def __call__(self, x):
        return torch.from_numpy(np.array(self.run(x.cpu().numpy())[0]))

    def decode(self, raw, floor):
        return self.net.decode(raw, floor)


def compile_net(path):
    """Replaces tools/sota_compare.py's compile_ov: the same OpenVINO network on the device chosen for this
    PC (see ov_compile), or a TensorRT engine if one is wanted and possible. Nothing else changes."""
    path = Path(path)
    engine = T.ENGINES / f"{NET['name']}.engine"
    possible = path.suffix == ".onnx" and path.stem not in SMALL_NETS
    if possible and (NET["trt"] == "build" or (NET["trt"] == "use" and engine.exists())):
        NET["used"] = "TRT"
        return T.LazyEngine(path, NET["name"])
    if path.stem not in SMALL_NETS:
        NET["why"] = "no engine built yet" if possible else "OpenVINO file only, no engine possible"
    engine_note = NET["why"]
    import openvino as ov
    net, used = ov_compile(ov.Core().read_model(str(path)), small=path.stem in SMALL_NETS)
    if path.stem not in SMALL_NETS:
        NET["used"] = used
        if NET["why"] == engine_note and NET["trt"] != "use":
            NET["why"] = ""                                   # no engine was asked for: nothing to explain
    return net


S.compile_ov = compile_net


class LabModel(S.Ours):
    """One of the lab's networks. Input, output and decoding are our Model 1's, so everything else is
    tools/sota_compare.py's Ours; only the weights (and for the student the network) come from lab/."""

    def __init__(self, name):
        _, arch, file = LAB[name]
        self.shared, classes = S.E.load_version("regular")
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = torch.load(ROOT / file, map_location="cpu")
        if arch == "student_l":                               # the student's network is defined in lab/student/archs.py
            import importlib.util
            spec = importlib.util.spec_from_file_location("lab_student_archs", ROOT / "lab/student/archs.py")
            archs = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(archs)
            net = archs.build("l", rep=any(k.endswith(".bn1.weight") for k in weights))   # with or without extra training branches
        else:
            net = classes[arch]()
        net.load_state_dict(weights)
        net = net.eval()
        if arch == "student_l":
            net.fuse()                                        # fold its extra training branches: same output, less work
        self.net = net.to(self.dev)


class Entry:
    """One model: how to call it, its label and its running totals."""

    def __init__(self, name, device="auto", deployed=False, trt="off"):
        """trt: "off", "use" (an engine if its file exists) or "build" (make the engine if it is missing)."""
        self.name = name
        self.ours, self.why = is_ours(name), ""
        if self.ours:
            self.model = LabModel(name) if name in LAB else S.Ours(name)
            if device == "cpu" and self.model.dev.type != "cpu":
                self.model.net.to("cpu")
                self.model.dev = torch.device("cpu")
            self.backend = self.model.dev.type
            if self.backend == "cuda" and (trt == "build" or (trt == "use" and (T.ENGINES / f"{name}.engine").exists())):
                self.model.net = T.OursEngine(self.model.net, name, S.Ours.size)
                self.backend = "TRT"
            elif self.backend == "cpu" and NET["ours_ov"]:
                NET["why"] = ""
                try:
                    self.model.net = OursOpenVINO(self.model.net, S.Ours.size, name)
                    self.backend, self.why = self.model.net.used, NET["why"]
                except Exception as e:                        # OpenVINO missing or the conversion failed: PyTorch as before
                    self.why = f"OpenVINO not used: {str(e).splitlines()[0][:90]}"
            if name in LAB:
                self.label = LAB[name][0]
            else:
                kind = "Model 2" if S.E.trained_model(name) == "model2_aug" else "Model 1"
                self.label = f"ours {name} ({kind})"
        elif name in S.MODELS:
            NET.update(trt=trt, name=name, used="CPU", why="not a network")
            self.model = S.MODELS[name]()
            self.backend, self.why = NET["used"], NET["why"]
            self.label = S.INFO.get(name, (name,))[0]
        elif name in LAB:
            sys.exit(f"{name}: its weights are not on this PC ({LAB[name][2]}; the lab folder is not in git)")
        else:
            sys.exit(f"Unknown model: {name}\nTry: python -I compare.py list")
        self.own_conf = S.DEPLOYED.get(name) if deployed and not self.ours else None
        self.frames = self.with_plate = self.plates = 0
        self.ms_sum = 0.0

    def run(self, frame):
        """-> (corners (N, 4, 2), score, colour id, type id) in frame pixels, and the time in ms."""
        t = time.perf_counter()
        corners, score, color, kind = self.model(frame)
        return (np.asarray(corners, np.float32).reshape(-1, 4, 2), np.asarray(score), np.asarray(color),
                np.asarray(kind)), 1000 * (time.perf_counter() - t)

    def plates_above(self, result, conf):
        corners, score, color, kind = result
        conf = self.own_conf or conf
        return [dict(corners=c, score=float(s), color=COLORS[int(k)], type=TYPES.get(int(t), "other"))
                for c, s, k, t in zip(corners, score, color, kind) if s >= conf]


def input_side(name):
    """The longer side of the model's own input in pixels (None: it takes the frame as it is)."""
    if is_ours(name):
        return S.Ours.size
    digits = re.findall(r"\d+", S.INFO.get(name, ("", ""))[1])
    return max(map(int, digits)) if digits else None


def reduce_frame(frame, side):
    """Reduce the frame so its longer side is `side` pixels, exactly as letterbox() in src/model/shared.py
    does (same rounding, same interpolation). -> picture, scale. A frame that is already small is returned as is."""
    h, w = frame.shape[:2]
    s = min(side / h, side / w)
    if s >= 1:
        return frame, 1.0
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_LINEAR), s


def is_ours(name):
    """True for a folder under runs/ and for a lab model whose weights file is on this PC."""
    if name in LAB:
        return (ROOT / LAB[name][2]).exists()
    return any((ROOT / "runs" / name).glob("model*_aug_best.pt"))


def list_models():
    ours = sorted(p.parent.name for p in (ROOT / "runs").glob("*/model*_aug_best.pt"))
    print("Ours (folders under runs/):\n  " + " ".join(ours))
    print("Lab (side experiment, lab/):")
    for name, (label, _, file) in LAB.items():
        print(f"  {name:20s} {label}" + ("" if is_ours(name) else f"   (not on this PC: {file})"))
    print("Open-source (tools/sota_compare.py):")
    for name in S.MODELS:
        if not is_ours(name):
            print(f"  {name:20s} {S.INFO.get(name, ('',))[0]}")
    built = sorted(p.stem for p in T.ENGINES.glob("*.engine"))
    print("TensorRT engines built (runs/engines/):\n  " + (" ".join(built) or "none yet: python -I compare.py build"))


def build_engines(names):
    """Make the missing engines, then check each one against the original network on synthetic pictures."""
    names = names or BUILD_OURS + [n for n in LAB if is_ours(n)] + [n for n in S.MODELS if not is_ours(n)]
    pictures = [detect.read_image(p) for p in sorted((ROOT / "data/synth8/val/images").glob("*.jpg"))[:20]]
    T.ENGINES.mkdir(parents=True, exist_ok=True)
    log = (T.ENGINES / "build_log.txt").open("a", encoding="utf-8")

    def say(text):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    say(f"\n=== {time.strftime('%Y-%m-%d %H:%M')}  TensorRT {T.trt().__version__}, {torch.cuda.get_device_name(0)}, half precision")
    say(f"Checked on {len(pictures)} synthetic pictures (data/synth8/val), confidence 0.5. 'same pictures' = pictures where the "
        "engine and the original draw the same number of plates; corner and score differences are over the plates both draw.")
    say(f"{'model':20s} {'engine':>7s} {'same pictures':>14s} {'plates':>7s} {'corners differ (px)':>20s} {'scores differ':>14s} {'ms before':>10s} {'ms engine':>10s}")
    for name in names:
        if not is_ours(name) and name not in S.MODELS:
            say(f"{name:20s} unknown model, skipped")
            continue
        plain, fast = Entry(name), Entry(name, trt="build")
        if fast.backend != "TRT":
            say(f"{name:20s} {'none':>7s}  comes only as an OpenVINO file or is not a network: stays on the CPU")
            continue
        same, n, corner, score, ms = 0, 0, 0.0, 0.0, [0.0, 0.0]
        fast.run(pictures[0])                                 # builds the engine if needed; the first call is slow
        for img in pictures:
            (a, ta), (b, tb) = plain.run(img), fast.run(img)
            ms = [ms[0] + ta, ms[1] + tb]
            pa, pb = plain.plates_above(a, 0.5), fast.plates_above(b, 0.5)
            same += len(pa) == len(pb)
            for p in pa:                                      # pair each plate with the nearest one of the engine
                near = min(pb, key=lambda q: np.abs(q["corners"] - p["corners"]).max(), default=None)
                if near is not None and np.abs(near["corners"] - p["corners"]).max() < 8:
                    n += 1
                    corner = max(corner, float(np.abs(near["corners"] - p["corners"]).max()))
                    score = max(score, abs(near["score"] - p["score"]))
        say(f"{name:20s} {'ok':>7s} {same:>10d}/{len(pictures)} {n:>7d} {corner:>20.2f} {score:>14.3f} "
            f"{ms[0] / len(pictures):>10.1f} {ms[1] / len(pictures):>10.1f}")
        del plain, fast
    log.close()


def text(img, words, at, size, colour, bold):
    cv2.putText(img, words, at, cv2.FONT_HERSHEY_SIMPLEX, size, colour, bold, cv2.LINE_AA)


def draw_plates(img, plates, unit):
    """Each plate: its outline in the colour the model gave it, with a black edge so it shows on any
    background, a white dot on each corner, and a filled label with the type and confidence."""
    size, bold = 0.7 * unit, max(2, round(2 * unit))
    for p in plates:
        colour, q = BGR[p["color"]], p["corners"].round().astype(np.int32)
        wide = float(np.ptp(p["corners"][:, 0]))
        line = int(np.clip(round(wide / 20), 1, max(2, round(3 * unit))))     # thinner on a small plate, so it stays visible
        cv2.polylines(img, [q], True, (0, 0, 0), line + 2 + 2 * (line > 1), cv2.LINE_AA)
        cv2.polylines(img, [q], True, colour, line, cv2.LINE_AA)
        for x, y in q:
            cv2.circle(img, (int(x), int(y)), line + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (int(x), int(y)), line + (line > 1), (255, 255, 255), -1, cv2.LINE_AA)
    for p in plates:                                          # labels last, so no outline runs through them
        colour, q = BGR[p["color"]], p["corners"]
        words = f"{p['type']} {100 * p['score']:.0f}%"
        (w, h), _ = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, size, bold)
        pad = round(5 * unit)
        x = int(np.clip(q[:, 0].min() - pad, 0, max(0, img.shape[1] - w - 2 * pad)))
        y = int(q[:, 1].min()) - round(10 * unit) - 2 * pad - h           # top of the label: above the plate
        if y < 0:
            y = min(img.shape[0] - h - 2 * pad, int(q[:, 1].max()) + round(10 * unit))
        cv2.rectangle(img, (x, y), (x + w + 2 * pad, y + h + 2 * pad), (0, 0, 0), -1)
        cv2.rectangle(img, (x + 2, y + 2), (x + w + 2 * pad - 2, y + h + 2 * pad - 2), colour, -1)
        text(img, words, (x + pad, y + pad + h), size, (0, 0, 0) if p["color"] in DARK_TEXT else (255, 255, 255), bold)


def header(entry, ms, count, width, unit):
    """The strip above a tile: model name on the left (ours on green), backend, time and plates on the right."""
    high, size, bold = round(38 * unit / 2) * 2, 0.68 * unit, max(2, round(2 * unit))
    strip = np.full((high, width, 3), (30, 95, 30) if entry.ours else (45, 45, 45), np.uint8)
    used = f"  conf {entry.own_conf:.2f}" if entry.own_conf else ""
    right = f"{entry.backend}  {ms:.0f} ms  {count} plate{'' if count == 1 else 's'}{used}"
    (rw, rh), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, size, bold)
    left, room = entry.label, width - rw - round(30 * unit)
    lsize = size
    while cv2.getTextSize(left, cv2.FONT_HERSHEY_SIMPLEX, lsize, bold)[0][0] > room and lsize > 0.3:
        lsize -= 0.02                                         # a long name is written smaller, never cut off
    base = (high + rh) // 2
    text(strip, left, (round(10 * unit), base), lsize, (255, 255, 255), bold)
    text(strip, right, (width - rw - round(10 * unit), base), size, (0, 230, 255), bold)
    return strip


def grid(frame, entries, results, times, conf, tile_w, note=""):
    """One picture with a tile per model, in the order of --models, and a status line at the bottom."""
    h, w = frame.shape[:2]
    scale, unit = tile_w / w, tile_w / 640
    tile_h = round(h * scale / 2) * 2
    small = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    cols = math.ceil(math.sqrt(len(entries)))
    rows, tiles = math.ceil(len(entries) / cols), []
    for e, result, ms in zip(entries, results, times):
        plates = e.plates_above(result, conf)
        for p in plates:
            p["corners"] = p["corners"] * scale
        tile = small.copy()
        draw_plates(tile, plates, unit)
        tile = np.vstack([header(e, ms, len(plates), tile_w, unit), tile])
        cv2.rectangle(tile, (0, 0), (tile_w - 1, tile.shape[0] - 1), (0, 0, 0), 2)
        tiles.append(tile)
    tiles += [np.zeros_like(tiles[0])] * (rows * cols - len(tiles))
    foot = np.full((round(34 * unit / 2) * 2, cols * tile_w, 3), 20, np.uint8)
    text(foot, note, (round(10 * unit), foot.shape[0] - round(11 * unit)), 0.62 * unit, (255, 255, 255), max(1, round(2 * unit)))
    return np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)] + [foot])


class App:
    def __init__(self, args):
        self.args, self.conf = args, args.conf
        trt = "off" if args.no_trt or args.device == "cpu" or not torch.cuda.is_available() else "use"
        cuda = torch.cuda.is_available() and args.device != "cpu"
        NET["device"], NET["ours_ov"] = ov_device(args.ov, cuda), True
        cores = os.cpu_count() or 8
        if cuda:                                              # our models use the NVIDIA card: half the processor for the rest
            on_cpu = sum(not is_ours(n) and not (trt == "use" and (T.ENGINES / f"{n}.engine").exists()) for n in args.models)
            NET["threads"] = args.threads or max(2, cores // 2 // max(on_cpu, 1))
        else:                                                 # everything on OpenVINO: share all the cores
            NET["threads"] = args.threads or max(1, cores // max(len(args.models), 1))
        if NET["device"] != "CPU":
            print(f"OpenVINO device: {NET['device']}. The first start prepares each network for it (a minute or two); "
                  "later starts are quick.", flush=True)
        sides = [x for x in map(input_side, args.models) if x]
        self.detail = None if args.native else (args.detail or min(sides, default=S.Ours.size))
        self.given = ""                                       # what the models were given, for the bottom line
        print("loading models ...", flush=True)
        self.entries = [Entry(n, args.device, args.deployed, trt) for n in args.models]
        for e in self.entries:
            how = f"CPU, {NET['threads']} threads" if e.backend == "CPU" else e.backend
            why = ""
            if trt == "use" and e.backend != "TRT":
                why = f"  ({e.why})" if not e.ours else "  (no engine built yet)"
            elif e.why and e.backend != "TRT" and e.why != "not a network":
                why = f"  ({e.why})"
            size = S.INFO.get(e.name, ("", "the frame as it is"))[1] if not e.ours else f"{S.Ours.size}"
            print(f"  {e.name:20s} {how:16s} input {size:20s} {e.label}{why}" + (f"  (own threshold {e.own_conf})" if e.own_conf else ""))
        if self.detail:
            print(f"  same detail for all: every frame is reduced to {self.detail} px on its longer side before any model "
                  "gets it (--native: each model resizes the original itself)")
        else:
            print("  --native: each model resizes the original frame to its own input size (larger inputs see more detail)")
        if any(e.ours and e.backend == "cpu" for e in self.entries):
            print("  SLOW: some of our models are in plain PyTorch on the processor (\"cpu\" above). The reason is in brackets "
                  "on their lines. The ready-made OpenVINO files (runs/openvino, zip 4 of tools/pack_compare.py) avoid the conversion.")
        if trt == "use" and any(e.backend != "TRT" and (e.ours or e.why == "no engine built yet") for e in self.entries):
            print("  to build the missing engines: python -I compare.py build --models " + " ".join(
                e.name for e in self.entries if e.backend != "TRT" and (e.ours or e.why == "no engine built yet")))
        self.pool = ThreadPoolExecutor(max_workers=len(self.entries))
        blank = np.zeros((480, 640, 3), np.uint8)
        self.run_all(blank)                                   # the first call of each model is slow: do it now
        self.paused = self.quit = self.window_open = False

    def run_all(self, frame):
        """Every model on the same frame, all at once. -> results, times in ms (in the order of the models)."""
        seen, s = reduce_frame(frame, self.detail) if self.detail else (frame, 1.0)
        self.given = (f"all models given {seen.shape[1]} x {seen.shape[0]}" if self.detail
                      else "native: each model resizes the original")
        done = [f.result() for f in [self.pool.submit(e.run, seen) for e in self.entries]]
        results = [(d[0][0] / s,) + d[0][1:] for d in done]   # corners back to the original frame's pixels
        return results, [d[1] for d in done]

    def count(self, results, times):
        for e, result, ms in zip(self.entries, results, times):
            plates = e.plates_above(result, self.conf)
            e.frames, e.ms_sum = e.frames + 1, e.ms_sum + ms
            e.with_plate, e.plates = e.with_plate + bool(plates), e.plates + len(plates)

    def picture(self, frame, results, times, note):
        return grid(frame, self.entries, results, times, self.conf, self.args.tile, f"{note}  conf {self.conf:.2f}  {self.given}")

    def show(self, make, wait=1):
        """Show make() and handle the keys. wait=0: stay until a key is pressed. make is called again
        when the confidence changes, so a paused picture follows + and -."""
        img = make()
        if not self.window_open:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            fit = min(1800 / img.shape[1], 940 / img.shape[0], 1.0)
            cv2.resizeWindow(WINDOW, int(img.shape[1] * fit), int(img.shape[0] * fit))
            self.window_open = True
        while True:
            cv2.imshow(WINDOW, img)
            still = self.paused or not wait
            key = cv2.waitKey(20 if still else wait) & 0xFF
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
                self.quit = True
                return
            if key == ord(" "):
                self.paused = not self.paused and wait != 0
            elif key in (ord("+"), ord("="), ord("-"), ord("_")):
                step = 0.05 if key in (ord("+"), ord("=")) else -0.05
                self.conf = min(0.95, max(0.05, round(self.conf + step, 2)))
                img = make()
            elif key == ord("s"):
                out = detect.OUT / f"compare_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                detect.write_image(out, img)
                print("saved", out)
            elif key != 255 and not wait:                     # any other key ends a still picture
                return
            if not still and not self.paused:
                return

    def summary(self):
        if not self.entries[0].frames:
            return
        own = " (open-source models at their own thresholds)" if self.args.deployed else ""
        print(f"\nFrames: {self.entries[0].frames}, confidence {self.conf:.2f}{own}; {self.given}. Counts, not accuracy (no labels); "
              "times with all models running at once:")
        print(f"  {'model':40s} {'runs on':>8s} {'ms per frame':>12s} {'frames with a plate':>20s} {'plates per frame':>17s}")
        for e in self.entries:
            print(f"  {e.label[:40]:40s} {e.backend:>8s} {e.ms_sum / e.frames:12.1f} {e.with_plate / e.frames:20.1%} {e.plates / e.frames:17.2f}")

    # ---- one image ----------------------------------------------------------
    def image(self, path):
        img = detect.read_image(path)
        if img is None:
            sys.exit(f"could not read {path}")
        results, times = self.run_all(img)
        self.count(results, times)
        out = detect.OUT / f"{path.stem}_compare.jpg"
        detect.write_image(out, self.picture(img, results, times, path.name))
        print("saved", out)
        if not self.args.no_show:
            self.show(lambda: self.picture(img, results, times, path.name), wait=0)

    # ---- a video file: every model sees every frame -------------------------
    def video(self, path):
        cap, tmp = cv2.VideoCapture(str(path)), None
        if not cap.isOpened():                                # OpenCV cannot open some non-English paths on Windows
            tmp = detect.OUT / f"_tmp{path.suffix}"
            detect.OUT.mkdir(exist_ok=True)
            tmp.write_bytes(path.read_bytes())
            cap = cv2.VideoCapture(str(tmp))
        if not cap.isOpened():
            sys.exit(f"could not open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 1000 else 30.0
        total, out, sink, n, read = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), detect.OUT / f"{path.stem}_compare.mp4", None, 0, 0
        t0 = time.perf_counter()
        while not self.quit and (not self.args.frames or n < self.args.frames):
            ok, frame = cap.read()
            if not ok:
                break
            read += 1
            if (read - 1) % self.args.every:
                continue
            results, times = self.run_all(frame)
            self.count(results, times)
            n += 1
            of = f"/{total}" if total > 0 else ""             # some AVI files do not store their length
            note = f"frame {read}{of}  {n / (time.perf_counter() - t0):.1f} frames per second"
            img = self.picture(frame, results, times, note)
            if sink is None:
                detect.OUT.mkdir(exist_ok=True)
                sink = detect.open_writer(out, fps / self.args.every, img.shape[1], img.shape[0])
            sink.write(img)
            if not self.args.no_show:
                self.show(lambda: self.picture(frame, results, times, note))
            elif n % 50 == 0:
                print(f"  {read}{of} frames", flush=True)
        cap.release()
        if tmp:
            tmp.unlink()
        if sink is not None:
            sink.release()
            print("saved", out)

    # ---- a camera: always the newest frame -----------------------------------
    def webcam(self, number):
        cap = cv2.VideoCapture(number, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            sys.exit(f"Could not open camera {number}. Is another program using it?")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        latest, fresh, stop = [None], threading.Event(), threading.Event()

        def reader():
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                latest[0] = frame
                fresh.set()
            stop.set()
            fresh.set()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        sink, out, n, start, written = None, detect.OUT / f"webcam_compare_{time.strftime('%Y%m%d_%H%M%S')}.mp4", 0, None, 0
        print("q or Esc in the window quits")
        while not self.quit and (not self.args.frames or n < self.args.frames):
            if not fresh.wait(timeout=5) or stop.is_set():
                print("the camera stopped sending pictures")
                break
            fresh.clear()
            frame = latest[0].copy()
            t = time.perf_counter()
            results, times = self.run_all(frame)
            now = time.perf_counter()
            self.count(results, times)
            n += 1
            note = f"all models together: {1 / max(now - t, 1e-6):.1f} frames per second"
            if self.args.save:
                img = self.picture(frame, results, times, note)
                if sink is None:
                    detect.OUT.mkdir(exist_ok=True)
                    sink, start = detect.open_writer(out, 30.0, img.shape[1], img.shape[0]), now
                while written <= (now - start) * 30.0:        # keep the recording at true speed
                    sink.write(img)
                    written += 1
            if not self.args.no_show:
                self.show(lambda: self.picture(frame, results, times, note))
        stop.set()
        thread.join(timeout=2)
        cap.release()
        if sink is not None:
            sink.release()
            print("saved", out)


def main():
    sys.stdout.reconfigure(errors="replace")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="video, image, 'webcam', 'obs', a camera number, 'list' or 'build'")
    p.add_argument("--models", nargs="+")
    p.add_argument("--no-trt", action="store_true")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--deployed", action="store_true")
    p.add_argument("--detail", type=int)
    p.add_argument("--native", action="store_true")
    p.add_argument("--device", choices=["auto", "cpu"], default="auto")
    p.add_argument("--ov")
    p.add_argument("--threads", type=int)
    p.add_argument("--tile", type=int, default=640)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--frames", type=int)
    p.add_argument("--save", action="store_true")
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()
    args.tile, args.every = max(160, args.tile // 2 * 2), max(1, args.every)
    if args.source == "list":
        list_models()
        return
    if args.source == "build":
        build_engines(args.models)
        return
    args.models = args.models or [n for n in DEFAULT if n not in LAB or is_ours(n)]
    path = Path(args.source)
    camera = None if path.exists() else detect.pick_camera(args.source)
    if not path.exists() and camera is None:
        sys.exit(f"Not found: {args.source}")
    if path.exists() and path.suffix.lower() not in detect.IMAGES | detect.VIDEOS:
        sys.exit("Give one image or video. Supported: " + " ".join(sorted(detect.IMAGES | detect.VIDEOS)))
    app = App(args)
    try:
        if camera is not None:
            app.webcam(camera)
        elif path.suffix.lower() in detect.IMAGES:
            app.image(path)
        else:
            app.video(path)
    finally:
        app.summary()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
