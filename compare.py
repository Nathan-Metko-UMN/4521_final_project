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
                                   synthetic images only (v8 = the frozen model, v10) and four strong
                                   open-source detectors that can run as TensorRT engines (SZU 0526,
                                   SZU 2026 v8n, HEBUST c2psa 768, SZU 0708). Ours = any folder under runs/.
    --conf 0.5         lowest confidence to draw, the same for every model
    --deployed         open-source models use the threshold their own repository uses instead
    --no-trt           do not use TensorRT engines: ours on the graphics card with PyTorch, the
                       open-source models on the CPU with OpenVINO, as in tools/sota_compare.py
    --device cpu       run our models on the CPU as well (implies --no-trt)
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

TensorRT engines: `build` compiles each network for this graphics card (half precision) into
runs/engines/<name>.engine, a few minutes per model, once. After that every model with an engine runs
on the graphics card; the tile says TRT. Four open-source models come only as OpenVINO files
(tongji_yolov5, tongji_yolo11, tongji_yolov8, szu26_v5n): no engine can be built, they stay on the CPU.
`build` also runs each engine and the original side by side on 20 synthetic pictures and prints how
far the detections differ (runs/engines/build_log.txt). Code: tools/trt_engine.py.

The times are a rough guide only: all models run at the same moment and share the graphics card and
the processor. Measured speeds are in lab/final/RESULT.md. The counts printed at the end are counts,
not accuracy: a video has no labels.

How it works: the models and their pre- and post-processing come unchanged from tools/sota_compare.py
(MODELS for the open-source ones, Ours for a folder under runs/). No code from the downloaded
repositories is run.
"""
import argparse
import math
import os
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

DEFAULT = ["v8", "v10", "szu_0526", "szu26_v8n", "praysky_c2psa_768", "szu_0708"]      # all six can run as TensorRT engines
COLORS = ["blue", "red", "grey", "purple"]                    # colour ids as tools/sota_compare.py returns them
TYPES = {0: "sentry", 1: "1", 2: "3"}                         # every other id is a plate type outside the project
BGR = {"blue": (255, 170, 0), "red": (40, 40, 255), "grey": (235, 235, 235), "purple": (255, 70, 220)}
DARK_TEXT = {"blue", "grey"}                                  # label text is black on these, white on the others
WINDOW = "Compare models"
BUILD_OURS = ["v8", "v10", "v8_model2", "v10_model2"]         # engines `build` makes for our runs if no --models is given
SMALL_NETS = {"tiny_resnet", "mlp"}                           # number classifiers called once per plate: left on the CPU
NET = dict(threads=4, trt="off", name="", used="CPU")         # how the next open-source network is loaded


def compile_net(path):
    """Replaces tools/sota_compare.py's compile_ov: the same OpenVINO network with a fixed number of
    processor threads, or a TensorRT engine if one is wanted and possible. Nothing else changes."""
    path = Path(path)
    engine = T.ENGINES / f"{NET['name']}.engine"
    possible = path.suffix == ".onnx" and path.stem not in SMALL_NETS
    if possible and (NET["trt"] == "build" or (NET["trt"] == "use" and engine.exists())):
        NET["used"] = "TRT"
        return T.LazyEngine(path, NET["name"])
    if path.stem not in SMALL_NETS:
        NET["why"] = "no engine built yet" if possible else "OpenVINO file only, no engine possible"
    import openvino as ov
    core = ov.Core()
    return core.compile_model(core.read_model(str(path)), "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": NET["threads"]})


S.compile_ov = compile_net


class Entry:
    """One model: how to call it, its label and its running totals."""

    def __init__(self, name, device="auto", deployed=False, trt="off"):
        """trt: "off", "use" (an engine if its file exists) or "build" (make the engine if it is missing)."""
        self.name = name
        self.ours, self.why = is_ours(name), ""
        if self.ours:
            self.model = S.Ours(name)
            if device == "cpu" and self.model.dev.type != "cpu":
                self.model.net.to("cpu")
                self.model.dev = torch.device("cpu")
            self.backend = self.model.dev.type
            if self.backend == "cuda" and (trt == "build" or (trt == "use" and (T.ENGINES / f"{name}.engine").exists())):
                self.model.net = T.OursEngine(self.model.net, name, S.Ours.size)
                self.backend = "TRT"
            kind = "Model 2" if S.E.trained_model(name) == "model2_aug" else "Model 1"
            self.label = f"ours {name} ({kind})"
        elif name in S.MODELS:
            NET.update(trt=trt, name=name, used="CPU", why="not a network")
            self.model = S.MODELS[name]()
            self.backend, self.why = NET["used"], NET["why"]
            self.label = S.INFO.get(name, (name,))[0]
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


def is_ours(name):
    return any((ROOT / "runs" / name).glob("model*_aug_best.pt"))


def list_models():
    ours = sorted(p.parent.name for p in (ROOT / "runs").glob("*/model*_aug_best.pt"))
    print("Ours (folders under runs/):\n  " + " ".join(ours))
    print("Open-source (tools/sota_compare.py):")
    for name in S.MODELS:
        if not is_ours(name):
            print(f"  {name:20s} {S.INFO.get(name, ('',))[0]}")
    built = sorted(p.stem for p in T.ENGINES.glob("*.engine"))
    print("TensorRT engines built (runs/engines/):\n  " + (" ".join(built) or "none yet: python -I compare.py build"))


def build_engines(names):
    """Make the missing engines, then check each one against the original network on synthetic pictures."""
    names = names or BUILD_OURS + [n for n in S.MODELS if not is_ours(n)]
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
        on_cpu = sum(not is_ours(n) and not (trt == "use" and (T.ENGINES / f"{n}.engine").exists()) for n in args.models)
        NET["threads"] = args.threads or max(2, (os.cpu_count() or 8) // 2 // max(on_cpu, 1))
        print("loading models ...", flush=True)
        self.entries = [Entry(n, args.device, args.deployed, trt) for n in args.models]
        for e in self.entries:
            how = f"CPU, {NET['threads']} threads" if e.backend == "CPU" else e.backend
            why = ""
            if trt == "use" and e.backend != "TRT":
                why = f"  ({e.why})" if not e.ours else "  (no engine built yet)"
            print(f"  {e.name:20s} {how:16s} {e.label}{why}" + (f"  (own threshold {e.own_conf})" if e.own_conf else ""))
        if trt == "use" and any(e.backend != "TRT" and (e.ours or e.why == "no engine built yet") for e in self.entries):
            print("  to build the missing engines: python -I compare.py build --models " + " ".join(
                e.name for e in self.entries if e.backend != "TRT" and (e.ours or e.why == "no engine built yet")))
        self.pool = ThreadPoolExecutor(max_workers=len(self.entries))
        blank = np.zeros((480, 640, 3), np.uint8)
        self.run_all(blank)                                   # the first call of each model is slow: do it now
        self.paused = self.quit = self.window_open = False

    def run_all(self, frame):
        """Every model on the same frame, all at once. -> results, times in ms (in the order of the models)."""
        done = [f.result() for f in [self.pool.submit(e.run, frame) for e in self.entries]]
        return [d[0] for d in done], [d[1] for d in done]

    def count(self, results, times):
        for e, result, ms in zip(self.entries, results, times):
            plates = e.plates_above(result, self.conf)
            e.frames, e.ms_sum = e.frames + 1, e.ms_sum + ms
            e.with_plate, e.plates = e.with_plate + bool(plates), e.plates + len(plates)

    def picture(self, frame, results, times, note):
        return grid(frame, self.entries, results, times, self.conf, self.args.tile, f"{note}  conf {self.conf:.2f}")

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
        print(f"\nFrames: {self.entries[0].frames}, confidence {self.conf:.2f}{own}. Counts, not accuracy (no labels); "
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
    p.add_argument("--device", choices=["auto", "cpu"], default="auto")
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
    args.models = args.models or DEFAULT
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
