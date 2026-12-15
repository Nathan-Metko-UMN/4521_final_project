"""Run the armor plate models on images, videos or a webcam and draw the detections.

Usage (from the project root):
    python detect.py clip.mp4                 video   -> preview + detections/clip_detected.mp4
    python detect.py photo.jpg                image   -> window  + detections/photo_detected.jpg
    python detect.py my_folder                every image and video in a folder, no window
    python detect.py webcam                   live, newest frame first; asks which camera if there are several
    python detect.py obs                      live from the OBS Virtual Camera (any part of a camera's name works)
    python detect.py cameras                  list the cameras and their numbers (a number works too: 0, 1, ...)

On Windows you can also drop a file or folder on detect.bat, or double-click it for the webcam.

Options:
    --model 1          1_aug (default, the most accurate), 1 (the one before it), 1_large or 2
    --run v4           which trained version, a folder under runs/ (default: v8 for 1_aug, v6 for 1_large, v4 for 1 and 2)
    --conf 0.5         lowest confidence to draw; higher = fewer false alarms
    --save             also record the webcam
    --no-show          no window, only save (fastest)
    --realtime         play a video at its own speed instead of as fast as possible
    --width 854        save videos at most this many pixels wide, for smaller files
                       (detection still uses the full picture)
    --exposure -7      webcam: fixed short exposure, like a robot camera (lower = darker)
    --roi X Y W H      only look inside this rectangle (left, top, width, height in picture pixels)

In the window, drag with the left mouse button to look only inside a rectangle (green outline).
The model then gets just that part at full size, so small plates in it are easier to find.

Keys in the window:
    q or Esc  quit        space  pause        m  switch model
    + / -     confidence  s      save the current picture
    r         remove the rectangle, look at the whole picture again

Colours: blue, red, or grey for an unlit plate. Text: plate type, confidence.
"""
import argparse
import ctypes
import queue
import sys
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "model"))
from model1 import Model1  # noqa: E402
from model1_aug import Model1Aug  # noqa: E402
from model1_large import Model1Large  # noqa: E402
from model2 import Model2  # noqa: E402
from shared import COLOR_NAMES, IMG_SIZE, TYPE_NAMES, letterbox  # noqa: E402

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv"}
DRAW_BGR = {"blue": (255, 150, 40), "red": (70, 70, 255), "grey": (200, 200, 200)}
WINDOW = "Armor plates"
OUT = ROOT / "detections"
DEFAULT_RUN = {"1_aug": "v8", "1_large": "v6", "1": "v4", "2": "v4"}
ROI_BGR, MIN_ROI = (90, 220, 90), 16                          # outline colour; smaller drags (a click) are ignored


class Detector:
    """Loads one trained model. detect(frames) takes BGR images of any size."""

    def __init__(self, model="1_aug", run=None):
        self.run = run = run or DEFAULT_RUN[str(model)]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.half = self.device.type == "cuda"
        ckpt = ROOT / "runs" / run / f"model{model}_best.pt"
        if not ckpt.exists():
            found = sorted({p.parent.relative_to(ROOT / "runs").as_posix() for p in (ROOT / "runs").rglob("model*_best.pt")})
            sys.exit(f"No trained model at {ckpt}\nAvailable for --run: {', '.join(found) or 'none'}")
        self.net = {"1": Model1, "2": Model2, "1_large": Model1Large, "1_aug": Model1Aug}[str(model)]()
        self.net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        self.net = self.net.to(self.device).eval().to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
        self.detect([np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)])          # first call is slow: do it now

    @torch.inference_mode()
    def detect(self, frames, conf=0.5, prepared=None):
        """-> for each frame a list of dicts: corners (4x2: TL, BL, BR, TR, in frame pixels), score, color, type.

        prepared: letterbox() results for the frames, if a reader thread already made them."""
        prepared = prepared or [letterbox(f) for f in frames]
        x = torch.from_numpy(np.stack([p[0] for p in prepared])).to(self.device)
        x = (x.flip(3).permute(0, 3, 1, 2).float() / 255).contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.half):
            raw = self.net(x)
        results = []
        for det, (_, scale, (left, top)) in zip(self.net.decode(raw.float(), conf), prepared):
            corners = (det["corners"].cpu().numpy() - (left, top)) / scale
            results.append([dict(corners=c, score=s, color=COLOR_NAMES[k], type=TYPE_NAMES[t]) for c, s, k, t in
                            zip(corners, det["score"].tolist(), det["color"].tolist(), det["type"].tolist())])
        return results


def draw(img, plates, note=""):
    """Draw detections on img (edited in place)."""
    unit = max(img.shape[:2]) / 1000                          # line and text size follow the picture size
    thick, font = max(1, round(2 * unit)), max(0.45, 0.6 * unit)
    for p in plates:
        colour, q = DRAW_BGR[p["color"]], p["corners"].round().astype(np.int32)
        cv2.polylines(img, [q], True, colour, thick, cv2.LINE_AA)
        text = f"{p['type']} {100 * p['score']:.0f}%"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, thick)
        x = int(np.clip(q[:, 0].min(), 0, max(0, img.shape[1] - w)))
        y = int(q[:, 1].min() - 6 * max(unit, 1))
        if y - h < 0:
            y = min(img.shape[0] - 4, int(q[:, 1].max() + h + 6 * max(unit, 1)))
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font, colour, thick, cv2.LINE_AA)
    if note:
        at = (int(10 * max(unit, 1)), int(26 * max(unit, 1)))
        cv2.putText(img, note, at, cv2.FONT_HERSHEY_SIMPLEX, font, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(img, note, at, cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thick, cv2.LINE_AA)
    return img


def read_image(path):
    data = np.fromfile(str(path), np.uint8)                   # also works for non-English file names
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if len(data) else None


def write_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


class App:
    def __init__(self, args):
        self.args, self.conf, self.model_no = args, args.conf, args.model
        self.detectors = {args.model: Detector(args.model, args.run)}
        self.paused, self.quit, self.window_open = False, False, False
        self.roi = None                                       # (left, top, right, bottom) in picture pixels
        if args.roi:
            x, y, w, h = args.roi
            self.roi = (x, y, x + w, y + h)
        self.drag, self.changed, self.shown_size = None, False, (0, 0)
        print(f"model {args.model} from runs/{self.detectors[args.model].run} on {self.detectors[args.model].device}")

    @property
    def detector(self):
        return self.detectors[self.model_no]

    def find(self, frames, prepared=None):
        """Detect in the selected rectangle, or in the whole picture. Corners are always in picture pixels."""
        if self.roi is None:
            return self.detector.detect(frames, self.conf, prepared)
        crops, corners = [], []
        for f in frames:
            x0, y0 = max(0, self.roi[0]), max(0, self.roi[1])
            crop = f[y0:max(0, self.roi[3]), x0:max(0, self.roi[2])]
            if min(crop.shape[:2]) < MIN_ROI:                 # rectangle lies outside this picture: use all of it
                crop, x0, y0 = f, 0, 0
            crops.append(crop)
            corners.append((x0, y0))
        results = self.detector.detect(crops, self.conf)
        for plates, corner in zip(results, corners):
            for p in plates:
                p["corners"] = p["corners"] + corner
        return results

    def on_mouse(self, event, x, y, flags, _):
        """Drag with the left button = select a rectangle. OpenCV gives x, y in picture pixels."""
        w, h = self.shown_size
        x, y = min(max(x, 0), w), min(max(y, 0), h)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y, x, y)
        elif self.drag is not None:
            if event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
                self.drag = (*self.drag[:2], x, y)
            elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_MOUSEMOVE):      # a move without the button: released outside
                if event == cv2.EVENT_LBUTTONUP:
                    self.drag = (*self.drag[:2], x, y)
                x0, x1 = sorted(self.drag[::2])
                y0, y1 = sorted(self.drag[1::2])
                self.drag = None
                if min(x1 - x0, y1 - y0) >= MIN_ROI:
                    self.roi, self.changed = (x0, y0, x1, y1), True
                    print(f"looking only inside --roi {x0} {y0} {x1 - x0} {y1 - y0}   (r = whole picture)")

    def show(self, img, wait=1, again=None):
        """Show a frame and handle keys and the mouse. wait=0: until a key is pressed or the window is closed.

        again: makes the picture anew, used when a setting changes while the picture stands still."""
        self.shown_size = (img.shape[1], img.shape[0])
        if not self.window_open:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            fit = min(1280 / img.shape[1], 760 / img.shape[0], 1.0 if max(img.shape) > 640 else 2.0)
            cv2.resizeWindow(WINDOW, int(img.shape[1] * fit), int(img.shape[0] * fit))
            cv2.setMouseCallback(WINDOW, self.on_mouse)
            self.window_open = True
        while True:
            box = self.drag or self.roi
            view = img
            if box:
                view = cv2.rectangle(img.copy(), box[:2], box[2:], ROI_BGR, max(1, round(max(img.shape[:2]) / 600)))
            cv2.imshow(WINDOW, view)
            still = self.paused or not wait or self.drag is not None       # the picture waits while you drag
            key = cv2.waitKey(20 if still else wait) & 0xFF
            stay = key == 255
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 or key in (ord("q"), 27):
                self.quit = True
            elif key == ord(" "):
                self.paused = not self.paused and wait != 0
            elif key in (ord("+"), ord("=")):
                self.conf, self.changed, stay = min(0.95, round(self.conf + 0.05, 2)), True, True
            elif key in (ord("-"), ord("_")):
                self.conf, self.changed, stay = max(0.05, round(self.conf - 0.05, 2)), True, True
            elif key == ord("r"):
                self.roi, self.drag, self.changed, stay = None, None, True, True
            elif key == ord("m"):
                self.model_no, self.changed, stay = (self.args.model if self.args.model != "2" else "1_aug") if self.model_no == "2" else "2", True, True
                if self.model_no not in self.detectors:
                    self.detectors[self.model_no] = Detector(self.model_no, self.args.run)
            elif key == ord("s"):
                out, stay = OUT / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.jpg", True
                write_image(out, img)
                print("saved", out)
            if self.quit:
                return
            if self.drag is None and (not self.paused if wait else not stay):
                self.changed = False
                return
            if self.changed and again:
                img = again()
            self.changed = False

    # ---- images ---------------------------------------------------------
    def images(self, paths, show):
        for path in paths:
            img = read_image(path)
            if img is None:
                print("could not read", path)
                continue
            out = OUT / f"{path.stem}_detected{path.suffix.lower() if path.suffix.lower() != '.webp' else '.jpg'}"

            def run():
                plates = self.find([img])[0]
                result = draw(img.copy(), plates)
                write_image(out, result)
                found = ", ".join(f"{p['color']} {p['type']} {100 * p['score']:.0f}%" for p in plates) or "no plates"
                print(f"{path.name}: {found} -> {out}")
                return result

            result = run()
            if show:
                self.show(result, wait=0, again=run)
                if self.quit:
                    return

    # ---- video files: read, detect and write run at the same time ---------
    def video(self, path, show):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            print("could not open", path)
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if 1 <= fps <= 1000 else 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = 1 if show else 16                               # bigger groups are faster but make the preview jerky
        todo, done, stop = queue.Queue(maxsize=48), queue.Queue(maxsize=48), threading.Event()
        out = OUT / f"{path.stem}_detected.mp4"
        OUT.mkdir(exist_ok=True)

        def put(q, item):
            while not stop.is_set():
                try:
                    return q.put(item, timeout=0.2)
                except queue.Full:
                    pass

        def reader():
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                put(todo, (frame, letterbox(frame)))
            put(todo, None)

        def writer():
            sink = None
            while (frame := done.get()) is not None:
                if self.args.width and frame.shape[1] > self.args.width:
                    h = round(frame.shape[0] * self.args.width / frame.shape[1] / 2) * 2
                    frame = cv2.resize(frame, (self.args.width // 2 * 2, h), interpolation=cv2.INTER_AREA)
                if sink is None:
                    sink = open_writer(out, fps, frame.shape[1], frame.shape[0])
                sink.write(frame)
            if sink is not None:
                sink.release()

        threads = [threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)]
        for t in threads:
            t.start()
        n, hits, t0, last, ended = 0, 0, time.perf_counter(), 0.0, False
        while not ended and not self.quit:
            batch = []
            while len(batch) < size and not ended:
                item = todo.get()
                if item is None:
                    ended = True
                else:
                    batch.append(item)
            if not batch:
                break
            frames = [b[0] for b in batch]
            for frame, plates in zip(frames, self.find(frames, [b[1] for b in batch])):
                n, hits = n + 1, hits + bool(plates)
                clean = frame.copy() if show else None
                draw(frame, plates)
                done.put(frame)
                if show:
                    if self.args.realtime:
                        time.sleep(max(0.0, t0 + n / fps - time.perf_counter()))
                    now = time.perf_counter()
                    if self.args.realtime or now - last > 1 / 60:          # drawing the window more often only costs time
                        last = now

                        def note():
                            return f"{n / (now - t0):.0f} FPS  model {self.model_no}  conf {self.conf:.2f}  {n}/{total}"

                        self.show(draw(frame.copy(), [], note()),
                                  again=lambda: draw(clean.copy(), self.find([clean])[0], note()))
                        if self.quit:
                            break
            if not show and n % 320 == 0:
                print(f"  {n}/{total} frames, {n / (time.perf_counter() - t0):.0f} per second", flush=True)
        stop.set()
        done.put(None)
        threads[1].join()
        threads[0].join(timeout=2)
        cap.release()
        took = time.perf_counter() - t0
        print(f"{path.name}: {n} frames in {took:.1f} s ({n / max(took, 1e-9):.0f} per second, video runs at {fps:.0f}), "
              f"plates in {hits} frames -> {out}")

    # ---- webcam: always work on the newest frame ---------------------------
    def webcam(self, number):
        cap = cv2.VideoCapture(number, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        if not cap.isOpened():
            sys.exit(f"Could not open camera {number}. Is another program using it? Other cameras: try 1 or 2.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))       # without this many webcams are slow at 720p
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.args.exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            cap.set(cv2.CAP_PROP_EXPOSURE, self.args.exposure)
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
        sink, sink_fps, out = None, 30.0, OUT / f"webcam_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        rate, before, start, written = 0.0, time.perf_counter(), None, 0
        print("q or Esc in the window quits")
        while not self.quit:
            if not fresh.wait(timeout=5) or stop.is_set():
                print("the camera stopped sending pictures")
                break
            fresh.clear()
            frame = latest[0].copy()
            t = time.perf_counter()
            plates = self.find([frame])[0]
            now = time.perf_counter()
            ms = 1000 * (now - t)
            rate = 0.9 * rate + 0.1 / max(now - before, 1e-6) if rate else 1 / max(now - before, 1e-6)
            before = now
            clean = None if self.args.no_show else frame.copy()
            draw(frame, plates)
            if self.args.save:
                if sink is None:
                    OUT.mkdir(exist_ok=True)
                    sink, start = open_writer(out, sink_fps, frame.shape[1], frame.shape[0]), now
                while written <= (now - start) * sink_fps:     # keep the recording at true speed
                    sink.write(frame)
                    written += 1
            if self.args.no_show:
                continue

            def note():
                return f"{rate:.0f} FPS  {ms:.1f} ms  model {self.model_no}  conf {self.conf:.2f}"

            self.show(draw(frame, [], note()), again=lambda: draw(clean.copy(), self.find([clean])[0], note()))
        stop.set()
        thread.join(timeout=2)
        cap.release()
        if sink is not None:
            sink.release()
            print("saved", out)


def list_cameras():
    """Camera names in the order OpenCV numbers them. Windows only (asks DirectShow, as OpenCV does)."""
    if sys.platform != "win32":
        return []
    ole, oleaut, ptr = ctypes.windll.ole32, ctypes.windll.oleaut32, ctypes.c_void_p

    def guid(text):
        return ctypes.create_string_buffer(uuid.UUID(text).bytes_le, 16)

    def call(obj, index, *args):                              # call method number `index` of a COM object
        table = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ptr))).contents
        types = [ctypes.c_ulong if isinstance(a, int) else ptr for a in args]
        args = [a if a is None or isinstance(a, int) else ctypes.cast(a, ptr) for a in args]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ptr, *types)(table[index])(obj, *args)

    names, devices, cameras = [], ptr(), ptr()
    ole.CoInitialize(None)
    if ole.CoCreateInstance(guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86"), None, 1,
                            guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), ctypes.byref(devices)) != 0:
        return names
    if call(devices, 3, guid("860BB310-5D01-11d0-BD3B-00A0C911CE86"), ctypes.pointer(cameras), 0) == 0:
        camera = ptr()
        while call(cameras, 3, 1, ctypes.pointer(camera), None) == 0:
            bag = ptr()
            if call(camera, 9, None, None, guid("55272A00-42CB-11CE-8135-00AA004BB851"), ctypes.pointer(bag)) == 0:
                value = (ctypes.c_uint64 * 3)()               # a VARIANT; its text pointer is the second field
                found = call(bag, 3, ctypes.c_wchar_p("FriendlyName"), value, None) == 0
                names.append(ctypes.wstring_at(value[1]) if found and value[1] else "unnamed camera")
                oleaut.VariantClear(value)
                call(bag, 2)
            call(camera, 2)
        call(cameras, 2)
    call(devices, 2)
    return names


def pick_camera(text):
    """'webcam', a number or part of a camera name -> camera number, or None if it is not a camera."""
    if text.isdigit():
        return int(text)
    names = list_cameras()
    if text.lower() != "webcam":
        return next((i for i, name in enumerate(names) if text.lower() in name.lower()), None)
    if len(names) > 1:
        print("Cameras:", *(f"  {i}  {name}" for i, name in enumerate(names)), sep="\n")
        try:
            answer = input("Which number? [0] ").strip()
        except EOFError:                                      # started without a keyboard, e.g. from a script
            answer = ""
        return int(answer) if answer.isdigit() else 0
    return 0


def open_writer(path, fps, w, h):
    """H.264 if Windows can encode it (plays everywhere), otherwise MPEG-4."""
    if sys.platform == "win32" and w % 2 == 0 and h % 2 == 0:
        sink = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, (w, h))
        if sink.isOpened():
            return sink
    sink = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not sink.isOpened():
        raise RuntimeError(f"could not write {path}")
    return sink


def main():
    sys.stdout.reconfigure(errors="replace")                  # file names the terminal cannot print must not stop us
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", nargs="+", help="image, video, folder, 'webcam', 'obs', 'cameras' or a camera number")
    p.add_argument("--model", choices=["1", "2", "1_large", "1_aug"], default="1_aug")
    p.add_argument("--run")
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--save", action="store_true")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--width", type=int)
    p.add_argument("--exposure", type=float)
    p.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    args = p.parse_args()
    if args.roi and min(args.roi[2:]) < MIN_ROI:
        p.error(f"--roi width and height must be at least {MIN_ROI}")

    if args.source == ["cameras"]:
        print("\n".join(f"{i}  {name}" for i, name in enumerate(list_cameras())) or "no cameras found")
        return
    if len(args.source) == 1 and not Path(args.source[0]).exists():
        camera = pick_camera(args.source[0])
        if camera is not None:
            App(args).webcam(camera)
            return
    files = []
    for s in map(Path, args.source):
        if not s.exists():
            sys.exit(f"Not found: {s}")
        files += sorted(f for f in s.iterdir() if f.is_file()) if s.is_dir() else [s]
    images = [f for f in files if f.suffix.lower() in IMAGES]
    videos = [f for f in files if f.suffix.lower() in VIDEOS]
    if not images and not videos:
        sys.exit("No images or videos found. Supported: " + " ".join(sorted(IMAGES | VIDEOS)))
    show = not args.no_show and len(files) == 1
    app = App(args)
    app.images(images, show)
    for v in videos:
        if app.quit:
            break
        app.video(v, show)


if __name__ == "__main__":
    main()
