"""Run open-source RoboMaster armor detectors on our real test frames and score them like our models.

Usage (from the project root):
    python -I tools/sota_compare.py run [model ...]     # detections -> data/sota_cache/<model>.json
    python -I tools/sota_compare.py score               # print the scores
    python -I tools/sota_compare.py report              # -> results/sota_compare.md

The downloaded repositories in data/external_models/ are untrusted: none of their code is run. Their
pre- and post-processing was read as text and is re-implemented below; only their ONNX / OpenVINO IR
weight files are loaded, with OpenVINO (CPU). Run with python -I.

All models are scored in original-image pixels (box IoU is unchanged by the letterbox scale and shift,
so this gives the same numbers as tools/finetune_real.py; the "ours" models check that).
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_real as E  # noqa: E402

EXT = E.ROOT / "data/external_models"
CACHE = E.ROOT / "data/sota_cache"
SPLITS = {"dev": ["taber_outside1", "taber_inside1", "taber_inside2"], "dev_mixed": ["mixed_seen"],
          "heldout (gkd)": ["gkd_train", "gkd_test"],
          "blind": ["mixed_new", "qdu_damo", "qdu_gimbal_0507", "qdu_gimbal_0509"],
          "blind: qdu": ["qdu_damo", "qdu_gimbal_0507", "qdu_gimbal_0509"], "blind: mixed_new": ["mixed_new"]}
FLOOR = 0.02            # keep detections down to this score, as for our models, so AP sees the whole curve
OTHER = 9               # a type id that never matches (numbers other than sentry, 1, 3)


def frames(groups):
    """(group, image path, labels (M, 10) in original pixels) for images where every plate is one of ours."""
    for g in groups:
        for img in sorted((E.REAL / g / "images").glob("*.jpg")):
            lab = E.REAL / g / "labels" / f"{img.stem}.txt"
            gt = np.loadtxt(lab, dtype=np.float32, ndmin=2).reshape(-1, 10) if lab.stat().st_size else np.zeros((0, 10), np.float32)
            if E.only_ours(gt):
                yield g, img, gt


def ours_type(n):
    return {0: 0, 1: 1, 3: 2}.get(n, OTHER)       # sentry, 1, 3 -> our ids


# ---------------------------------------------------------------------------------------------
# Our models: letterbox to 416 as in src/model/shared.py, then map corners back to original pixels
# ---------------------------------------------------------------------------------------------
class Ours:
    size = 416

    def __init__(self, run):
        self.shared, classes = E.load_version("regular")
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        name = E.trained_model(run)
        self.net = E.load_model(classes[name], run, name, self.dev)

    def __call__(self, bgr):
        img, s, (left, top) = self.shared.letterbox(bgr)
        x = torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1).float()[None].to(self.dev) / 255
        with torch.no_grad():
            d = self.net.decode(self.net(x), FLOOR)[0]
        c = (d["corners"].cpu() - torch.tensor([left, top])) / s
        return c.numpy(), d["score"].cpu().numpy(), d["color"].cpu().numpy(), d["type"].cpu().numpy()


# ---------------------------------------------------------------------------------------------
# External networks (OpenVINO, CPU). Preprocessing shared by all repos read: resize keeping aspect
# ratio, paste at the TOP-LEFT of a black square, BGR -> RGB, /255, NCHW.
# ---------------------------------------------------------------------------------------------
def compile_ov(path):
    import openvino as ov
    core = ov.Core()
    return core.compile_model(core.read_model(str(path)), "CPU", {"PERFORMANCE_HINT": "LATENCY"})


def topleft_letterbox(bgr, size):
    scale = min(size / bgr.shape[0], size / bgr.shape[1])
    h, w = int(bgr.shape[0] * scale), int(bgr.shape[1] * scale)
    out = np.zeros((size, size, 3), np.uint8)
    out[:h, :w] = cv2.resize(bgr, (w, h))
    return out[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255, scale


def nms(quads, scores, iou):
    """cv::dnn::NMSBoxes on the axis-aligned boxes of the quads (as sp_vision_25 / rmcs_auto_aim_v2)."""
    if not len(scores):
        return []
    lo, hi = quads.min(1), quads.max(1)
    boxes = [[float(a[0]), float(a[1]), float(b[0] - a[0]), float(b[1] - a[1])] for a, b in zip(lo, hi)]
    return np.array(cv2.dnn.NMSBoxes(boxes, scores.tolist(), FLOOR, iou)).reshape(-1)


class YoloV5Armor:
    """Shenzhen University RobotPilots format (also sp_vision_25 assets/yolov5.xml): (1, 25200, 22) rows
    = 4 corners (tl, bl, br, tr) in input pixels, objectness logit, colour scores (blue, red, gray,
    purple), number scores (sentry, 1, 2, 3, 4, 5, outpost, base small, base large).
    Sources: sp_vision_25 tasks/auto_aim/yolos/yolov5.cpp; rmcs_auto_aim_v2 src/module/detector/models/
    shenzhen.hpp and armor_detection.cpp (sigmoid on the objectness, NMS 0.3)."""
    size = 640

    def __init__(self, path):
        self.net = compile_ov(path)

    def __call__(self, bgr):
        x, scale = topleft_letterbox(bgr, self.size)
        out = self.net(x)[0][0]
        score = 1 / (1 + np.exp(-out[:, 8]))
        out, score = out[score >= FLOOR], score[score >= FLOOR]
        quads = out[:, :8].reshape(-1, 4, 2) / scale
        keep = nms(quads, score, 0.3)
        color = np.array([0, 1, 2, 3])[out[keep, 9:13].argmax(1)] if len(keep) else np.zeros(0, int)
        num = out[keep, 13:22].argmax(1) if len(keep) else np.zeros(0, int)
        return quads[keep], score[keep], color, np.array([ours_type(int(n)) for n in num], int)


class ArmorUlm:
    """BIT 追梦 armor-ulm (YOLO26 + YOLO-ULM blocks), ONNX with dynamic H/W. Output (1, 26, anchors):
    box cx cy w h, 7 vehicle probabilities (already sigmoid),
    4 x (x, y, v) corners lt lb rb rt in input pixels, 3 colour logits (red, blue, gray).
    Vehicle ids: 0 sentry, 1-4 numbers 1-4, 5 outpost, 6 base. Preprocessing: Ultralytics letterbox,
    centred, gray 114, RGB, /255. Post-processing as its docs/output-decode.md suggests: per-class NMS
    at IoU 0.5, then drop a box mostly inside a better one (inter / smaller area >= 0.6).
    Source: README.md, docs/output-decode.md, docs/dataset-format.md (commit in armor-ulm/COMMIT)."""

    def __init__(self, path, size):
        self.net, self.size = compile_ov(path), size

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = round(h * r), round(w * r)
        dh, dw = (self.size - nh) / 2, (self.size - nw) / 2
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        top, left = round(dh - 0.1), round(dw - 0.1)                         # as Ultralytics LetterBox
        img[top:top + nh, left:left + nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = img[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        out = self.net(x)[0][0].T                                            # (anchors, 26)
        cls = out[:, 4:11]
        score, vid = cls.max(1), cls.argmax(1)
        keep = score >= FLOOR
        out, score, vid = out[keep], score[keep], vid[keep]
        quads = out[:, 11:23].reshape(-1, 4, 3)[..., :2].copy()
        quads[..., 0] = (quads[..., 0] - left) / r
        quads[..., 1] = (quads[..., 1] - top) / r
        b = out[:, :4]
        xyxy = np.stack([(b[:, 0] - b[:, 2] / 2 - left) / r, (b[:, 1] - b[:, 3] / 2 - top) / r,
                         (b[:, 0] + b[:, 2] / 2 - left) / r, (b[:, 1] + b[:, 3] / 2 - top) / r], 1)
        if len(score):
            boxes = [[float(a), float(c), float(e - a), float(d - c)] for a, c, e, d in xyxy]
            idx = np.array(cv2.dnn.NMSBoxesBatched(boxes, score.tolist(), vid.tolist(), FLOOR, 0.5)).reshape(-1)
            idx = idx[np.argsort(-score[idx])]
            area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
            kept = []
            for i in idx:                                                    # containment suppression
                ok = True
                for j in kept:
                    iw = min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0])
                    ih = min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1])
                    if iw > 0 and ih > 0 and iw * ih / max(min(area[i], area[j]), 1e-6) >= 0.6:
                        ok = False
                        break
                if ok:
                    kept.append(i)
            idx = np.array(kept, int)
        else:
            idx = np.zeros(0, int)
        color = np.array([1, 0, 2])[out[idx, 23:26].argmax(1)] if len(idx) else np.zeros(0, int)   # red, blue, gray -> ours
        return quads[idx], score[idx], color, np.array([ours_type(int(v)) for v in vid[idx]], int)


# sp_vision_25 tasks/auto_aim/armor.hpp: armor_properties (class id -> colour, name) for yolo11's 38 classes
SP_COLOR = {"blue": 0, "red": 1, "extinguish": 2, "purple": 3}
SP_PROPS = ([(c, n) for n in ("sentry", 1, 2, 3, 4, 5, "outpost") for c in ("blue", "red", "extinguish")]
            + [(c, "base") for c in ("blue", "red", "extinguish", "purple")] * 2
            + [(c, n) for n in (3, 4, 5) for c in ("blue", "red", "extinguish")])
SP_NAMES = [1, 2, 3, 4, 5, "sentry", "outpost", "base", "not_armor"]        # ArmorName enum order


def sp_type(name):
    return 0 if name == "sentry" else ours_type(name) if isinstance(name, int) else OTHER


class UltralyticsPose:
    """yolov8-pose / yolo11-pose export: (1, 4 + classes + 8, anchors); score = best class probability,
    NMS 0.3 on the predicted box, 4 keypoints = light-bar ends in input pixels.
    Source: sp_vision_25 tasks/auto_aim/yolos/yolo11.cpp and yolov8.cpp."""

    def __init__(self, path, size, n_cls, classifier=None):
        self.net, self.size, self.n_cls = compile_ov(path), size, n_cls
        self.classifier = compile_ov(classifier) if classifier else None

    def __call__(self, bgr):
        x, scale = topleft_letterbox(bgr, self.size)
        out = self.net(x)[0][0].T
        cls = out[:, 4:4 + self.n_cls]
        score, cid = cls.max(1), cls.argmax(1)
        sel = score >= FLOOR
        out, score, cid = out[sel], score[sel], cid[sel]
        quads = out[:, 4 + self.n_cls:4 + self.n_cls + 8].reshape(-1, 4, 2) / scale
        xywh = out[:, :4] / scale
        boxes = [[float(a - c / 2), float(b - d / 2), float(c), float(d)] for a, b, c, d in xywh]
        keep = np.array(cv2.dnn.NMSBoxes(boxes, score.tolist(), FLOOR, 0.3), int).reshape(-1)
        quads, score, cid = quads[keep], score[keep], cid[keep]
        color = np.array([SP_COLOR[SP_PROPS[c][0]] for c in cid], int)
        if self.classifier is None:
            types = np.array([sp_type(SP_PROPS[c][1]) for c in cid], int)
        else:
            types = np.array([sp_type(self.classify(bgr, q)) for q in quads], int)
        return quads, score, color, types

    def classify(self, bgr, q):
        """yolov8.cpp get_pattern + classifier.cpp: crop the plate (light bars stretched 1.125x up and
        down), grey, letterbox top-left into 32 x 32, tiny_resnet.onnx -> ArmorName."""
        p = q[np.argsort(q[:, 1])]                                # sort_keypoints: tl, tr, br, bl
        top, bot = p[:2][np.argsort(p[:2, 0])], p[2:][np.argsort(p[2:, 0])]
        p = np.stack([top[0], top[1], bot[1], bot[0]])
        ml, dl = (p[0] + p[3]) / 2, (p[3] - p[0]) * 1.125
        mr, dr = (p[2] + p[1]) / 2, (p[2] - p[1]) * 1.125
        tl, bl, tr, br = ml - dl, ml + dl, mr - dr, mr + dr
        x0, y0 = max(int(min(tl[0], bl[0])), 0), max(int(min(tl[1], tr[1])), 0)
        x1, y1 = min(int(max(tr[0], br[0])), bgr.shape[1]), min(int(max(bl[1], br[1])), bgr.shape[0])
        if x1 <= x0 or y1 <= y0:
            return "not_armor"
        gray = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        s = min(32 / gray.shape[1], 32 / gray.shape[0])
        h, w = int(gray.shape[0] * s), int(gray.shape[1] * s)
        if not h or not w:
            return "not_armor"
        inp = np.zeros((32, 32), np.uint8)
        inp[:h, :w] = cv2.resize(gray, (w, h))
        logits = self.classifier(inp[None, None].astype(np.float32) / 255)[0][0]
        return SP_NAMES[int(logits.argmax())]


# ---------------------------------------------------------------------------------------------
# chenjunnn/rm_auto_aim armor_detector: light bars by threshold + geometry, number by mlp.onnx.
# Default parameters from src/detector_node.cpp. Both enemy colours are searched.
# ---------------------------------------------------------------------------------------------
class Light:
    def __init__(self, contour):
        self.rect = cv2.minAreaRect(contour)
        p = cv2.boxPoints(self.rect)
        p = p[np.argsort(p[:, 1], kind="stable")]
        self.top, self.bottom = (p[0] + p[1]) / 2, (p[2] + p[3]) / 2
        self.center = np.float32(self.rect[0])
        self.length = float(np.linalg.norm(self.top - self.bottom))
        self.width = float(np.linalg.norm(p[0] - p[1]))
        self.tilt = np.degrees(np.arctan2(abs(self.top[0] - self.bottom[0]), abs(self.top[1] - self.bottom[1])))
        self.pts = p
        self.color = None


class RmAutoAim:
    binary_thres = 160
    light = dict(min_ratio=0.1, max_ratio=0.4, max_angle=40.0)
    armor = dict(min_light_ratio=0.7, min_small=0.8, max_small=3.2, min_large=3.2, max_large=5.5, max_angle=35.0)
    labels = ["1", "2", "3", "4", "5", "outpost", "guard", "base", "negative"]

    def __init__(self, path):
        self.net = compile_ov(path)

    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)                     # the ROS node works on rgb8
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, self.binary_thres, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lights = []
        for cnt in contours:
            if len(cnt) < 5:
                continue
            L = Light(cnt)
            if not (self.light["min_ratio"] < L.width / max(L.length, 1e-9) < self.light["max_ratio"] and L.tilt < self.light["max_angle"]):
                continue
            x0, y0 = int(np.floor(L.pts[:, 0].min())), int(np.floor(L.pts[:, 1].min()))
            x1, y1 = int(np.ceil(L.pts[:, 0].max())) + 1, int(np.ceil(L.pts[:, 1].max())) + 1
            if x0 < 0 or y0 < 0 or x1 > rgb.shape[1] or y1 > rgb.shape[0]:
                continue
            mask = np.zeros(binary.shape, np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            inside = mask[y0:y1, x0:x1] > 0
            roi = rgb[y0:y1, x0:x1].astype(np.int64)
            L.color = 0 if roi[..., 0][inside].sum() > roi[..., 2][inside].sum() else 1   # RED = 0, BLUE = 1
            lights.append(L)
        found = []
        for i, a in enumerate(lights):
            for b in lights[i + 1:]:
                if a.color != b.color or self.contains(a, b, lights):
                    continue
                kind = self.is_armor(a, b)
                if kind:
                    found.append((a, b, kind))
        quads, scores, colors, types = [], [], [], []
        for a, b, kind in found:
            left, right = (a, b) if a.center[0] < b.center[0] else (b, a)
            label, conf = self.classify(rgb, left, right, kind)
            if label == "negative":                                     # ignore_classes default
                continue
            if (kind == "large" and label in ("outpost", "2", "guard")) or (kind == "small" and label in ("1", "base")):
                continue                                                # mismatch_armor_type
            quads.append(np.stack([left.top, right.top, right.bottom, left.bottom]))
            scores.append(conf)
            colors.append({0: 1, 1: 0}[a.color])                        # their RED 0 / BLUE 1 -> ours
            types.append(0 if label == "guard" else ours_type(int(label)) if label.isdigit() else OTHER)
        return (np.array(quads, np.float32).reshape(-1, 4, 2), np.array(scores, np.float32),
                np.array(colors, int), np.array(types, int))

    @staticmethod
    def contains(a, b, lights):
        x, y, w, h = cv2.boundingRect(np.float32([a.top, a.bottom, b.top, b.bottom]))
        inside = lambda p: x <= p[0] < x + w and y <= p[1] < y + h
        for t in lights:
            if np.array_equal(t.center, a.center) or np.array_equal(t.center, b.center):
                continue
            if inside(t.top) or inside(t.bottom) or inside(t.center):
                return True
        return False

    def is_armor(self, a, b):
        p = self.armor
        ratio = min(a.length, b.length) / max(a.length, b.length, 1e-9)
        dist = float(np.linalg.norm(a.center - b.center)) / ((a.length + b.length) / 2)
        d = a.center - b.center
        angle = np.degrees(abs(np.arctan(d[1] / d[0]))) if d[0] != 0 else 90.0
        ok_dist = p["min_small"] <= dist < p["max_small"] or p["min_large"] <= dist < p["max_large"]
        if ratio > p["min_light_ratio"] and ok_dist and angle < p["max_angle"]:
            return "large" if dist > p["min_large"] else "small"
        return None

    def classify(self, rgb, left, right, kind):
        """number_classifier.cpp extractNumbers + classify."""
        light_len, warp_h = 12, 28
        warp_w = 32 if kind == "small" else 54
        top_y = (warp_h - light_len) // 2 - 1
        bot_y = top_y + light_len
        src = np.float32([left.bottom, left.top, right.top, right.bottom])
        dst = np.float32([[0, bot_y], [0, top_y], [warp_w - 1, top_y], [warp_w - 1, bot_y]])
        img = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (warp_w, warp_h))
        img = img[:, (warp_w - 20) // 2:(warp_w - 20) // 2 + 20]
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        logits = self.net((img.astype(np.float32) / 255).reshape(1, 20, 28, 1))[0][0]
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        return self.labels[int(prob.argmax())], float(prob.max())


# ---------------------------------------------------------------------------------------------
SP, RMCS, RMA = EXT / "sp_vision_25/assets", EXT / "rmcs_auto_aim_v2/models", EXT / "rm_auto_aim/armor_detector/model"
ULM = EXT / "armor-ulm"           # weights/*.onnx only, from github.com/zz17360039377-sys/armor-ulm
MODELS = {
    "v8": lambda: Ours("v8"), "v8_seed1": lambda: Ours("v8_seed1"),
    "ft_v8": lambda: Ours("ft_v8"), "ft_v8_seed1": lambda: Ours("ft_v8_seed1"),
    "real_only": lambda: Ours("real_only"), "real_only_seed1": lambda: Ours("real_only_seed1"),
    "szu_0526": lambda: YoloV5Armor(RMCS / "shenzhen-0526.onnx"),
    "szu_0708": lambda: YoloV5Armor(RMCS / "shenzhen-0708.onnx"),
    "tongji_yolov5": lambda: YoloV5Armor(SP / "yolov5.xml"),
    "tongji_yolo11": lambda: UltralyticsPose(SP / "yolo11.xml", 640, 38),
    "tongji_yolov8": lambda: UltralyticsPose(SP / "yolov8.xml", 416, 2, classifier=SP / "tiny_resnet.onnx"),
    "rm_auto_aim": lambda: RmAutoAim(RMA / "mlp.onnx"),
    "armor_ulm_640": lambda: ArmorUlm(ULM / "armor-ulm-640.onnx", 640),
    "armor_ulm_416": lambda: ArmorUlm(ULM / "armor-ulm-416.onnx", 416),
}
# threshold each repo actually uses before passing a plate on (its config files)
DEPLOYED = {"szu_0526": 0.7, "szu_0708": 0.7, "tongji_yolov5": 0.8, "tongji_yolo11": 0.8, "tongji_yolov8": 0.7,
            "rm_auto_aim": 0.7}


def run(names):
    CACHE.mkdir(parents=True, exist_ok=True)
    groups = sorted({g for gs in SPLITS.values() for g in gs})
    for name in names:
        det, times = {}, []
        model = MODELS[name]()
        for g, img_path, _ in frames(groups):
            bgr = cv2.imread(str(img_path))
            t = time.perf_counter()
            q, s, c, k = model(bgr)
            times.append(time.perf_counter() - t)
            det[f"{g}/{img_path.name}"] = [np.round(q, 2).tolist(), np.round(s, 4).tolist(), c.tolist(), k.tolist()]
        ms = 1000 * float(np.median(times[5:]))
        (CACHE / f"{name}.json").write_text(json.dumps({"ms_per_frame": ms, "frames": len(det), "det": det}))
        print(f"{name}: {len(det)} frames, median {ms:.1f} ms/frame", flush=True)


def score_model(name, shared, th):
    data = json.loads((CACHE / f"{name}.json").read_text())
    rows = {}
    for split, groups in SPLITS.items():
        D, P, n = [], [], 0
        for g, img_path, gt in frames(groups):
            q, s, c, k = data["det"][f"{g}/{img_path.name}"]
            det = {"corners": torch.tensor(q, dtype=torch.float32).reshape(-1, 4, 2), "score": torch.tensor(s, dtype=torch.float32),
                   "color": torch.tensor(c, dtype=torch.long), "type": torch.tensor(k, dtype=torch.long)}
            d, p = E.match_frame(shared, det, torch.from_numpy(gt))
            D, P, n = D + d, P + p, n + 1
        rows[split] = dict(E.summarise(D, P, th), images=n)
    return rows, data["ms_per_frame"]


INFO = {   # name -> (label in the table, input size, device)
    "v8": ("ours v8 (2 seeds)", "416", "GPU"), "ft_v8": ("ours ft_v8 (2 seeds)", "416", "GPU"),
    "real_only": ("ours real_only (2 seeds)", "416", "GPU"),
    "szu_0526": ("SZU RobotPilots yolov5 0526", "640", "CPU"), "szu_0708": ("SZU RobotPilots yolov5 0708", "640", "CPU"),
    "tongji_yolov5": ("Tongji sp_vision_25 yolov5", "640", "CPU"), "tongji_yolo11": ("Tongji sp_vision_25 yolo11", "640", "CPU"),
    "tongji_yolov8": ("Tongji sp_vision_25 yolov8 + tiny_resnet", "416", "CPU"),
    "rm_auto_aim": ("rm_auto_aim (classical + mlp)", "full image", "CPU"),
    "armor_ulm_640": ("BIT armor-ulm (YOLO26-ULM) 640", "640", "CPU"), "armor_ulm_416": ("BIT armor-ulm (YOLO26-ULM) 416", "416", "CPU"),
}


def report():
    shared, _ = E.load_version("regular")
    have = lambda m: (CACHE / f"{m}.json").exists()
    entries = []                                    # (name, {th: rows}, ms); our seed pairs averaged
    for name in INFO:
        names = [n for n in (name, f"{name}_seed1") if have(n)] if name in ("v8", "ft_v8", "real_only") else [name] * have(name)
        if not names:
            continue
        ths = sorted({0.5, DEPLOYED.get(name, 0.5)})
        res = {th: [score_model(n, shared, th) for n in names] for th in ths}
        avg = {}
        for th, lst in res.items():
            avg[th] = {}
            for split in SPLITS:
                ss = [r[0][split] for r in lst]
                mean = lambda k: None if any(s[k] is None for s in ss) else float(np.mean([s[k] for s in ss]))
                avg[th][split] = dict(images=ss[0]["images"], plates=ss[0]["plates"], ap=mean("ap"), recall=mean("recall"),
                                      fp=mean("fp"), color_acc=mean("color_acc"), type_acc=mean("type_acc"))
        entries.append((name, avg, float(np.mean([r[1] for r in res[0.5]]))))
        print("scored", name, flush=True)
    sp = list(SPLITS)
    head = "| Model | " + " | ".join(sp) + " |\n|---|" + "---|" * len(sp)
    fa = lambda v: f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"
    pct = lambda v: "-" if v is None else f"{v:.1%}"
    L = ["# Open-source RoboMaster armor detectors vs ours on the real frames", "",
         "Made by `tools/sota_compare.py report`. Only images where every labelled plate is a sentry, 1 or 3",
         "(the \"OURS\" count). AP at box IoU 0.5 from the four corners; found and false alarms at confidence 0.5",
         "unless stated. Our models: mean of the two seeds. External models were trained on real footage of",
         "unknown origin, which may include these public frames: see EXPERIMENTS.md, \"Open-source RoboMaster",
         "detectors compared (2026-12-15)\". qdu labels were made by a model; mixed_* corners were checked against",
         "a consensus of four unnamed models.", "",
         "Footage: " + ", ".join(f"{s} {entries[0][1][0.5][s]['images']} images / {entries[0][1][0.5][s]['plates']} plates" for s in sp), "",
         "## Average precision", "", head]
    L += [f"| {INFO[n][0]} | " + " | ".join(f"{a[0.5][s]['ap']:.3f}" for s in sp) + " |" for n, a, _ in entries]
    L += ["", "## Found / false alarms at confidence 0.5", "", head]
    L += [f"| {INFO[n][0]} | " + " | ".join(f"{a[0.5][s]['recall']:.1%} / {fa(a[0.5][s]['fp'])}" for s in sp) + " |" for n, a, _ in entries]
    L += ["", "## Found / false alarms at each repo's own threshold", "", "| Model | threshold | " + " | ".join(sp) + " |",
          "|---|---|" + "---|" * len(sp)]
    L += [f"| {INFO[n][0]} | {DEPLOYED[n]} | " + " | ".join(f"{a[DEPLOYED[n]][s]['recall']:.1%} / {fa(a[DEPLOYED[n]][s]['fp'])}" for s in sp) + " |"
          for n, a, _ in entries if n in DEPLOYED]
    L += ["", "## Colour / number right, of the plates found at 0.5", "", head]
    L += [f"| {INFO[n][0]} | " + " | ".join(f"{pct(a[0.5][s]['color_acc'])} / {pct(a[0.5][s]['type_acc'])}" for s in sp) + " |" for n, a, _ in entries]
    L += ["", "## Input size and speed", "", "| Model | Input | Device | ms per frame (median, incl. pre/post) |", "|---|---|---|---|"]
    L += [f"| {INFO[n][0]} | {INFO[n][1]} | {INFO[n][2]} | {ms:.1f} |" for n, _, ms in entries]
    L += ["", "GPU = RTX 4060 Ti (PyTorch, batch 1); CPU = OpenVINO on this PC's CPU, batch 1. A training job shared the GPU."]
    L += ["", "## Notes", "",
          "- Tongji's yolov5 and SZU 0708 give almost the same detections: very likely the same weights (FP16 IR vs ONNX).",
          "- Tongji yolov8 is a 2-class (blue/red) detector; its number comes from Tongji's tiny_resnet.onnx on a crop.",
          "  The score used here is the detector's, not the classifier's.",
          "- rm_auto_aim runs with its default parameters (binary threshold 160, classifier threshold 0.7), both",
          "  colours searched; its score is the number classifier's confidence. It cannot see unlit plates.",
          "- External models: no class filter applied beyond what is listed; NMS IoU 0.3 as in their code.",
          "- ft_v8 and real_only were trained on taber_outside1, taber_inside1 and mixed_seen seq0002, so their dev and",
          "  dev_mixed numbers are not test numbers.",
          "- Nearly all false alarms of every model are far from any labelled plate. On mixed_new about half of the",
          "  external models' false alarms are boxes that at least 2 other external models also mark, so some may be",
          "  unlabelled plates; nobody looked at the frames to check."]
    out = E.ROOT / "results/sota_compare.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out.relative_to(E.ROOT))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2:] or list(MODELS))
    elif sys.argv[1:2] == ["report"]:
        report()
    elif sys.argv[1:2] == ["score"]:
        shared, _ = E.load_version("regular")
        for name in [m for m in MODELS if (CACHE / f"{m}.json").exists()]:
            rows, ms = score_model(name, shared, 0.5)
            for split, s in rows.items():
                f = lambda v: "  -  " if v is None else f"{v:.3f}"
                print(f"{name:16s} {split:9s} img {s['images']:5d} plates {s['plates']:5d} AP {s['ap']:.3f} found {s['recall']:.3f} "
                      f"FA {s['fp']:4d} colour {f(s['color_acc'])} type {f(s['type_acc'])}  ({ms:.1f} ms)")
    else:
        sys.exit(__doc__)
