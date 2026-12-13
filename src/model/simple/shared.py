"""
shared.py - code both models use.

Each output row has 16 numbers:
    0-7    corners x, y in order TL, BL, BR, TR
    8      plate probability
    9-11   color: blue, red, grey
    12-15  type: sentry, 1, 2, 3

Label files: one line per plate, in pixels of the image:
    color type x_tl y_tl x_bl y_bl x_br y_br x_tr y_tr
"""
import glob
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_SIZE = 416
COLOR_NAMES = ["blue", "red", "grey"]
TYPE_NAMES = ["sentry", "1", "3"]
NUM_COLORS = len(COLOR_NAMES)
NUM_TYPES = len(TYPE_NAMES)
NUM_OUT = 8 + 1 + NUM_COLORS + NUM_TYPES      # 16

PROB = 8                                      # column of the plate probability
COLOR = slice(9, 9 + NUM_COLORS)              # columns 9-11
TYPE = slice(9 + NUM_COLORS, NUM_OUT)         # columns 12-15


# ---------------------------------------------------------------- layers

def conv_bn_relu(c_in, c_out, stride=1):
    """3x3 conv -> batch norm -> ReLU. stride=2 halves the height and width."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )


class Encoder(nn.Module):
    """3 x 416 x 416 image -> features at stride 4, 8 and 16."""

    def __init__(self):
        super().__init__()
        self.stem = conv_bn_relu(3, 32, stride=2)                                        # 32 x 208 x 208
        self.down1 = nn.Sequential(conv_bn_relu(32, 64, stride=2), conv_bn_relu(64, 64))      # 64 x 104 x 104
        self.down2 = nn.Sequential(conv_bn_relu(64, 128, stride=2), conv_bn_relu(128, 128))   # 128 x 52 x 52
        self.down3 = nn.Sequential(conv_bn_relu(128, 256, stride=2), conv_bn_relu(256, 256))  # 256 x 26 x 26

    def forward(self, x):
        f1 = self.down1(self.stem(x))
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        return f1, f2, f3


def init_head(conv):
    """Start every cell at ~1% plate probability (sigmoid(-4.6) = 0.01) with small outputs."""
    nn.init.normal_(conv.weight, std=0.01)
    nn.init.zeros_(conv.bias)
    with torch.no_grad():
        conv.bias[PROB] = -4.6


# ---------------------------------------------------------------- losses

def regression_loss(out, tgt, mask):
    """Corners (L1), color and type (cross-entropy), only at the cells in mask."""
    n = mask.sum().clamp(min=1)
    o = out.permute(0, 2, 3, 1)[mask]                         # (n, 16)
    true_corners = tgt["corner"].permute(0, 2, 3, 1)[mask]    # (n, 8)
    corner = F.l1_loss(o[:, :8], true_corners, reduction="sum") / n
    color = F.cross_entropy(o[:, COLOR], tgt["color"][mask], reduction="sum") / n
    ptype = F.cross_entropy(o[:, TYPE], tgt["type"][mask], reduction="sum") / n
    return corner, color, ptype


# ---------------------------------------------------------------- decoding

def to_rows(out, stride):
    """Raw output (B, 16, G, G) -> rows (B, G*G, 16) with corners in pixels and probabilities.
    Corners are trained as offsets in cells, so: pixel = (offset + cell index) * stride."""
    B, _, G, _ = out.shape
    ys, xs = torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij")
    xs, ys = xs.to(out.device), ys.to(out.device)
    c = out[:, :8].reshape(B, 4, 2, G, G)
    corners = torch.stack([(c[:, :, 0] + xs) * stride, (c[:, :, 1] + ys) * stride], dim=2)
    rows = torch.cat([
        corners.reshape(B, 8, G, G),
        out[:, PROB:PROB + 1].sigmoid(),
        out[:, COLOR].softmax(dim=1),
        out[:, TYPE].softmax(dim=1),
    ], dim=1)
    return rows.flatten(2).transpose(1, 2)


def rows_to_plates(rows):
    """Selected rows (K, 16) -> dict of corners (K, 4, 2), score, color, type."""
    return {
        "corners": rows[:, :8].reshape(-1, 4, 2),
        "score": rows[:, PROB],
        "color": rows[:, COLOR].argmax(dim=1),
        "type": rows[:, TYPE].argmax(dim=1),
    }


def corners_to_boxes(corners):
    """(K, 4, 2) corners -> (K, 4) boxes x1, y1, x2, y2 around them."""
    return torch.cat([corners.min(dim=1).values, corners.max(dim=1).values], dim=1)


def box_iou(a, b):
    """IoU of every box in a (N, 4) with every box in b (M, 4) -> (N, M)."""
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    top_left = torch.max(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (bottom_right - top_left).clamp(min=0).prod(dim=2)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms(boxes, scores, iou_thresh):
    """Keep the best box, drop boxes that overlap it, repeat. Returns kept indices."""
    order = scores.argsort(descending=True)
    keep = []
    while len(order) > 0:
        best = order[0]
        keep.append(int(best))
        ious = box_iou(boxes[best:best + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return torch.tensor(keep, dtype=torch.long)


# ---------------------------------------------------------------- data

def letterbox(img, size=IMG_SIZE):
    """Resize keeping the aspect ratio and center on a gray square."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    new_h, new_w = round(h * scale), round(w * scale)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    out[top:top + new_h, left:left + new_w] = cv2.resize(img, (new_w, new_h))
    return out, scale, left, top


def load_labels(path):
    """Label file -> array (K, 10): color, type, 8 corner coordinates."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 10), np.float32)
    return np.loadtxt(path, dtype=np.float32, ndmin=2)


class ArmorDataset(torch.utils.data.Dataset):
    """Folder with images/ and labels/ (same file names, .txt for labels)."""

    def __init__(self, root):
        self.root = root
        self.images = sorted(glob.glob(os.path.join(root, "images", "*")))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = cv2.imread(self.images[i])                          # BGR
        if img is None:
            raise FileNotFoundError(self.images[i])
        img, scale, left, top = letterbox(img)
        name = os.path.splitext(os.path.basename(self.images[i]))[0]
        plates = load_labels(os.path.join(self.root, "labels", name + ".txt"))
        plates[:, 2::2] = plates[:, 2::2] * scale + left          # move x to the letterboxed image
        plates[:, 3::2] = plates[:, 3::2] * scale + top           # move y
        x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255   # RGB, 0..1
        return x, torch.from_numpy(plates)


def collate(batch):
    """Stack the images; keep plates as a list since each image has a different number."""
    imgs, plates = zip(*batch)
    return torch.stack(imgs), list(plates)


def make_loader(root, batch_size=32, shuffle=False):
    return torch.utils.data.DataLoader(ArmorDataset(root), batch_size=batch_size,
                                       shuffle=shuffle, collate_fn=collate)


# ---------------------------------------------------------------- training

def run_batch(model, imgs, plates, device):
    tgt = {k: v.to(device) for k, v in model.targets(plates).items()}
    return model.loss(model(imgs.to(device)), tgt)


def train(model, train_loader, val_loader, device, epochs=80, lr=1e-3, weight_decay=1e-4,
          ckpt="best.pt"):
    """AdamW with cosine learning-rate decay. Saves the epoch with the lowest validation loss.
    Returns the average of every loss term per epoch, for the training-curve figure."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history = []
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        train_sum = {}
        for imgs, plates in train_loader:
            loss, parts = run_batch(model, imgs, plates, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in parts.items():
                train_sum[k] = train_sum.get(k, 0.0) + v
        sched.step()

        model.eval()
        val_sum = {}
        with torch.no_grad():
            for imgs, plates in val_loader:
                _, parts = run_batch(model, imgs, plates, device)
                for k, v in parts.items():
                    val_sum[k] = val_sum.get(k, 0.0) + v

        train_avg = {k: v / len(train_loader) for k, v in train_sum.items()}
        val_avg = {k: v / len(val_loader) for k, v in val_sum.items()}
        history.append({"epoch": epoch, "train": train_avg, "val": val_avg})
        if val_avg["total"] < best:
            best = val_avg["total"]
            torch.save(model.state_dict(), ckpt)
        print(f"epoch {epoch}: train {train_avg['total']:.4f}  val {val_avg['total']:.4f}")
    return history


def overfit_one_batch(model, loader, device, steps=200, lr=1e-3):
    """Bug check: train on one batch only. The loss should fall close to 0."""
    imgs, plates = next(iter(loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for step in range(steps):
        loss, parts = run_batch(model, imgs, plates, device)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step}: " + "  ".join(f"{k} {v:.4f}" for k, v in parts.items()))


# ---------------------------------------------------------------- evaluation

def plate_width(corners):
    """Average of the top (TL-TR) and bottom (BL-BR) edge lengths in pixels."""
    return float((corners[3] - corners[0]).norm() + (corners[2] - corners[1]).norm()) / 2


@torch.no_grad()
def evaluate(model, loader, device, score_thresh=0.5):
    """A detection matches a real plate if their boxes overlap with IoU >= 0.5.
    Returns (metrics, records). records has one entry per real plate, for the
    accuracy-vs-size plot and the confusion matrices."""
    model.eval()
    tp = fp = fn = 0
    records = []
    for imgs, plates_list in loader:
        detections = model.decode(model(imgs.to(device)), score_thresh)
        for det, gt in zip(detections, plates_list):
            gt_corners = gt[:, 2:].reshape(-1, 4, 2)
            det_corners = det["corners"].cpu()
            matched = {}                                    # real plate index -> detection index
            for d in range(len(det_corners)):               # detections are sorted by score
                best_g, best_iou = -1, 0.5
                for g in range(len(gt_corners)):
                    if g in matched:
                        continue
                    iou = box_iou(corners_to_boxes(det_corners[d:d + 1]),
                                  corners_to_boxes(gt_corners[g:g + 1])).item()
                    if iou >= best_iou:
                        best_g, best_iou = g, iou
                if best_g >= 0:
                    matched[best_g] = d
            tp += len(matched)
            fp += len(det_corners) - len(matched)
            fn += len(gt_corners) - len(matched)
            for g in range(len(gt_corners)):
                rec = {"width": plate_width(gt_corners[g]), "matched": g in matched,
                       "color_true": int(gt[g, 0]), "type_true": int(gt[g, 1])}
                if g in matched:
                    d = matched[g]
                    rec["corner_err"] = (det_corners[d] - gt_corners[g]).norm(dim=1).numpy()
                    rec["color_pred"] = int(det["color"][d])
                    rec["type_pred"] = int(det["type"][d])
                records.append(rec)

    found = [r for r in records if r["matched"]]
    errors = np.concatenate([r["corner_err"] for r in found]) if found else np.array([np.nan])
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    metrics = {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "color_acc": float(np.mean([r["color_pred"] == r["color_true"] for r in found])) if found else float("nan"),
        "type_acc": float(np.mean([r["type_pred"] == r["type_true"] for r in found])) if found else float("nan"),
        "corner_err_mean": float(np.mean(errors)),
        "corner_err_median": float(np.median(errors)),
        "pck3": float(np.mean(errors <= 3)),
        "pck5": float(np.mean(errors <= 5)),
    }
    return metrics, records


def confusion_matrix(records, key="type"):
    """Rows = true class, columns = predicted class (found plates only)."""
    n = NUM_TYPES if key == "type" else NUM_COLORS
    cm = np.zeros((n, n), int)
    for r in records:
        if r["matched"]:
            cm[r[key + "_true"], r[key + "_pred"]] += 1
    return cm


@torch.no_grad()
def measure_fps(model, device, n=100):
    """Frames per second for one 416 x 416 image at a time."""
    model.eval()
    x = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    model(x)                                                # first run is slow; skip it
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return n / (time.time() - start)


def draw_plates(img_rgb, corners, colors, types):
    """Draw plates on an RGB uint8 image. A yellow dot marks the TL corner."""
    img = img_rgb.copy()
    rgb = [(40, 120, 255), (255, 60, 60), (170, 170, 170)]
    for c, color, ptype in zip(np.asarray(corners).reshape(-1, 4, 2), colors, types):
        pts = c.round().astype(np.int32)
        cv2.polylines(img, [pts], True, rgb[int(color)], 2)
        cv2.circle(img, (int(pts[0][0]), int(pts[0][1])), 4, (255, 255, 0), -1)
        cv2.putText(img, TYPE_NAMES[int(ptype)], (int(pts[:, 0].min()), int(pts[:, 1].min()) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, rgb[int(color)], 1)
    return img