"""
shared.py - everything both armor plate models use (CSCI 4521 final project).

    shared.py   config, encoder, grid/box helpers, losses shared by both, data loading,
                training loop, evaluation, drawing
    model1.py   Model 1: CenterNet-style heatmap, U-Net decoder, stride 4  -> 104 x 104 grid
    model2.py   Model 2: YOLOv1-style grid, neck only,          stride 16 -> 26 x 26 grid
    selftest.py quick check that both models train: python selftest.py

Output row layout (same for both models, zoo-style column order):
    0-7    corners x, y  TL, BL, BR, TR   (cell offsets in training, pixels after decoding)
    8      plate probability
    9-11   color: blue, red, grey
    12-15  type: sentry, 1, 2, 3

Only basic torch.nn layers are used: no pretrained or pre-structured modules.

----------------------------------------------------------------------------------
Dataset layout (one folder per split):

    data/synth/train/images/000001.png      data/synth/train/labels/000001.txt
    data/synth/val/...                      data/real/test/...

Each label line is one plate, in pixels of the image as saved:
    color type x_tl y_tl x_bl y_bl x_br y_br x_tr y_tr
    e.g. "1 2 180.5 140.0 181.0 171.2 236.4 170.8 235.9 139.5"   (red, type "2")
    color: 0 blue, 1 red, 2 grey      type: 0 sentry, 1 "1", 2 "2", 3 "3"

Images of any size are letterboxed to 416 x 416 (gray 114) and their labels moved to match.

----------------------------------------------------------------------------------
Typical use in Colab:

    import torch
    from shared import make_loader, train, evaluate, overfit_one_batch, benchmark_fps
    from model1 import Model1          # or: from model2 import Model2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader("data/synth/train", batch_size=32, shuffle=True)
    val_loader   = make_loader("data/synth/val",   batch_size=32)
    test_loader  = make_loader("data/real/test",   batch_size=16)

    model = Model1().to(device)                # or Model2(neighbors=True).to(device)
    overfit_one_batch(model, train_loader, device)       # bug check: loss should drop near 0
    history = train(model, train_loader, val_loader, device, epochs=80, lr=1e-3,
                    ckpt="model1_best.pt")
    model.load_state_dict(torch.load("model1_best.pt", map_location=device))
    metrics, records = evaluate(model, test_loader, device)
    print(metrics, benchmark_fps(model, device))

Any model works with train()/evaluate() if it has: .stride, forward(x) -> (B, 16, G, G),
.targets(plates_list, img_size), .loss(out, tgt) -> (total, parts dict), .decode(out, thresh).
"""

import glob
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Config: output layout
# =============================================================================
IMG_SIZE = 416
COLOR_NAMES = ["blue", "red", "grey"]
TYPE_NAMES = ["sentry", "1", "3"]
NUM_COLORS = len(COLOR_NAMES)
NUM_TYPES = len(TYPE_NAMES)
NUM_OUT = 8 + 1 + NUM_COLORS + NUM_TYPES          # 16

C_CORNER = slice(0, 8)
C_PROB = 8
C_COLOR = slice(9, 9 + NUM_COLORS)                 # 9-11
C_TYPE = slice(9 + NUM_COLORS, NUM_OUT)            # 12-15


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)


# =============================================================================
# 2. Building blocks and the shared encoder
# =============================================================================
def conv_bn_relu(c_in, c_out, stride=1):
    """3x3 conv -> BatchNorm -> ReLU. Stride 2 halves height and width."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class DownBlock(nn.Module):
    """Halve H and W, change channels, then refine at the new scale."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.block = nn.Sequential(conv_bn_relu(c_in, c_out, stride=2), conv_bn_relu(c_out, c_out))

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """3 x 416 x 416 -> f1 (64 x 104 x 104), f2 (128 x 52 x 52), f3 (256 x 26 x 26)."""

    def __init__(self):
        super().__init__()
        self.stem = conv_bn_relu(3, 32, stride=2)     # 32 x 208 x 208, stride 2
        self.down1 = DownBlock(32, 64)                # 64 x 104 x 104, stride 4
        self.down2 = DownBlock(64, 128)               # 128 x 52 x 52,  stride 8
        self.down3 = DownBlock(128, 256)              # 256 x 26 x 26,  stride 16

    def forward(self, x):
        x = self.stem(x)
        f1 = self.down1(x)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        return f1, f2, f3


def init_head(conv, prior=0.01):
    """Small weights, and a plate-probability bias so every cell starts at ~1% (= -4.6 logit)."""
    nn.init.normal_(conv.weight, std=0.01)
    nn.init.zeros_(conv.bias)
    with torch.no_grad():
        conv.bias[C_PROB] = -math.log((1 - prior) / prior)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# 3. Shared helpers: grid -> rows, boxes, NMS
# =============================================================================
def raw_to_rows(out, stride):
    """Raw head output (B, 16, G, G) -> rows (B, G*G, 16) with pixel corners and probabilities.

    Training predicts corners as offsets in cells from each cell's top-left corner:
        pixel = (offset + cell index) * stride
    """
    B, _, G, W = out.shape
    ys, xs = torch.meshgrid(torch.arange(G, device=out.device), torch.arange(W, device=out.device),
                            indexing="ij")
    c = out[:, C_CORNER].float().reshape(B, 4, 2, G, W)
    px = (c[:, :, 0] + xs) * stride
    py = (c[:, :, 1] + ys) * stride
    corners_px = torch.stack([px, py], dim=2).reshape(B, 8, G, W)
    prob = torch.sigmoid(out[:, C_PROB:C_PROB + 1].float())
    color = torch.softmax(out[:, C_COLOR].float(), dim=1)
    ptype = torch.softmax(out[:, C_TYPE].float(), dim=1)
    rows = torch.cat([corners_px, prob, color, ptype], dim=1)       # (B, 16, G, W)
    return rows.flatten(2).transpose(1, 2)                          # (B, G*W, 16)


def corners_to_boxes(corners):
    """(K, 4, 2) corners -> (K, 4) axis-aligned boxes x1, y1, x2, y2."""
    return torch.cat([corners.min(dim=1).values, corners.max(dim=1).values], dim=1)


def box_iou(a, b):
    """IoU between every box in a (N, 4) and every box in b (M, 4) -> (N, M)."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def nms(boxes, scores, iou_thresh):
    """Plain greedy non-maximum suppression. Returns kept indices, highest score first."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return torch.stack(keep) if keep else torch.zeros(0, dtype=torch.long, device=boxes.device)


def rows_to_detections(rows, keep_mask, nms_iou=None, max_det=50):
    """Pick rows for one image -> dict of corners (K,4,2), score, color, type."""
    r = rows[keep_mask]
    r = r[r[:, C_PROB].argsort(descending=True)]
    if nms_iou is not None and len(r) > 1:
        corners = r[:, C_CORNER].reshape(-1, 4, 2)
        r = r[nms(corners_to_boxes(corners), r[:, C_PROB], nms_iou)]
    r = r[:max_det]
    return {
        "corners": r[:, C_CORNER].reshape(-1, 4, 2),
        "score": r[:, C_PROB],
        "color": r[:, C_COLOR].argmax(dim=1),
        "type": r[:, C_TYPE].argmax(dim=1),
    }


class ExportWrapper(nn.Module):
    """Wrap a trained model so forward() returns zoo-style rows (1, N, 16) in pixels.
    Use for ONNX export: torch.onnx.export(ExportWrapper(model), dummy, "model.onnx")."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return raw_to_rows(self.model(x), self.model.stride)


def regression_losses(out, tgt, mask):
    """Corners (L1), color and type (cross-entropy) at the cells in mask. Shared by both models."""
    n = mask.sum().clamp(min=1)
    o = out.permute(0, 2, 3, 1)[mask]                                 # (n, 16)
    corner_true = tgt["corner"].permute(0, 2, 3, 1)[mask]             # (n, 8)
    l_corner = F.l1_loss(o[:, C_CORNER], corner_true, reduction="sum") / n
    l_color = F.cross_entropy(o[:, C_COLOR], tgt["color"][mask], reduction="sum") / n
    l_type = F.cross_entropy(o[:, C_TYPE], tgt["type"][mask], reduction="sum") / n
    return l_corner, l_color, l_type


# =============================================================================
# 4. Data: letterbox, dataset, loader
# =============================================================================
def letterbox(img, size=IMG_SIZE, pad=114):
    """Resize keeping aspect ratio, center on a gray square. Returns image, scale, (left, top)."""
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nh, nw = round(h * s), round(w * s)
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), pad, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = img
    return out, s, (left, top)


def load_labels(path):
    """-> float32 array (K, 10): color, type, 8 corner coordinates."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return np.zeros((0, 10), np.float32)
    return np.loadtxt(path, dtype=np.float32, ndmin=2).reshape(-1, 10)


class ArmorDataset(torch.utils.data.Dataset):
    def __init__(self, root, img_size=IMG_SIZE):
        exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
        self.images = sorted(p for e in exts for p in glob.glob(os.path.join(root, "images", e)))
        self.label_dir = os.path.join(root, "labels")
        self.img_size = img_size
        if not self.images:
            raise FileNotFoundError(f"No images found in {root}/images")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        img = cv2.imread(path, cv2.IMREAD_COLOR)                      # BGR uint8
        if img is None:
            raise FileNotFoundError(f"Could not read image {path}")
        img, s, (left, top) = letterbox(img, self.img_size)
        stem = os.path.splitext(os.path.basename(path))[0]
        plates = load_labels(os.path.join(self.label_dir, stem + ".txt"))
        plates[:, 2::2] = plates[:, 2::2] * s + left                  # x coordinates
        plates[:, 3::2] = plates[:, 3::2] * s + top                   # y coordinates
        x = torch.from_numpy(np.ascontiguousarray(img[..., ::-1])).permute(2, 0, 1).float() / 255
        return x, torch.from_numpy(plates)


def collate(batch):
    imgs, plates = zip(*batch)
    return torch.stack(imgs), list(plates)


def make_loader(root, batch_size=32, shuffle=False, num_workers=2):
    return torch.utils.data.DataLoader(ArmorDataset(root), batch_size=batch_size, shuffle=shuffle,
                                       num_workers=num_workers, collate_fn=collate,
                                       pin_memory=torch.cuda.is_available())


# =============================================================================
# 5. Training
# =============================================================================
def _to(tgt, device):
    return {k: v.to(device, non_blocking=True) for k, v in tgt.items()}


def train_step(model, imgs, plates, opt, device, scaler=None, use_amp=False):
    tgt = _to(model.targets(plates, imgs.shape[-1]), device)
    with torch.autocast(device_type=device.type, enabled=use_amp):
        out = model(imgs.to(device, non_blocking=True))
    loss, parts = model.loss(out, tgt)                      # loss in float32
    opt.zero_grad(set_to_none=True)
    if scaler is not None and scaler.is_enabled():
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
    return parts


@torch.no_grad()
def validate_loss(model, loader, device):
    model.eval()
    sums, n = {}, 0
    for imgs, plates in loader:
        tgt = _to(model.targets(plates, imgs.shape[-1]), device)
        _, parts = model.loss(model(imgs.to(device)), tgt)
        for k, v in parts.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def train(model, train_loader, val_loader, device, epochs=80, lr=1e-3, weight_decay=1e-4,
          warmup_epochs=1, amp=True, ckpt="best.pt", log_every=50, patience=None):
    """AdamW + linear warmup + cosine decay. Saves the epoch with the lowest validation loss.
    patience: stop early when the validation loss has not improved for this many epochs.
    Returns a per-epoch history of every loss term (for the training-curve figure)."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(train_loader)
    warmup = warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best, best_epoch = [], float("inf"), 0

    for epoch in range(epochs):
        model.train()
        sums, n, t0 = {}, 0, time.time()
        for step, (imgs, plates) in enumerate(train_loader):
            parts = train_step(model, imgs, plates, opt, device, scaler, use_amp)
            sched.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
            if log_every and step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)}  loss {parts['total']:.4f}")
        train_parts = {k: v / n for k, v in sums.items()}
        val_parts = validate_loss(model, val_loader, device)
        history.append(dict(epoch=epoch, lr=sched.get_last_lr()[0],
                            **{f"train_{k}": v for k, v in train_parts.items()},
                            **{f"val_{k}": v for k, v in val_parts.items()}))
        saved = ""
        if val_parts["total"] < best:
            best, best_epoch = val_parts["total"], epoch
            torch.save(model.state_dict(), ckpt)
            saved = "  (saved)"
        print(f"epoch {epoch}: train {train_parts['total']:.4f}  val {val_parts['total']:.4f}  "
              f"[{time.time() - t0:.0f}s]{saved}")
        if patience and epoch - best_epoch >= patience:
            print(f"stopped: no better validation loss for {patience} epochs, keeping epoch {best_epoch}")
            break
    return history


def overfit_one_batch(model, loader, device, steps=200, lr=1e-3, print_every=20):
    """Train repeatedly on ONE batch. If the loss doesn't approach 0, there is a bug in
    the targets, loss or decoding. Run this before any real training."""
    imgs, plates = next(iter(loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0)
    model.train()
    parts = {}
    for i in range(steps):
        parts = train_step(model, imgs, plates, opt, device)
        if i % print_every == 0 or i == steps - 1:
            print(f"  step {i:4d}  " + "  ".join(f"{k} {v:.4f}" for k, v in parts.items()))
    return parts


# =============================================================================
# 6. Evaluation: detection, classification, corner error, speed
# =============================================================================
def plate_width(corners):
    """Mean of top edge (TL-TR) and bottom edge (BL-BR) lengths, in pixels."""
    top = np.linalg.norm(corners[3] - corners[0])
    bottom = np.linalg.norm(corners[2] - corners[1])
    return 0.5 * (top + bottom)


@torch.no_grad()
def evaluate(model, loader, device, score_thresh=0.5, iou_match=0.5):
    """Greedy matching by score at IoU >= iou_match on the boxes around the corners.

    Returns (metrics dict, records list). One record per ground-truth plate:
        width (px), matched (bool), corner_err (4 px values or None),
        color_true/pred, type_true/pred  -> use for accuracy-vs-size and confusion matrices.
    """
    model.eval()
    tp = fp = fn = 0
    records = []
    for imgs, plates_list in loader:
        dets = model.decode(model(imgs.to(device)), score_thresh)
        for det, gt in zip(dets, plates_list):
            gt_c = gt[:, 2:].reshape(-1, 4, 2)
            d_c = det["corners"].cpu()
            matched = {}
            if len(d_c) and len(gt_c):
                ious = box_iou(corners_to_boxes(d_c), corners_to_boxes(gt_c))
                for d in range(len(d_c)):                   # detections already sorted by score
                    row = ious[d].clone()
                    if matched:
                        row[list(matched.values())] = -1
                    g = int(row.argmax())
                    if row[g] >= iou_match:
                        matched[d] = g
            tp += len(matched)
            fp += len(d_c) - len(matched)
            fn += len(gt_c) - len(matched)
            g_to_d = {g: d for d, g in matched.items()}
            for g in range(len(gt_c)):
                rec = dict(width=plate_width(gt_c[g].numpy()), matched=g in g_to_d,
                           color_true=int(gt[g, 0]), type_true=int(gt[g, 1]),
                           corner_err=None, color_pred=None, type_pred=None)
                if g in g_to_d:
                    d = g_to_d[g]
                    rec["corner_err"] = (d_c[d] - gt_c[g]).norm(dim=1).numpy()
                    rec["color_pred"] = int(det["color"][d])
                    rec["type_pred"] = int(det["type"][d])
                records.append(rec)

    m = [r for r in records if r["matched"]]
    errs = np.concatenate([r["corner_err"] for r in m]) if m else np.array([np.nan])
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    metrics = dict(
        precision=precision, recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-9),
        color_acc=np.mean([r["color_pred"] == r["color_true"] for r in m]) if m else float("nan"),
        type_acc=np.mean([r["type_pred"] == r["type_true"] for r in m]) if m else float("nan"),
        corner_err_mean=float(np.mean(errs)), corner_err_median=float(np.median(errs)),
        pck3=float(np.mean(errs <= 3)), pck5=float(np.mean(errs <= 5)),
        tp=tp, fp=fp, fn=fn,
    )
    return metrics, records


def confusion_matrix(records, key="type"):
    """Rows = true class, columns = predicted class, matched plates only."""
    n = NUM_TYPES if key == "type" else NUM_COLORS
    cm = np.zeros((n, n), int)
    for r in records:
        if r["matched"]:
            cm[r[f"{key}_true"], r[f"{key}_pred"]] += 1
    return cm


@torch.no_grad()
def benchmark_fps(model, device, img_size=IMG_SIZE, n=100, warmup=10, batch=1):
    """Forward-pass frames per second (no decoding), batch size 1 like the robot."""
    model.eval()
    x = torch.rand(batch, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return n * batch / (time.time() - t0)


# =============================================================================
# 7. Drawing (label checks and qualitative figures)
# =============================================================================
def draw_plates(img_rgb, corners, colors=None, types=None, scores=None, thickness=2):
    """Draw plates on an RGB uint8 image. The TL corner gets a filled dot so you can
    check the corner order (TL, BL, BR, TR) at a glance."""
    img = np.ascontiguousarray(img_rgb.copy())
    palette = [(40, 120, 255), (255, 60, 60), (170, 170, 170)]        # blue, red, grey (RGB)
    corners = np.asarray(corners).reshape(-1, 4, 2)
    for k, c in enumerate(corners):
        col = palette[int(colors[k])] if colors is not None else (0, 255, 0)
        cv2.polylines(img, [c.round().astype(np.int32)], True, col, thickness)
        cv2.circle(img, tuple(int(v) for v in c[0].round()), 4, (255, 255, 0), -1)
        label = ""
        if types is not None:
            label += TYPE_NAMES[int(types[k])]
        if scores is not None:
            label += f" {float(scores[k]):.2f}"
        if label:
            x0, y0 = c[:, 0].min(), c[:, 1].min() - 4
            cv2.putText(img, label, (int(x0), int(max(y0, 10))), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return img


def tensor_to_image(x):
    """(3, H, W) float 0..1 -> (H, W, 3) uint8 RGB."""
    return (x.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


