"""
model1.py - Model 1: CenterNet-style heatmap detector (stride 4, 104 x 104 output grid).

Shared encoder -> two upsampling blocks with skip connections -> head -> 16 x 104 x 104.
Plate probability is trained with focal loss against a Gaussian blob at each plate center,
plates are found as heatmap peaks (3x3 max-pool), so no NMS is needed.
Corners, color and type are trained on the 3 x 3 cells around each center (reg_radius=1),
so a peak that lands one cell off still reads trained values. reg_radius=0 = plain CenterNet.
"""
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import (IMG_SIZE, NUM_OUT, C_PROB, Encoder, conv_bn_relu, init_head,
                    raw_to_rows, rows_to_detections, regression_losses)


class UpBlock(nn.Module):
    """Upsample 2x, concatenate the encoder skip, mix with two convs (Model A only)."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.convs = nn.Sequential(conv_bn_relu(c_in + c_skip, c_out), conv_bn_relu(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convs(torch.cat([x, skip], dim=1))


class Model1(nn.Module):
    stride = 4

    def __init__(self, w_prob=1.0, w_corner=1.0, w_color=1.0, w_type=1.0,
                 sigma_scale=1 / 6, min_sigma=1.0, alpha=2.0, beta=4.0, reg_radius=1):
        super().__init__()
        self.encoder = Encoder()
        self.up1 = UpBlock(256, 128, 128)             # 128 x 52 x 52
        self.up2 = UpBlock(128, 64, 64)               # 64 x 104 x 104
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, NUM_OUT, 1),                # 15 x 104 x 104
        )
        init_head(self.head[-1])
        self.cfg: dict[str, Any] = dict(w_prob=w_prob, w_corner=w_corner, w_color=w_color, w_type=w_type,
                        sigma_scale=sigma_scale, min_sigma=min_sigma, alpha=alpha, beta=beta,
                        reg_radius=reg_radius)

    def forward(self, x):
        f1, f2, f3 = self.encoder(x) # 3 x 416 x 416 -> f1 (64 x 104 x 104), f2 (128 x 52 x 52), f3 (256 x 26 x 26).
        d = self.up1(f3, f2) 
# f3 (256 x 26 x 26) up sampled to 256 × 52 × 52
# contated with f2 128 × 52 × 52 resulting in -> 384 × 52 × 52, then convolutions -> 128 × 52 × 52
        d = self.up2(d, f1)
# d (128 × 52 × 52) up sampled to 128 × 104 × 104
# contated with f1 64 × 104 × 104 resulting in -> 192 × 104 × 104, then convolutions -> 64 × 104 × 104
        return self.head(d)
# nn.Conv2d(64, 64, 3, padding=1), mix cells with their nebors ->
# nn.ReLU make it non liniar -> nn.Conv2d(64, NUM_OUT, 1) -> combines that cell's 64 values into 15 numbers.
# If that cell were a plate what would the values be

    # ---- targets: Gaussian blob per plate; regression targets around the center ----
    def targets(self, plates_list, img_size=IMG_SIZE):
        """pos = the one center cell per plate (heatmap peak target).
        reg = the (2r+1) x (2r+1) cells around it, where corners/color/type are trained, each
        with offsets relative to its own cell. A peak that lands one cell off still reads
        trained values. reg_radius=0 gives plain CenterNet (center cell only)."""
        s, G, B = self.stride, img_size // self.stride, len(plates_list)
        r = int(self.cfg["reg_radius"])
        heat = np.zeros((B, G, G), np.float32)
        pos = np.zeros((B, G, G), bool)
        reg = np.zeros((B, G, G), bool)
        corner = np.zeros((B, 8, G, G), np.float32)
        color = np.zeros((B, G, G), np.int64)
        ptype = np.zeros((B, G, G), np.int64)
        ys, xs = np.mgrid[0:G, 0:G]

        def write(b, x, y, pts, p):
            reg[b, y, x] = True
            corner[b, :, y, x] = (pts - [x, y]).reshape(-1)
            color[b, y, x], ptype[b, y, x] = int(p[0]), int(p[1])

        for b, plates in enumerate(plates_list):
            centers = []
            for p in plates.numpy():
                pts = p[2:].reshape(4, 2) / s                       # corners in cells
                ctr = pts.mean(axis=0)
                cx, cy = int(ctr[0]), int(ctr[1])                   # responsible cell
                if not (0 <= cx < G and 0 <= cy < G):
                    continue
                diag = max(np.linalg.norm(pts[2] - pts[0]), np.linalg.norm(pts[3] - pts[1]))
                sigma = max(self.cfg["min_sigma"], diag * self.cfg["sigma_scale"])
                blob = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
                np.maximum(heat[b], blob, out=heat[b])
                pos[b, cy, cx] = True
                centers.append((cx, cy, pts, p))
                for dy in range(-r, r + 1):                         # neighbors first ...
                    for dx in range(-r, r + 1):
                        if 0 <= cx + dx < G and 0 <= cy + dy < G:
                            write(b, cx + dx, cy + dy, pts, p)
            for cx, cy, pts, p in centers:                          # ... centers always win
                write(b, cx, cy, pts, p)
        return {k: torch.from_numpy(v) for k, v in
                dict(heat=heat, pos=pos, reg=reg, corner=corner, color=color, type=ptype).items()}

    # ---- loss: focal (probability) + L1 (corners) + CE (color, type) ----
    def loss(self, out, tgt):
        cfg = self.cfg
        out = out.float()
        pos = tgt["pos"]
        n_pos = pos.sum().clamp(min=1)

        p = torch.sigmoid(out[:, C_PROB]).clamp(1e-4, 1 - 1e-4)
        Y = tgt["heat"]
        pos_term = (1 - p) ** cfg["alpha"] * torch.log(p) * pos
        neg_term = (1 - Y) ** cfg["beta"] * p ** cfg["alpha"] * torch.log(1 - p) * (~pos)
        l_prob = -(pos_term.sum() + neg_term.sum()) / n_pos

        l_corner, l_color, l_type = regression_losses(out, tgt, tgt["reg"])
        total = (cfg["w_prob"] * l_prob + cfg["w_corner"] * l_corner
                 + cfg["w_color"] * l_color + cfg["w_type"] * l_type)
        return total, dict(prob=l_prob.item(), corner=l_corner.item(),
                           color=l_color.item(), type=l_type.item(), total=total.item())

    # ---- decode: heatmap peaks (3x3 max-pool), no NMS ----
    @torch.no_grad()
    def decode(self, out, score_thresh=0.5, max_det=50):
        rows = raw_to_rows(out, self.stride)
        prob = torch.sigmoid(out[:, C_PROB:C_PROB + 1].float())
        peak = (prob == F.max_pool2d(prob, 3, stride=1, padding=1)).flatten(1)
        return [rows_to_detections(rows[b], (rows[b, :, C_PROB] > score_thresh) & peak[b],
                                   nms_iou=None, max_det=max_det) for b in range(len(rows))]
