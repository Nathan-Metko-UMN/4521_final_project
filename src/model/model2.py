"""
model2.py - Model 2: YOLOv1-style grid detector (stride 16, 26 x 26 output grid).

Shared encoder -> neck (two 3x3 convs, widens each cell's view from 87 px to 151 px)
-> 1x1 head -> 16 x 26 x 26. The cell containing a plate's center is responsible for it
(plus its 2 nearest neighbors with neighbors=True, YOLOv5-style). Corners are offsets from
the cell, as in YOLO-Pose. Plate probability uses BCE with background down-weighted
(w_noobj); duplicates are removed with NMS.
"""
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import (IMG_SIZE, NUM_OUT, C_PROB, Encoder, conv_bn_relu, init_head,
                    raw_to_rows, rows_to_detections, regression_losses)


class Model2(nn.Module):
    stride = 16

    def __init__(self, w_prob=1.0, w_noobj=0.5, w_corner=1.0, w_color=1.0, w_type=1.0,
                 neighbors=False, nms_iou=0.3):
        super().__init__()
        self.encoder = Encoder()
        self.neck = nn.Sequential(conv_bn_relu(256, 256), conv_bn_relu(256, 256))  # RF 87 -> 151 px
        self.head = nn.Conv2d(256, NUM_OUT, 1)                                    # 15 x 26 x 26
        init_head(self.head)
        self.cfg: dict[str, Any] = dict(w_prob=w_prob, w_noobj=w_noobj, w_corner=w_corner, w_color=w_color,
                        w_type=w_type, neighbors=neighbors, nms_iou=nms_iou)

    def forward(self, x):
        _, _, f3 = self.encoder(x) # 3 x 416 x 416 -> f3 (256 x 26 x 26), f1 and f2 are not used.
        return self.head(self.neck(f3))
# neck: two conv_bn_relu(256, 256), each mixes cells with their neighbors -> still 256 x 26 x 26,
# a cell now sees 151 px of the image instead of 87 px. 87 + 2*16 = 119, then 119 + 32 = 151
# head: nn.Conv2d(256, NUM_OUT, 1) -> combines that cell's 256 values into 15 numbers -> 15 x 26 x 26.
# If that cell were a plate what would the values be

    # ---- targets: the center cell (plus 2 nearest neighbors if enabled) is positive ----
    def targets(self, plates_list, img_size=IMG_SIZE):
        s, G, B = self.stride, img_size // self.stride, len(plates_list)
        pos = np.zeros((B, G, G), bool)
        corner = np.zeros((B, 8, G, G), np.float32)
        color = np.zeros((B, G, G), np.int64)
        ptype = np.zeros((B, G, G), np.int64)
        for b, plates in enumerate(plates_list):
            for p in plates.numpy():
                pts = p[2:].reshape(4, 2) / s
                ctr = pts.mean(axis=0)
                cx, cy = int(ctr[0]), int(ctr[1])
                cells = [(cx, cy)]
                if self.cfg["neighbors"]:                    # YOLOv5-style extra positives
                    fx, fy = ctr[0] - cx, ctr[1] - cy
                    cells.append((cx - 1 if fx < 0.5 else cx + 1, cy))
                    cells.append((cx, cy - 1 if fy < 0.5 else cy + 1))
                for x, y in cells:
                    if 0 <= x < G and 0 <= y < G:
                        pos[b, y, x] = True
                        corner[b, :, y, x] = (pts - [x, y]).reshape(-1)   # relative to THIS cell
                        color[b, y, x], ptype[b, y, x] = int(p[0]), int(p[1])
        return {k: torch.from_numpy(v) for k, v in
                dict(pos=pos, reg=pos.copy(), corner=corner, color=color, type=ptype).items()}

    # ---- loss: BCE (probability, background down-weighted) + L1 + CE ----
    def loss(self, out, tgt):
        cfg = self.cfg
        out = out.float()
        pos = tgt["pos"]
        n_pos = pos.sum().clamp(min=1)

        bce = F.binary_cross_entropy_with_logits(out[:, C_PROB], pos.float(), reduction="none")
        l_prob = (bce[pos].sum() + cfg["w_noobj"] * bce[~pos].sum()) / n_pos

        l_corner, l_color, l_type = regression_losses(out, tgt, tgt["reg"])
        total = (cfg["w_prob"] * l_prob + cfg["w_corner"] * l_corner
                 + cfg["w_color"] * l_color + cfg["w_type"] * l_type)
        return total, dict(prob=l_prob.item(), corner=l_corner.item(),
                           color=l_color.item(), type=l_type.item(), total=total.item())

    # ---- decode: threshold, then NMS ----
    @torch.no_grad()
    def decode(self, out, score_thresh=0.5, max_det=50):
        rows = raw_to_rows(out, self.stride)
        return [rows_to_detections(rows[b], rows[b, :, C_PROB] > score_thresh,
                                   nms_iou=self.cfg["nms_iou"], max_det=max_det)
                for b in range(len(rows))]
