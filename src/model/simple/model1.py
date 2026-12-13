"""
model1.py - Model 1: heatmap detector (CenterNet-style), output grid 104 x 104 (stride 4).

Encoder -> 2 upsampling blocks with skip connections -> head -> 16 x 104 x 104.
Plate probability: focal loss against a Gaussian blob at each plate center.
Decoding: keep cells that are a local peak (3x3) and above the threshold. No NMS.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import NUM_OUT, PROB, IMG_SIZE, Encoder, conv_bn_relu, init_head, regression_loss, \
    to_rows, rows_to_plates


class UpBlock(nn.Module):
    """Double the height and width, add the encoder features from that size, mix with 2 convs."""

    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.convs = nn.Sequential(conv_bn_relu(c_in + c_skip, c_out), conv_bn_relu(c_out, c_out))

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear")
        return self.convs(torch.cat([x, skip], dim=1))


class Model1(nn.Module):
    stride = 4

    def __init__(self, w_corner=1.0, w_color=1.0, w_type=1.0, sigma_scale=1 / 6):
        super().__init__()
        self.encoder = Encoder()
        self.up1 = UpBlock(256, 128, 128)                 # 128 x 52 x 52
        self.up2 = UpBlock(128, 64, 64)                   # 64 x 104 x 104
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, NUM_OUT, 1),                    # 16 x 104 x 104
        )
        init_head(self.head[2])
        self.w_corner, self.w_color, self.w_type = w_corner, w_color, w_type
        self.sigma_scale = sigma_scale                    # Gaussian size relative to the plate

    def forward(self, x):
        f1, f2, f3 = self.encoder(x)
        x = self.up1(f3, f2)
        x = self.up2(x, f1)
        return self.head(x)

    def targets(self, plates_list):
        """heat: Gaussian blob per plate, 1.0 at the center cell.
        center: the center cell of each plate.
        reg: the 3x3 cells around each center, where corners/color/type are trained
             (offsets relative to each cell), so a peak one cell off still works."""
        G = IMG_SIZE // self.stride
        B = len(plates_list)
        heat = np.zeros((B, G, G), np.float32)
        center = np.zeros((B, G, G), bool)
        reg = np.zeros((B, G, G), bool)
        corner = np.zeros((B, 8, G, G), np.float32)
        color = np.zeros((B, G, G), np.int64)
        ptype = np.zeros((B, G, G), np.int64)
        ys, xs = np.mgrid[0:G, 0:G]

        for b, plates in enumerate(plates_list):
            for p in plates.numpy():
                pts = p[2:].reshape(4, 2) / self.stride             # corners in cells
                cx, cy = pts.mean(axis=0).astype(int)               # center cell
                if not (0 <= cx < G and 0 <= cy < G):
                    continue
                size = np.linalg.norm(pts[2] - pts[0])              # TL-BR diagonal, in cells
                sigma = max(1.0, size * self.sigma_scale)
                blob = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
                heat[b] = np.maximum(heat[b], blob)
                center[b, cy, cx] = True
                for y in range(max(cy - 1, 0), min(cy + 2, G)):
                    for x in range(max(cx - 1, 0), min(cx + 2, G)):
                        reg[b, y, x] = True
                        corner[b, :, y, x] = (pts - [x, y]).reshape(-1)
                        color[b, y, x] = int(p[0])
                        ptype[b, y, x] = int(p[1])

        return {"heat": torch.from_numpy(heat), "center": torch.from_numpy(center),
                "reg": torch.from_numpy(reg), "corner": torch.from_numpy(corner),
                "color": torch.from_numpy(color), "type": torch.from_numpy(ptype)}

    def loss(self, out, tgt):
        center = tgt["center"]
        n = center.sum().clamp(min=1)

        # focal loss (CenterNet, alpha=2, beta=4) on the plate probability
        p = out[:, PROB].sigmoid().clamp(1e-4, 1 - 1e-4)
        y = tgt["heat"]
        pos = (1 - p) ** 2 * torch.log(p) * center
        neg = (1 - y) ** 4 * p ** 2 * torch.log(1 - p) * ~center
        prob_loss = -(pos.sum() + neg.sum()) / n

        corner_loss, color_loss, type_loss = regression_loss(out, tgt, tgt["reg"])
        total = prob_loss + self.w_corner * corner_loss + self.w_color * color_loss + self.w_type * type_loss
        parts = {"prob": prob_loss.item(), "corner": corner_loss.item(), "color": color_loss.item(),
                 "type": type_loss.item(), "total": total.item()}
        return total, parts

    @torch.no_grad()
    def decode(self, out, score_thresh=0.5):
        """Plates = cells that are the highest in their 3x3 neighborhood and above the threshold."""
        rows = to_rows(out, self.stride)
        prob = out[:, PROB:PROB + 1].sigmoid()
        is_peak = (prob == F.max_pool2d(prob, 3, stride=1, padding=1)).flatten(1)
        plates = []
        for b in range(len(rows)):
            keep = (rows[b, :, PROB] > score_thresh) & is_peak[b]
            r = rows[b][keep]
            r = r[r[:, PROB].argsort(descending=True)]
            plates.append(rows_to_plates(r))
        return plates