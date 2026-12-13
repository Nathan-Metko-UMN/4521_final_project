"""
model2.py - Model 2: grid detector (YOLOv1 cell assignment, YOLO-Pose style corners),
output grid 26 x 26 (stride 16).

Encoder -> neck (two 3x3 convs, widens what each cell sees) -> 1x1 head -> 16 x 26 x 26.
The cell containing a plate's center predicts that plate.
Plate probability: binary cross-entropy, background cells weighted by w_noobj.
Decoding: keep cells above the threshold, then NMS removes duplicates.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shared import NUM_OUT, PROB, IMG_SIZE, Encoder, conv_bn_relu, init_head, regression_loss, \
    to_rows, rows_to_plates, corners_to_boxes, nms


class Model2(nn.Module):
    stride = 16

    def __init__(self, w_noobj=0.5, w_corner=1.0, w_color=1.0, w_type=1.0, neighbors=False):
        super().__init__()
        self.encoder = Encoder()
        self.neck = nn.Sequential(conv_bn_relu(256, 256), conv_bn_relu(256, 256))   # 256 x 26 x 26
        self.head = nn.Conv2d(256, NUM_OUT, 1)                                     # 16 x 26 x 26
        init_head(self.head)
        self.w_noobj = w_noobj
        self.w_corner, self.w_color, self.w_type = w_corner, w_color, w_type
        self.neighbors = neighbors     # also make the 2 nearest neighbor cells positive

    def forward(self, x):
        _, _, f3 = self.encoder(x)
        return self.head(self.neck(f3))

    def targets(self, plates_list):
        """pos: the cell containing each plate's center (plus 2 neighbors if self.neighbors).
        Corners are stored as offsets from each positive cell."""
        G = IMG_SIZE // self.stride
        B = len(plates_list)
        pos = np.zeros((B, G, G), bool)
        corner = np.zeros((B, 8, G, G), np.float32)
        color = np.zeros((B, G, G), np.int64)
        ptype = np.zeros((B, G, G), np.int64)

        for b, plates in enumerate(plates_list):
            for p in plates.numpy():
                pts = p[2:].reshape(4, 2) / self.stride             # corners in cells
                center = pts.mean(axis=0)
                cx, cy = center.astype(int)
                cells = [(cx, cy)]
                if self.neighbors:
                    cells.append((cx - 1 if center[0] - cx < 0.5 else cx + 1, cy))
                    cells.append((cx, cy - 1 if center[1] - cy < 0.5 else cy + 1))
                for x, y in cells:
                    if 0 <= x < G and 0 <= y < G:
                        pos[b, y, x] = True
                        corner[b, :, y, x] = (pts - [x, y]).reshape(-1)
                        color[b, y, x] = int(p[0])
                        ptype[b, y, x] = int(p[1])

        return {"pos": torch.from_numpy(pos), "corner": torch.from_numpy(corner),
                "color": torch.from_numpy(color), "type": torch.from_numpy(ptype)}

    def loss(self, out, tgt):
        pos = tgt["pos"]
        n = pos.sum().clamp(min=1)

        bce = F.binary_cross_entropy_with_logits(out[:, PROB], pos.float(), reduction="none")
        prob_loss = (bce[pos].sum() + self.w_noobj * bce[~pos].sum()) / n

        corner_loss, color_loss, type_loss = regression_loss(out, tgt, pos)
        total = prob_loss + self.w_corner * corner_loss + self.w_color * color_loss + self.w_type * type_loss
        parts = {"prob": prob_loss.item(), "corner": corner_loss.item(), "color": color_loss.item(),
                 "type": type_loss.item(), "total": total.item()}
        return total, parts

    @torch.no_grad()
    def decode(self, out, score_thresh=0.5, nms_iou=0.3):
        """Plates = cells above the threshold, then NMS on the boxes around their corners."""
        rows = to_rows(out, self.stride)
        plates = []
        for b in range(len(rows)):
            r = rows[b][rows[b, :, PROB] > score_thresh]
            if len(r) > 0:
                keep = nms(corners_to_boxes(r[:, :8].reshape(-1, 4, 2)), r[:, PROB], nms_iou)
                r = r[keep.to(r.device)]
            plates.append(rows_to_plates(r))
        return plates