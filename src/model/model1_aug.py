"""
model1_aug.py - Model 1 trained with random colour and scale changes.

The network, loss and decoding are exactly Model 1. Only the training images differ: every time
an image is used it gets a new random look, so in 10 epochs the model sees 10 versions of it.
Validation and test images are never changed.

  colour   hue shifted by up to 1.5% of the colour circle (blue stays blue, red stays red),
           saturation times 0.3 to 1.7, brightness times 0.6 to 1.4
  scale    zoomed by 0.5 to 1.5 and moved by up to 10% of the image. Empty borders are the same
           grey as the letterbox borders.

The ranges are YOLO26's default ones, not chosen by us, because the question is whether this
part of YOLO's training explains its better score on real footage.

Two rules of our own, so every label stays true to what is visible:
  * a labelled plate is never shrunk below 9 px wide, the smallest the generator draws;
  * no plate is cut so that its middle is outside but part of it still shows without a label.
"""
import cv2
import numpy as np
import torch

from model1 import Model1
from shared import ArmorDataset, collate

HUE, SATURATION, BRIGHTNESS = 0.015, 0.7, 0.4        # largest change, as a share
SCALE, SHIFT = 0.5, 0.1
MIN_PLATE_PX, BORDER = 9, 114


class Model1Aug(Model1):
    """Same network as Model1. The separate name keeps its checkpoints and scores apart."""


def change_colour(img, r):
    """img: RGB uint8. r: three random numbers in [-1, 1]."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + r[0] * HUE * 180) % 180                     # OpenCV hue runs from 0 to 180
    hsv[..., 1] *= 1 + r[1] * SATURATION
    hsv[..., 2] *= 1 + r[2] * BRIGHTNESS
    return cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)


def choose_view(plates, size, rand):
    """-> zoom, shift x, shift y. rand() gives a random number in [-1, 1]."""
    q = plates[:, 2:].reshape(-1, 4, 2)
    smallest = 1 - SCALE
    if len(q):
        width = (np.linalg.norm(q[:, 3] - q[:, 0], axis=1) + np.linalg.norm(q[:, 2] - q[:, 1], axis=1)) / 2
        smallest = max(smallest, min(1.0, MIN_PLATE_PX / width.min()))
    for _ in range(20):
        zoom = smallest + (rand() + 1) / 2 * (1 + SCALE - smallest)
        dx, dy = (size / 2 * (1 - zoom) + rand() * SHIFT * size for _ in "xy")
        p = q * zoom + np.float32([dx, dy])
        middle = p.mean(1)
        labelled = ((middle >= 0) & (middle < size)).all(1)
        gone = (p.max(1) <= 0).any(1) | (p.min(1) >= size).any(1)
        if (labelled | gone).all():
            return zoom, dx, dy
    return 1.0, 0.0, 0.0                                                     # no good view found: leave it as it is


def change_view(img, plates, rand):
    size = img.shape[0]
    zoom, dx, dy = choose_view(plates, size, rand)
    img = cv2.warpAffine(img, np.float32([[zoom, 0, dx], [0, zoom, dy]]), (size, size), borderValue=(BORDER,) * 3)
    plates = plates.copy()
    plates[:, 2::2] = plates[:, 2::2] * zoom + dx
    plates[:, 3::2] = plates[:, 3::2] * zoom + dy
    middle = plates[:, 2:].reshape(-1, 4, 2).mean(1)
    return img, plates[((middle >= 0) & (middle < size)).all(1)]


class AugmentedDataset(ArmorDataset):
    def __getitem__(self, i):
        def rand():
            return float(torch.rand(1)) * 2 - 1                              # torch's generator differs per worker and epoch
        x, plates = super().__getitem__(i)
        img = (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        img, plates = change_view(img, plates.numpy(), rand)
        img = change_colour(img, [rand(), rand(), rand()])
        return torch.from_numpy(img).permute(2, 0, 1).float() / 255, torch.from_numpy(plates)


def make_train_loader(root, batch_size=32, num_workers=4):
    return torch.utils.data.DataLoader(AugmentedDataset(root), batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                       collate_fn=collate, pin_memory=torch.cuda.is_available())
