import random
from pathlib import Path

import cv2

SIZE = 416
EXTS = {".jpg", ".jpeg", ".png"}


def list_backgrounds(root):
    """Collect paths once; images are read lazily, one at a time."""
    return [p for p in Path(root).rglob("*") if p.suffix.lower() in EXTS]


def load_background(path, size=SIZE, min_crop_frac=0.5):
    """Random square crop -> resize to size x size. Returns BGR uint8, or None."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None  # unreadable or corrupt file

    h, w = img.shape[:2]
    short = min(h, w)
    if short < size * 0.75:
        return None  # too small; upscaling would make it blurry

    # Square crop covering 50-100% of the short side, at a random position
    crop = random.randint(int(short * min_crop_frac), short)
    crop = max(crop, min(short, size))  # avoid upscaling where possible
    x = random.randint(0, w - crop)
    y = random.randint(0, h - crop)
    img = img[y:y + crop, x:x + crop]

    interp = cv2.INTER_AREA if crop > size else cv2.INTER_LINEAR
    img = cv2.resize(img, (size, size), interpolation=interp)

    if random.random() < 0.5:
        img = cv2.flip(img, 1)  # horizontal flip
    return img


def random_background(paths):
    while True:
        img = load_background(random.choice(paths))
        if img is not None:
            return img