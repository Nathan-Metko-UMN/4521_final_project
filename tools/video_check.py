"""Look through the downloaded test videos: which plates do they show?

Usage (from the project root):
    python tools/video_check.py              # every video under data/real/external_videos
    python tools/video_check.py tongji       # only the videos in these folders

For each video: length, size, and 16 evenly spaced frames in one sheet
(figures/examples/videos/<group>_<name>.jpg), with the current default model's boxes drawn. Also
how often the model sees a sentry, 1 or 3 in every 5th frame. The model's counts are only a
hint; what the videos show is decided by looking at the sheets.
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detect  # noqa: E402

VIDEOS = ROOT / "data/real/external_videos"
OUT = ROOT / "figures/examples/videos"


def read(path):
    """cv2 cannot open paths with Chinese characters on Windows: read the bytes through a short copy."""
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        return cap, None
    tmp = OUT / f"_tmp{path.suffix}"
    tmp.write_bytes(path.read_bytes())
    return cv2.VideoCapture(str(tmp)), tmp


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det = detect.Detector()
    print(f"model: {det.run}")
    for path in sorted(p for p in VIDEOS.rglob("*") if p.suffix.lower() in (".mp4", ".avi") and (len(sys.argv) < 2 or p.parent.name in sys.argv[1:])):
        cap, tmp = read(path)
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if n <= 0:                                   # some AVI files do not store their length: count
            while cap.grab():
                n += 1
            cap.release()
            cap, _ = read(path)
        picks = set(np.linspace(0, n - 1, 16).astype(int).tolist())
        seen, frames_with, tiles, checked = Counter(), Counter(), [], 0
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                break
            if i % 5 and i not in picks:
                continue
            plates = det.detect([frame])[0]
            if i % 5 == 0:
                checked += 1
                kinds = {f"{p['color']} {p['type']}" for p in plates}
                seen.update(f"{p['color']} {p['type']}" for p in plates)
                frames_with.update(kinds)
            if i in picks:
                img = detect.draw(frame.copy(), plates, f"{i / fps:.1f} s")
                tiles.append(cv2.resize(img, (480, int(480 * h / w))))
        cap.release()
        if tmp:
            tmp.unlink()
        while len(tiles) < 16:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, 16, 4)])
        name = f"{path.parent.name}_{path.stem}"
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(OUT / f"{name}.jpg"))
        share = ", ".join(f"{k} {v / max(checked, 1):.0%}" for k, v in frames_with.most_common(6))
        print(f"{path.parent.name}/{path.name}: {n} frames, {n / fps:.0f} s, {w}x{h} | frames with: {share or 'nothing'}", flush=True)


if __name__ == "__main__":
    main()
