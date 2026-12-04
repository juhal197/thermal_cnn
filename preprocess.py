from pathlib import Path
import numpy as np
import torch
from PIL import Image

DIR = Path(__file__).resolve().parent
ROOT = DIR / "publish"
ALPHA = 0.99
STRIDE = 4
SIGMA = 3.0

def load_clip(clip_dir):
    paths = sorted(clip_dir.glob("image*.tiff"))
    frames = np.stack([np.asarray(Image.open(p), np.float32) for p in paths]) / 100.0

    gt = clip_dir / "gt_corrected.txt"
    if not gt.exists():
        gt = clip_dir / "gt.txt"

    boxes = [dict() for _ in frames]
    for line in open(gt):
        if line.strip():
            f, pid, x, y, w, h = [float(v) for v in line.split(",")[:6]]
            if f <= len(frames):
                boxes[int(f) - 1][int(pid)] = (x, y, w, h)
    return frames, [list(b.values()) for b in boxes]

def box_mask(boxes):
    m = np.zeros((24, 32), bool)
    for x, y, w, h in boxes:
        m[max(int(y) - 1, 0):int(np.ceil(y + h)) + 1, max(int(x) - 1, 0):int(np.ceil(x + w)) + 1] = True
    return m

def background(frames, masks):
    B = np.nanmedian(np.where(masks, np.nan, frames), axis=0)
    B = np.where(np.isnan(B), frames[:3].mean(0), B)
    out = np.empty_like(frames)
    for t in range(len(frames)):
        out[t] = B
        B = ALPHA * B + (1 - ALPHA) * np.where(masks[t], B, frames[t])
    return out

def density_map(boxes):
    gy = (np.arange(24 // STRIDE) + 0.5) * STRIDE
    gx = (np.arange(32 // STRIDE) + 0.5) * STRIDE
    d = np.zeros((len(gy), len(gx)), np.float32)
    for x, y, w, h in boxes:
        cx, cy = np.clip(x + w / 2, 0, 32), np.clip(y + h / 2, 0, 24)
        g = np.exp(-((gy[:, None] - cy) ** 2 + (gx[None, :] - cx) ** 2) / (2 * SIGMA ** 2))
        d += g / g.sum()
    return d

def build(split):
    clips = (ROOT / "meta_90" / f"{split}.txt").read_text().split()
    X, T, N, L = [], [], [], []
    for clip in clips:
        frames, boxes = load_clip(ROOT / clip)
        masks = np.stack([box_mask(b) for b in boxes])
        X.append(frames - background(frames, masks))
        T += [density_map(b) for b in boxes]
        N += [len(b) for b in boxes]
        L += [clip.split("/")[1]] * len(frames)
    locs = sorted(set(L))
    data = {"x": torch.tensor(np.concatenate(X)), "target": torch.tensor(np.stack(T)),
            "count": torch.tensor(N), "loc": torch.tensor([locs.index(l) for l in L])}
    torch.save(data, DIR / "data" / f"{split}.pt")
    print(f"{split}: {len(N)} Frames aus {len(clips)} Clips, Klassen 0/1/2/3+:",
          torch.bincount(data["count"].clamp(max=3), minlength=4).tolist())

if __name__ == "__main__":
    (DIR / "data").mkdir(exist_ok=True)
    build("train")
    build("val")