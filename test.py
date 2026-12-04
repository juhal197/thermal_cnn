import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from preprocess import ROOT, ALPHA, STRIDE, load_clip
from train import DIR, Net, ThermalDataset, predict, report

N_INIT = 3
MASK_THR = 0.05
EMA = 2 / (8 + 1)

def dilate(m):
    p = np.pad(m, 1)
    return np.max([p[i:i + 24, j:j + 32] for i in range(3) for j in range(3)], axis=0)

def load_model(path):
    model = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(model, dict):
        net = Net()
        net.load_state_dict(model)
        model = net
    return model.eval()

def test_counts(model):
    pred, true = [], []
    with torch.no_grad():
        for clip in (ROOT / "meta_90" / "test.txt").read_text().split():
            frames, boxes = load_clip(ROOT / clip)
            B = frames[:N_INIT].mean(0)
            s = None
            for t in range(N_INIT, len(frames)):
                d = model(torch.from_numpy(frames[t] - B)[None, None])[0].numpy()
                s = d.sum() if s is None else EMA * d.sum() + (1 - EMA) * s
                pred.append(s)
                true.append(len(boxes[t]))
                M = dilate((d > MASK_THR).repeat(STRIDE, 0).repeat(STRIDE, 1))
                B = ALPHA * B + (1 - ALPHA) * np.where(M, B, frames[t])
    return torch.tensor(np.array(pred)), torch.tensor(true)

def evaluate(model):
    report("Val", *predict(DataLoader(ThermalDataset(DIR / "data" / "val.pt"), batch_size=1024), model))
    report("Test", *test_counts(model))

if __name__ == "__main__":
    evaluate(load_model(sys.argv[1] if len(sys.argv) > 1 else DIR / "model.pth"))