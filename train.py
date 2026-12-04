from pathlib import Path
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

DIR = Path(__file__).resolve().parent
EPOCHS = 40

class ThermalDataset(Dataset):
    def __init__(self, file, train=False):
        d = torch.load(file)
        self.x, self.target, self.count, self.loc = d["x"], d["target"], d["count"], d["loc"]
        self.train = train

    def __len__(self):
        return len(self.count)

    def __getitem__(self, i):
        x, t = self.x[i][None], self.target[i]
        if self.train:
            if torch.rand(1) < 0.5:
                x, t = x.flip(-1), t.flip(-1)
            if torch.rand(1) < 0.5:
                x, t = x.flip(-2), t.flip(-2)
            x = x * torch.empty(1).uniform_(0.5, 3.0)
        return x, t, self.count[i]

def dw_sep(c_in, c_out, stride):
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in, bias=False), nn.BatchNorm2d(c_in), nn.ReLU(),
        nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(),
            dw_sep(16, 32, 2), dw_sep(32, 32, 1),
            dw_sep(32, 64, 2), dw_sep(64, 64, 1), dw_sep(64, 64, 1),
            nn.Conv2d(64, 1, 1), nn.ReLU())

    def forward(self, x):
        return self.layers(x)[:, 0]

def loaders(device):
    train_set = ThermalDataset(DIR / "data" / "train.pt", train=True)
    loc_w = 1.0 / torch.bincount(train_set.loc)[train_set.loc].double()
    train_loader = DataLoader(train_set, batch_size=256, sampler=WeightedRandomSampler(loc_w, len(train_set)))
    val_loader = DataLoader(ThermalDataset(DIR / "data" / "val.pt"), batch_size=1024)
    hist = torch.bincount(train_set.count.clamp(max=3), minlength=4).float()
    return train_loader, val_loader, (hist.sum() / (4 * hist)).to(device)

def to_class(count):
    return torch.clamp(torch.round(count), 0, 3).long()

def scores(pred, true):
    cm = torch.bincount(true * 4 + pred, minlength=16).view(4, 4)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp(min=1)
    return f1.mean().item(), f1, cm

def report(name, pred, true):
    f1, f1_cls, cm = scores(to_class(pred), true.clamp(max=3))
    within_one = 100 * ((pred.round() - true).abs() <= 1).float().mean()
    print(f"{name:<4} | Macro-F1 {f1:.4f} | Accuracy {cm.diag().sum() / cm.sum():.4f} | max. 1 daneben {within_one:.1f} % | "
          f"F1 0/1/2/3+ {' / '.join(f'{v:.3f}' for v in f1_cls)}")
    print(f"{name:<4} | Konfusionsmatrix (Zeile wahr, Spalte vorhergesagt) {cm.tolist()}")

def predict(loader, model, device="cpu"):
    counts, true = [], []
    with torch.no_grad():
        for x, _, n in loader:
            counts.append(model(x.to(device)).sum((1, 2)).cpu())
            true.append(n)
    return torch.cat(counts), torch.cat(true)

def task_loss(d, t, n):
    return 10 * ((d - t) ** 2).sum((1, 2)) + nn.functional.smooth_l1_loss(d.sum((1, 2)), n.float(), reduction="none")

def train_loop(loader, model, optimizer, scheduler, class_w, device):
    model.train()
    for x, t, n in loader:
        x, t, n = x.to(device), t.to(device), n.to(device)
        loss = task_loss(model(x), t, n)
        w = class_w[n.clamp(max=3)]
        loss = (loss * w).sum() / w.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

def val_loop(loader, model, device):
    model.eval()
    pred, true = predict(loader, model, device)
    return scores(to_class(pred), true.clamp(max=3))[0]

if __name__ == "__main__":
    from test import evaluate, load_model

    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, class_w = loaders(device)

    model = Net().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=3e-3, epochs=EPOCHS,
                                                    steps_per_epoch=len(train_loader), pct_start=0.1)
    best = 0.0
    for epoch in range(EPOCHS):
        train_loop(train_loader, model, optimizer, scheduler, class_w, device)
        f1 = val_loop(val_loader, model, device)
        print(f"Epoche {epoch + 1:2d}: Val Macro-F1 {f1:.4f}", flush=True)
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), DIR / "model.pth")
    print(f"Bestes Modell gespeichert in {DIR / 'model.pth'}")
    evaluate(load_model(DIR / "model.pth"))