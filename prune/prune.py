import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils import prune

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import DIR, Net, loaders, train_loop
from test import evaluate

STEPS = 8
RATE = 0.2
FT_EPOCHS = 20

def shrink_out(conv, bn, idx):
    conv.weight = nn.Parameter(conv.weight.data[idx])
    conv.out_channels = len(idx)
    if conv.groups > 1:
        conv.in_channels = conv.groups = len(idx)
    bn.weight, bn.bias = nn.Parameter(bn.weight.data[idx]), nn.Parameter(bn.bias.data[idx])
    bn.running_mean, bn.running_var = bn.running_mean[idx], bn.running_var[idx]
    bn.num_features = len(idx)

def shrink_in(conv, idx):
    conv.weight = nn.Parameter(conv.weight.data[:, idx])
    conv.in_channels = len(idx)

def prune_step(model):
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for i in range(0, len(bns), 2):
        prune.ln_structured(convs[i], "weight", amount=RATE, n=2, dim=0)
        idx = convs[i].weight_mask.flatten(1).any(1).nonzero()[:, 0]
        prune.remove(convs[i], "weight")
        shrink_out(convs[i], bns[i], idx)
        if convs[i + 1].groups > 1:
            shrink_out(convs[i + 1], bns[i + 1], idx)
            shrink_in(convs[i + 2], idx)
        else:
            shrink_in(convs[i + 1], idx)

if __name__ == "__main__":
    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, _, class_w = loaders(device)

    model = Net()
    model.load_state_dict(torch.load(DIR / "model.pth"))
    model.to(device)
    for step in range(1, STEPS + 1):
        prune_step(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, epochs=FT_EPOCHS,
                                                        steps_per_epoch=len(train_loader))
        for _ in range(FT_EPOCHS):
            train_loop(train_loader, model, optimizer, scheduler, class_w, device)
        torch.save(model, HERE / f"pruned_{step}.pth")
        widths = [m.out_channels for m in model.modules() if isinstance(m, nn.Conv2d) and m.groups == 1][:-1]
        print(f"Schritt {step}: Kanaele {widths}, {sum(p.numel() for p in model.parameters())} Parameter", flush=True)
        evaluate(model.cpu().eval())
        model.to(device)