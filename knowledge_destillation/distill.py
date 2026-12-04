import sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import DIR, loaders, task_loss, val_loop
from test import evaluate, load_model

EPOCHS = 20
KD_WEIGHT = 0.5

def distill_loop(loader, student, teacher, optimizer, scheduler, class_w, device):
    student.train()
    for x, t, n in loader:
        x, t, n = x.to(device), t.to(device), n.to(device)
        with torch.no_grad():
            d_t = teacher(x)
        d = student(x)
        kd = 10 * ((d - d_t) ** 2).sum((1, 2))
        loss = (1 - KD_WEIGHT) * task_loss(d, t, n) + KD_WEIGHT * kd
        w = class_w[n.clamp(max=3)]
        loss = (loss * w).sum() / w.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

if __name__ == "__main__":
    path = Path(sys.argv[1])
    name = "student"
    if "--control" in sys.argv:
        name, KD_WEIGHT = "control", 0.0
    torch.manual_seed(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, class_w = loaders(device)

    teacher = load_model(DIR / "model.pth").to(device)
    student = load_model(path).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, epochs=EPOCHS,
                                                    steps_per_epoch=len(train_loader))
    for epoch in range(EPOCHS):
        distill_loop(train_loader, student, teacher, optimizer, scheduler, class_w, device)
        print(f"Epoche {epoch + 1:2d}: Val Macro-F1 {val_loop(val_loader, student, device):.4f}", flush=True)
    torch.save(student, HERE / f"{name}_{path.stem}.pth")
    evaluate(student.cpu().eval())