import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from esp_ppq.api import espdl_quantize_torch
from esp_ppq.executor import TorchExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import DIR, ThermalDataset
from test import load_model, evaluate

CALIB_STEPS = 32

def only_image(batch):
    images, _, _ = batch
    return images

if __name__ == "__main__":
    path = Path(sys.argv[1])
    quant_type = sys.argv[2] if len(sys.argv) > 2 else "w8a8"
    name = path.stem if quant_type == "w8a8" else f"{path.stem}_{quant_type}"
    model = load_model(path)
    train_set = ThermalDataset(DIR / "data" / "train.pt")
    torch.manual_seed(1)
    calib_loader = DataLoader(train_set, batch_size=32, shuffle=True)

    graph = espdl_quantize_torch(
        model=model.layers,
        espdl_export_file=str(HERE / f"{name}.espdl"),
        calib_dataloader=calib_loader,
        calib_steps=CALIB_STEPS,
        input_shape=[1, 1, 24, 32],
        target="esp32s3",
        quant_type=quant_type,
        collate_fn=only_image,
        device="cpu",
        export_test_values=True,
    )
    executor = TorchExecutor(graph=graph, device="cpu")
    evaluate(lambda x: executor.forward(x)[0][:, 0])