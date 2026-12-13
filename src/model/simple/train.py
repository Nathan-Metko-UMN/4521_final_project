"""
train.py - train both models on the synthetic data, then test them on the real frames.
Remove a model from MODELS to train only one.
"""
import json

import torch

from shared import make_loader, train, evaluate, measure_fps
from model1 import Model1
from model2 import Model2

MODELS = [("model1", Model1), ("model2", Model2)]

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader("data/synth/train", batch_size=32, shuffle=True)
    val_loader = make_loader("data/synth/val", batch_size=32)
    test_loader = make_loader("data/real/test", batch_size=16)

    for name, ModelClass in MODELS:
        torch.manual_seed(0)
        model = ModelClass().to(device)
        print(f"\n=== {name} ===")
        history = train(model, train_loader, val_loader, device, epochs=80, lr=1e-3,
                        ckpt=f"{name}_best.pt")

        model.load_state_dict(torch.load(f"{name}_best.pt", map_location=device))
        metrics, records = evaluate(model, test_loader, device)
        metrics["fps"] = measure_fps(model, device)
        print(metrics)

        with open(f"{name}_results.json", "w") as f:
            json.dump({"history": history, "test_metrics": metrics}, f, indent=1)