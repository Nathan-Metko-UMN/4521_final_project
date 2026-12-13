import json

import torch

from shared import set_seed, make_loader, train
from model1 import Model1
from model2 import Model2

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = make_loader("data/synth/train", batch_size=32, shuffle=True)
    val_loader   = make_loader("data/synth/val",   batch_size=32)

    for tag, ModelClass in [("model1", Model1), ("model2", Model2)]:
        set_seed(0)                                   # same starting point for each model
        model = ModelClass().to(device)
        print(f"\n=== training {tag} ===")
        history = train(model, train_loader, val_loader, device, epochs=80, lr=1e-3,
                        ckpt=f"{tag}_best.pt")
        with open(f"{tag}_history.json", "w") as f:
            json.dump(history, f, indent=1)