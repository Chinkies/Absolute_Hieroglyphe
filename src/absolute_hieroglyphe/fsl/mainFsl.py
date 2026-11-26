import torch
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader
from .datasets import make_train_val_datasets

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        
        # -------------------- Layers --------------------

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    # -------------------- Datasets & Configs --------------------

    train_ds, val_ds, classes = make_train_val_datasets(
        dataset_dir=Path("dataset"),
        img_size=(100, 100),
        n_splits=5,
        fold_index=0,
        seed=92,
    )

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

    # --- Inspection du premier batch ---
    x_batch, y_batch = next(iter(train_loader))
    print("\n--- Inspection premier batch ---")
    print("x_batch shape :", x_batch.shape, "| dtype :", x_batch.dtype)
    print("valeurs pixels:", f"{x_batch.min().item():.4f} -> {x_batch.max().item():.4f}")
    print("y_batch shape :", y_batch.shape, "| dtype :", y_batch.dtype)
    print("labels batch  :", y_batch.tolist())

    # --- Modèle, Loss et optimizer ---
    model = SimpleCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # --- Boucle d'entraînement ---
    epochs = 16
    print("\n--- Entraînement ---")
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device, dtype=torch.long)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += loss.item() * yb.size(0)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_total += yb.size(0)

        model.eval()
        va_correct = 0
        va_total = 0

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device, dtype=torch.long)
                logits = model(xb)
                va_correct += (logits.argmax(dim=1) == yb).sum().item()
                va_total += yb.size(0)

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        va_acc = va_correct / max(1, va_total)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"loss={tr_loss:.4f} | train_acc={tr_acc:.3f} | val_acc={va_acc:.3f}"
        )


if __name__ == "__main__":
    main()