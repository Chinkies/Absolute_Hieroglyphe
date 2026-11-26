import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import torch
from torch import nn
from torch.utils.data import DataLoader
from .datasets import make_train_val_datasets

class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int, img_size: tuple[int, int] = (100, 100)):
        super().__init__()
        
        # -------------------- Layers --------------------

        """ self.features = nn.Sequential(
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
        ) """

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 32, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size[0], img_size[1])
            flat_dim = self.features(dummy).flatten(1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

# frequence inverse #ALED
def _compute_class_weights(samples: list[tuple[str, int]], num_classes: int) -> torch.Tensor:
    counts = np.bincount([label for _, label in samples], minlength=num_classes).astype(np.float32)
    safe_counts = np.where(counts > 0, counts, 1.0)
    weights = len(samples) / (num_classes * safe_counts)
    weights = np.where(counts > 0, weights, 0.0)
    return torch.tensor(weights, dtype=torch.float32)

def _combo_tag(use_shuffled_split: bool, use_class_weights: bool, use_stratified_group_kfold: bool) -> str:
    return (
        f"shf{int(use_shuffled_split)}_"
        f"cw{int(use_class_weights)}_"
        f"grp{int(use_stratified_group_kfold)}"
    )

def train(
        seed: int,
        epochs: int,
        batch_size: int,
        col_index: int,
        col_name: str,
        dataset_dir: str,
        img_size: tuple[int, int],
        lr: float = 1e-3,
        combo: dict[str, bool] | None = None,
        use_shuffled_split: bool = True,
        use_stratified_group_kfold: bool = False,
        use_class_weights: bool = False,
):
    if combo is not None:
        use_shuffled_split = combo.get("use_shuffled_split", use_shuffled_split)
        use_class_weights = combo.get("use_class_weights", use_class_weights)
        use_stratified_group_kfold = combo.get("use_stratified_group_kfold", use_stratified_group_kfold)
    
    # -------------------- Configs --------------------

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    models_dir = Path("models")
    plots_dir = Path("plots") / col_name
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    #weight_file = models_dir / f"model_c{col_index}.pt"
    combo_tag = _combo_tag(use_shuffled_split, use_class_weights, use_stratified_group_kfold)
    weight_file = models_dir / f"model_c{col_index}_{combo_tag}.pt"

    # -------------------- Datasets --------------------

    train_ds, val_ds, classes = make_train_val_datasets(
        dataset_dir=Path(dataset_dir),
        img_size=img_size,
        n_splits=5,
        fold_index=0,
        seed=seed,
        use_stratified_group_kfold=use_stratified_group_kfold,
    )

    print(f"Total images dataset: {len(train_ds) + len(val_ds)} | train: {len(train_ds)} | val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=use_shuffled_split)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # --- Modèle, Loss et optimizer ---
    
    model = SimpleCNN(num_classes=len(classes), img_size=img_size).to(device)

    if use_class_weights:
        class_weights = _compute_class_weights(train_ds.samples, num_classes=len(classes)).to(device)
        print("Poids de classes :", class_weights.tolist())
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr)

    # --- Boucle d'entraînement ---

    print("\n--- Entraînement ---")

    train_acc_hist = []
    val_acc_hist = []
    train_loss_hist = []
    val_loss_hist = []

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
        va_loss_sum = 0.0
        va_correct = 0
        va_total = 0
        y_true_list = []
        y_pred_list = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device, dtype=torch.long)
                logits = model(xb)
                loss = criterion(logits, yb)

                va_loss_sum += loss.item() * yb.size(0)
                preds = logits.argmax(dim=1)
                va_correct += (preds == yb).sum().item()
                va_total += yb.size(0)

                y_true_list.append(yb.cpu().numpy())
                y_pred_list.append(preds.cpu().numpy())

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_acc = tr_correct / max(1, tr_total)
        va_loss = va_loss_sum / max(1, va_total)
        va_acc = va_correct / max(1, va_total)

        train_loss_hist.append(tr_loss)
        train_acc_hist.append(tr_acc)
        val_loss_hist.append(va_loss)
        val_acc_hist.append(va_acc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"loss={tr_loss:.4f} | val_loss={va_loss:.4f} | "
            f"train_acc={tr_acc:.3f} | val_acc={va_acc:.3f}"
        )

    # -------------------- Sauvegarde des poids --------------------

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "col_index": col_index,
            "col_name": col_name,
            "img_size": img_size,
            "seed": seed,
        },
        weight_file,
    )

    print(f"Poids sauvegardés dans : {weight_file}")
    
    # -------------------- Plots --------------------

    epoch_range = range(1, epochs + 1)

    """ plt.figure()
    plt.plot(epoch_range, train_acc_hist, label="train")
    plt.plot(epoch_range, val_acc_hist, label="validation")
    plt.title(f"Model accuracy for {col_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="upper left")
    plt.savefig(plots_dir / f"accu_s{seed}_b{batch_size}_e{epochs}_c{col_index}.png")
    plt.close()

    plt.figure()
    plt.plot(epoch_range, train_loss_hist, label="train")
    plt.plot(epoch_range, val_loss_hist, label="validation")
    plt.title(f"Model loss for {col_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper left")
    plt.savefig(plots_dir / f"loss_s{seed}_b{batch_size}_e{epochs}_c{col_index}.png")
    plt.close()

    # -------------------- Confusion Matrix --------------------
    
    y_true = np.concatenate(y_true_list) if y_true_list else np.array([])
    y_pred = np.concatenate(y_pred_list) if y_pred_list else np.array([])

    conf_mat = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print("Confusion matrix :\n", conf_mat)

    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=classes)
    disp.plot(ax=ax, cmap=plt.cm.Blues, colorbar=True)
    ax.set_title(f"Model confusion matrix for {col_name}")
    plt.savefig(plots_dir / f"cmat_s{seed}_b{batch_size}_e{epochs}_c{col_index}.png")
    plt.close() """

    base_name = f"s{seed}_b{batch_size}_e{epochs}_c{col_index}_{combo_tag}"

    plt.figure()
    plt.plot(epoch_range, train_acc_hist, label="train")
    plt.plot(epoch_range, val_acc_hist, label="validation")
    plt.title(f"Model accuracy for {col_name} ({combo_tag})")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="upper left")
    plt.savefig(plots_dir / f"accu_{base_name}.png")
    plt.close()

    plt.figure()
    plt.plot(epoch_range, train_loss_hist, label="train")
    plt.plot(epoch_range, val_loss_hist, label="validation")
    plt.title(f"Model loss for {col_name} ({combo_tag})")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper left")
    plt.savefig(plots_dir / f"loss_{base_name}.png")
    plt.close()

    y_true = np.concatenate(y_true_list) if y_true_list else np.array([])
    y_pred = np.concatenate(y_pred_list) if y_pred_list else np.array([])

    conf_mat = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print("Confusion matrix :\n", conf_mat)

    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_mat, display_labels=classes)
    disp.plot(ax=ax, cmap=plt.cm.Blues, colorbar=True)
    ax.set_title(f"Model confusion matrix for {col_name} ({combo_tag})")
    plt.savefig(plots_dir / f"cmat_{base_name}.png")
    plt.close()