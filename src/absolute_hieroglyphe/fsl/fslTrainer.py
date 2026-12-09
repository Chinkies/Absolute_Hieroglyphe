import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from .datasets import make_train_val_datasets
from torchvision.transforms import v2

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
        return self.classifier(self.features(x))

# frequence inverse #ALED
def _compute_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(targets, minlength=num_classes).astype(np.float32)
    safe_counts = np.where(counts > 0, counts, 1.0)
    weights = len(targets) / (num_classes * safe_counts)
    weights = np.where(counts > 0, weights, 0.0)
    return torch.tensor(weights, dtype=torch.float32)

def _build_datasets(
    dataset_dir: Path,
    img_size: tuple[int, int]
):
    tfm = v2.Compose([
        v2.ToImage(),
        v2.Resize(img_size),
        v2.ToDtype(torch.float32, scale=True),
    ])

    train_sub = dataset_dir / "train"
    val_sub = dataset_dir / "val"

    train_ds = ImageFolder(train_sub, transform=tfm)
    val_ds = ImageFolder(val_sub, transform=tfm)
    return train_ds, val_ds, train_ds.classes, list(train_ds.targets)

def train(
        seed: int,
        epochs: int,
        batch_size: int,
        col_index: int,
        col_name: str,
        dataset_dir: str,
        img_size: tuple[int, int],
        learning_rate: float = 1e-3,
        val_ratio: float = 0.2,
        old_dataset: int = 0,
        plots_folder: str = "plots",
        use_shuffled_split: bool = True,
        use_class_weights: bool = False,
        nb_images: dict = None
):

    # -------------------- Config --------------------

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device utilisé :", device)

    models_dir = Path("models")
    plots_dir = Path(plots_folder) / col_name
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    tag = f"s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}"
    weight_file = models_dir / f"torch_{tag}.pt"
    data_file = plots_dir / f"data_torch_{tag}.txt"

    train_ds, val_ds, classes, train_targets = _build_datasets(
        dataset_dir=Path(dataset_dir),
        img_size=img_size
    )

    print(f"Images -> train: {len(train_ds)} | val: {len(val_ds)} | classes: {classes}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=use_shuffled_split)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = SimpleCNN(num_classes=len(classes), img_size=img_size).to(device)

    if use_class_weights:
        weights = _compute_class_weights(train_targets, len(classes)).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), learning_rate)

    train_acc_hist, val_acc_hist = [], []
    train_loss_hist, val_loss_hist = [], []

    # -------------------- Entraînement --------------------

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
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
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        y_true_list, y_pred_list = [], []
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
    
    # -------------------- Plots & Confusion Matrix --------------------

    # Accuracy
    epoch_range = range(1, epochs + 1)
    plt.figure()
    plt.plot(epoch_range, train_acc_hist, scaley=False, color="tab:blue", label="train")
    plt.plot(epoch_range, val_acc_hist, scaley=False, color="tab:orange", label="validation")
    plt.title(f"Model accuracy for {col_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(loc="upper left")
    plt.savefig(plots_dir / f"accu_torch_{tag}.png")
    plt.close()

    # Loss
    plt.figure()
    plt.plot(epoch_range, train_loss_hist, scaley=False, color="tab:green", label="train")
    plt.plot(epoch_range, val_loss_hist, scaley=False, color="tab:red", label="validation")
    plt.title(f"Model loss for {col_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(loc="upper left")
    plt.savefig(plots_dir / f"loss_torch_{tag}.png")
    plt.close()

    # Confusion Matrix
    y_true = np.concatenate(y_true_list) if y_true_list else np.array([])
    y_pred = np.concatenate(y_pred_list) if y_pred_list else np.array([])
    conf_mat = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    print("Confusion matrix :", conf_mat)


    fig = plt.figure()
    ax = fig.add_subplot()
    res = ax.imshow(np.array(conf_mat), cmap=plt.cm.Blues, interpolation='nearest')

    plt.xticks(range(len(classes)), classes)
    plt.yticks(range(len(classes)), classes)

    for x in range(len(conf_mat[0])):
        for tensor in range(len(conf_mat)):
            ax.annotate(str(conf_mat[x][tensor]), xy=(tensor, x),
                        horizontalalignment='center', verticalalignment='center')

    fig.colorbar(res)
    plt.title(f"Model confusion matrix for {col_name}")
    plt.savefig(plots_dir / f"cmat_torch_{tag}.png")
    plt.close()

    # Details (data.txt)

    train_amounts = {_i: 0 for _i in classes}
    for _, y_batch in train_loader:
        for lbl in y_batch:
            train_amounts[classes[int(lbl)]] += 1
    train_total = sum(train_amounts.values())

    val_amounts = {_i: 0 for _i in classes}
    for _, y_batch in val_loader:
        for lbl in y_batch:
            val_amounts[classes[int(lbl)]] += 1
    val_total = sum(val_amounts.values())

    true_val_ratio = val_total / (train_total + val_total)

    with open(data_file, "w") as f:
        f.write("---")
        f.write("\nnb_images=" + str(nb_images))
        print("nb_images", str(nb_images))
        f.write("\ntrain_amounts=" + str(train_amounts))
        print("train_amounts", train_amounts)
        f.write("\ntrain_total=" + str(train_total))
        print("train_total", train_total)
        f.write("\nval_amounts=" + str(val_amounts))
        print("val_amounts", val_amounts)
        f.write("\nval_total=" + str(val_total))
        print("val_total", val_total)
        print("val_ratio", val_ratio)
        f.write(f"\ntrue_val_ratio={true_val_ratio:.4f}")
        print(f"true_val_ratio {true_val_ratio:.4f}")
        f.write(f"\nfinal accuracy={train_acc_hist[-1]:.4f}")
        f.write(f"\nfinal loss={train_loss_hist[-1]:.4f}")
        f.write(f"\nfinal val_accuracy={val_acc_hist[-1]:.4f}")
        f.write(f"\nfinal val_loss={val_loss_hist[-1]:.4f}")
        f.write("\n")

    return model

    """ if combo is not None:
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

    plt.figure()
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
    plt.close()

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
    plt.close() """