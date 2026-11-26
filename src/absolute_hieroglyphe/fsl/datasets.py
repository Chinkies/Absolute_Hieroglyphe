from pathlib import Path
import re
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import v2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

class FslDataset(Dataset):

    def __init__(self, samples: list[tuple[str, int]], transform=None):
        """
        samples: liste de tuples (chemin_image, label_int)
        """
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            image = v2.functional.pil_to_tensor(img.convert("RGB"))  # Tensor (C, H, W), uint8
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)

def _extract_group_id(stem: str) -> str:
    base = stem.split(" (")[0].strip()
    base = re.sub(r"_aug\d+$", "", base)
    return re.sub(r"_[1-9]+$", "", base)

def make_train_val_datasets(
    dataset_dir: Path,
    img_size=(100, 100),
    n_splits=5,
    fold_index=0,
    seed=42,
    use_stratified_group_kfold=True,
):
    """Découpe dataset/<classe>/ en train_ds et val_ds."""
    root = Path(dataset_dir)
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    paths, labels, groups = [], [], []
    for cls_name in classes:
        cls_id = class_to_idx[cls_name]
        for p in sorted((root / cls_name).iterdir()):
            if p.is_file() and p.suffix in IMAGE_EXTS:
                paths.append(str(p))
                labels.append(cls_id)
                groups.append(_extract_group_id(p.stem))

    if use_stratified_group_kfold:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = list(sgkf.split(paths, labels, groups))[fold_index]
    else:
        test_size = 1.0 / n_splits if n_splits > 1 else 0.2
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, val_idx = next(sss.split(paths, labels))

    train_tfm = v2.Compose([
        v2.Resize(img_size),
        v2.ToDtype(torch.float32, scale=True),
    ])
    val_tfm = v2.Compose([
        v2.Resize(img_size),
        v2.ToDtype(torch.float32, scale=True),
    ])

    train_samples = [(paths[i], labels[i]) for i in train_idx]
    val_samples = [(paths[i], labels[i]) for i in val_idx]

    return (
        FslDataset(train_samples, transform=train_tfm),
        FslDataset(val_samples, transform=val_tfm),
        classes,
    )