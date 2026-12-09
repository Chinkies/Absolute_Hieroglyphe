from itertools import product
import os
from absolute_hieroglyphe import agument
from absolute_hieroglyphe import splitter
from absolute_hieroglyphe.fsl import fslTrainer
from pathlib import Path

col_names = ["Mains", "Doigts", "Doigts_indiv", "Espacement doigts", "Pouces_distingues", "Technique", "Pavois", "Couleur", "Combinaison"]

skip_dataset = False
dataset_dir = Path("dataset")
old_dataset = 0
val_ratio = 0.2
expansion_rate = 10
skip_training = False
seed = 92
epochs = 8
batch_size = 16
img_size = (100, 100)
learning_rate = 1e-3
base_plots_folder = Path("plots/pytorch")

combos = [
    (True, False, "classic"),
    (True, True, "invertedF"),
]

for col_name in col_names:
    print(f"\n================ {col_name} ================")

    print("--- Starting splitter ---")
    col_index, nb_images = splitter.split(
        seed,
        col_name,
        val_ratio,
        skip_dataset,
        old_dataset,
    )
    print("--- Splitter finished ---")

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"

    if not skip_dataset:
        print(f"--- Starting image expansion for {col_name} ({col_index}) ---")
        agument.transform.set_random_seed(seed)

        if train_dir.is_dir():
            agument.augment_classes_even(str(train_dir), agument.transform, expansion_rate)
        else:
            raise RuntimeError(f"Dossier d'entraînement introuvable : {train_dir}")

        if not old_dataset:
            if val_dir.is_dir():
                agument.augment_classes_even(str(val_dir), agument.transform, expansion_rate)
            else:
                raise RuntimeError(f"Dossier de validation introuvable : {val_dir}")

        print("--- Expansion finished ---")
    else:
        print("--- Skipping image expansion ---")

    if skip_training:
        print("--- Skipping training ---")
        continue

    for use_shuffled_split, use_class_weights, sub_path in combos:
        combo_plots_dir = str(base_plots_folder / sub_path)
        print(
            f"--- Starting training for {col_name} ({col_index}) | "
            f"class_weights={use_class_weights} ---"
        )

        fslTrainer.train(
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            col_index=col_index,
            col_name=col_name,
            dataset_dir=str(dataset_dir),
            img_size=img_size,
            learning_rate=learning_rate,
            val_ratio=val_ratio,
            old_dataset=old_dataset,
            plots_folder=combo_plots_dir,
            use_shuffled_split=True,
            use_class_weights=use_class_weights,
            nb_images=nb_images,
        )

print("\n--- All trainings finished ---")