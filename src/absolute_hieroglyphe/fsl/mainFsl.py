""" import os
from absolute_hieroglyphe import agument
from absolute_hieroglyphe import splitter
from absolute_hieroglyphe.fsl import fslTrainer

col_names = ["Type_monu", "Mains", "Forme_main", "Doigts", "Doigts_indiv", "Espacement doigts", "Nombre doigts", "Symétrie", "Pouces_distingues", "Angle des coudes", "Type de jointure", "Technique", "Pavois", "Couleur", "Bracelets", "Combinaison"]
col_names = ["Pouces_distingues"]

rebuild_dataset = True
expansion_rate = 10
seed = 92
epochs = 16
batch_size = 16
image_size = (100, 100)
dataset_dir = "dataset"
lr = 1e-3

for col_name in col_names:

    print("--- Starting splitter ---")
    col_index = splitter.split(col_name, not rebuild_dataset)
    print("--- Splitter finished ---")

    if rebuild_dataset and os.path.exists("dataset"):

        print(f"--- Starting image expansion ---")
        agument.transform.set_random_seed(seed)

        for folder in os.listdir("dataset"):

            directory = os.path.join(dataset_dir, folder)
            if os.path.isdir(directory):
                agument.augment_folder(directory, directory, agument.transform, expansion_rate)
        
        print("--- Expansion finished ---")
    
    else:
        print("--- Skipping image expansion ---")

    print(f"--- Starting training for {col_name} ({col_index}) ---")
    fslTrainer.train(
        seed,
        epochs,
        batch_size,
        col_index,
        col_name,
        dataset_dir,
        image_size,
        lr,
        use_shuffled_split=True,
        use_stratified_group_kfold=True,
        use_class_weights=False,
        )
    print("--- Training finished ---") """


""" from itertools import product
import os
from absolute_hieroglyphe import agument
from absolute_hieroglyphe import splitter
from absolute_hieroglyphe.fsl import fslTrainer

col_names = [
    "Type_monu",
    "Mains",
    "Forme_main",
    "Doigts",
    "Doigts_indiv",
    "Espacement doigts",
    "Nombre doigts",
    "Symétrie",
    "Pouces_distingues",
    "Angle des coudes",
    "Type de jointure",
    "Technique",
    "Pavois",
    "Couleur",
    "Bracelets",
    "Combinaison",
]
col_names = ["Pouces_distingues"]

rebuild_dataset = True
expansion_rate = 10
seed = 92
epochs = 16
batch_size = 16
image_size = (100, 100)
dataset_dir = "dataset"
lr = 1e-3

combinations = list(product([False, True], repeat=3))

for col_name in col_names:
    dataset_prepared = False

    for use_shuffled_split, use_class_weights, use_stratified_group_kfold in combinations:
        should_rebuild = rebuild_dataset and not dataset_prepared

        print("--- Starting splitter ---")
        col_index = splitter.split(col_name, not should_rebuild)
        print("--- Splitter finished ---")

        if should_rebuild and os.path.exists(dataset_dir):
            print("--- Starting image expansion ---")
            agument.transform.set_random_seed(seed)

            for folder in os.listdir(dataset_dir):
                directory = os.path.join(dataset_dir, folder)
                if os.path.isdir(directory):
                    agument.augment_folder(
                        directory,
                        directory,
                        agument.transform,
                        expansion_rate,
                    )

            print("--- Expansion finished ---")
            dataset_prepared = True
        else:
            print("--- Skipping image expansion ---")

        combo = {
            "use_shuffled_split": use_shuffled_split,
            "use_class_weights": use_class_weights,
            "use_stratified_group_kfold": use_stratified_group_kfold,
        }

        print(
            f"--- Starting training for {col_name} ({col_index}) | "
            f"combo={combo} ---"
        )

        fslTrainer.train(
            seed,
            epochs,
            batch_size,
            col_index,
            col_name,
            dataset_dir,
            image_size,
            lr,
            combo,
        )
        print("--- Training finished ---") """

from absolute_hieroglyphe import agument, splitter
from absolute_hieroglyphe.fsl import fslTrainer

col_names = ["Type_monu", "Mains", "Forme_main", "Doigts", "Doigts_indiv", "Espacement doigts", "Nombre doigts", "Symétrie", "Pouces_distingues", "Angle des coudes", "Type de jointure", "Technique", "Pavois", "Couleur", "Bracelets", "Combinaison"]
col_names = ["Pavois"]

# Paramètres alignés avec main.py (TensorFlow)
skip_dataset = False
old_dataset = 0
val_ratio = 0.2
expansion_rate = 10
skip_training = False
seed = 92
epochs = 8
batch_size = 16
img_size = (100, 100)
learning_rate = 1e-3
plots_folder = "plots"

# Options de test
shuffle_train = True
use_class_weights = False

for col_name in col_names:
    print("--- Starting splitter ---")
    col_index, nb_images = splitter.split(seed, col_name, val_ratio, skip_dataset, old_dataset)
    print("--- Splitter finished ---")

    if not skip_dataset:
        print(f"--- Starting image expansion for {col_name} ({col_index}) ---")
        agument.transform.set_random_seed(seed)
        agument.augment_classes_even("dataset/train/", agument.transform, expansion_rate)
        if not old_dataset:
            agument.augment_classes_even("dataset/val/", agument.transform, expansion_rate)
        print("--- Expansion finished ---")
    else:
        print("--- Skipping image expansion ---")

    if not skip_training:
        print(f"--- Starting PyTorch training for {col_name} ({col_index}) ---")
        fslTrainer.train(
            seed,
            epochs,
            batch_size,
            col_index,
            col_name,
            "dataset",
            img_size,
            learning_rate,
            val_ratio,
            old_dataset,
            plots_folder,
            shuffle_train,
            use_class_weights,
            nb_images=nb_images
        )
        print("--- PyTorch training finished ---")
    else:
        print("--- Skipping PyTorch training ---")