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