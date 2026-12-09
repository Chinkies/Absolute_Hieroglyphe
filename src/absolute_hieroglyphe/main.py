import os
import random

col_names = ["Type_monu", "Mains", "Forme_main", "Doigts", "Doigts_indiv", "Espacement doigts", "Nombre doigts", "Symétrie", "Pouces_distingues", "Angle des coudes", "Type de jointure", "Technique", "Pavois", "Couleur", "Bracelets", "Combinaison"]
# problèmes (au moin une classe avec moins de 5 images)
col_names = ["Type_monu", "Forme_main", "Nombre doigts", "Symétrie", "Angle des coudes", "Type de jointure", "Bracelets"]
# sans problèmes
col_names = ["Mains", "Doigts", "Doigts_indiv", "Espacement doigts", "Pouces_distingues", "Technique", "Pavois", "Couleur", "Combinaison"]
col_names = ["Pavois"]

skip_dataset = False
old_dataset = 0
val_ratio = 0.2
expansion_rate = 10
skip_training = False
seeds = [random.randint(0, 1000000000) for _i in range(3)]
# seeds = [178328985]
epochs = 16
batch_sizes = [4, 8, 16, 32, 64]
batch_sizes = [16]
skip_testing = False
reset_csv = True
test_image = "data/Dataset_compl._MB/abydos_ramsesII_1.jpg"
test_folder = "data/Dataset_compl._MB/"
# test_folder = "data/Dataset_compl._MB_no_drawings/"
plots_folder = "plots"
# plots_folder = "plots/equ_o0_split"
csv_file = 'data/Tableau_Dataset_compl._MB_pred.csv'

if reset_csv and os.path.isfile(csv_file):
    print("Suppression du fichier CSV")
    os.remove(csv_file)

for batch_size in batch_sizes:
    for seed in seeds:
        for col_name in col_names:

            print("--- Starting splitter ---")
            from absolute_hieroglyphe import splitter
            col_index, nb_images = splitter.split(seed, col_name, val_ratio, skip_dataset, old_dataset)
            print("--- Splitter finished ---")

            if not skip_dataset:
                print(f"--- Starting image expansion for {col_name} ({col_index}) ---")
                from absolute_hieroglyphe import agument
                agument.transform.set_random_seed(seed)
                agument.augment_classes_even("dataset/train/", agument.transform, expansion_rate)
                if not old_dataset:
                    agument.augment_classes_even("dataset/val/", agument.transform, expansion_rate)
                print("--- Expansion finished ---")
            else:
                print("--- Skipping image expansion ---")

            if not skip_training:
                print(f"--- Starting training for {col_name} ({col_index}) ---")
                from absolute_hieroglyphe import trainer
                trainer.train(seed, epochs, batch_size, col_index, col_name, val_ratio, nb_images, old_dataset, plots_folder)
                print("--- Trainning finished ---")
            else:
                print("--- Skipping training ---")

            if not skip_testing:
                print(f"--- Starting tester for {col_name} ({col_index}) ---")
                from absolute_hieroglyphe import tester
                tester.test(seed, epochs, batch_size, col_index, col_name, test_image, test_folder, csv_file, val_ratio, old_dataset, plots_folder)
                print("--- Testing finished ---")
            else:
                print("--- Skipping testing ---")
