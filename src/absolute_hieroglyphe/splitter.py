import csv
import os
import random
import shutil

csv_file = 'data/Tableau_imagette_MB.csv'
dst_dir = 'dataset/'
dst_dir_train = 'dataset/train/'
dst_dir_val = 'dataset/val/'

indicies = {'₁': '_1', '₂': '_2',  '₃': '_3',  '₄': '_4',  '₅': '_5',  '₆': '_6',  '₇': '_7',  '₈': '_8',  '₉': '_9'}

def split(seed, col_name, val_ratio, skip_split, old_dataset):
    if old_dataset:
        src_dir = 'data/Image_DAO_Sith/'
        # src_dir = 'data/Image_DAO_Sith_fixed/'
    else:
        src_dir = 'data/Image_DAO_Sith_fixed/'

    col_index = -1
    class_names = []

    with open(csv_file) as f:
        reader = csv.reader(f)

        if not os.path.isdir(dst_dir):
            os.mkdir(dst_dir)
        else:
            if not skip_split:
                for file in os.listdir(dst_dir):
                    path = os.path.join(dst_dir, file)
                    if os.path.isfile(path):
                        os.remove(path)
                    else:
                        shutil.rmtree(path)

        if not os.path.isdir(dst_dir_train):
            os.mkdir(dst_dir_train)
        if not os.path.isdir(dst_dir_val) and not old_dataset:
            os.mkdir(dst_dir_val)

        for row in reader:
            if col_index == -1:
                for i in range(len(row)):
                    if row[i] == col_name:
                        col_index = i
                        break
                if col_index == -1:
                    print(f"Error: '{col_name}' couldn't be found in the file.")
                    exit(1)
                else:
                    if skip_split:
                        print("Skipping split")
                        return col_index, {}
                continue

            class_name = row[col_index]
            if class_name == "" or class_name == "NA":
                continue
            if class_name not in class_names:
                class_names.append(class_name)

            dst_train = dst_dir_train + class_name + '/'
            if not os.path.isdir(dst_train):
                os.mkdir(dst_train)
            if not old_dataset:
                dst_val = dst_dir_val + class_name + '/'
                if not os.path.isdir(dst_val):
                    os.mkdir(dst_val)

            name = row[0]
            if old_dataset:
                name = name.split(" (")[0]
            for match in indicies.items():
                name = name.replace(match[0], match[1])

            filename = src_dir + name
            if os.path.isfile(filename + '.jpg'):
                ext = '.jpg'
            else:
                ext = '.png'
            filename += ext

            if os.path.isfile(filename):
                shutil.copyfile(filename, dst_train + name + ext)
                if not old_dataset:
                    shutil.copyfile(filename, dst_val + name + ext)
            else:
                print(f"File '{filename}' doesn't exists.")

    # nettoyage
    nb_images = {}
    if not old_dataset:
        removed_files = {}
        total_files = {}

        for class_name in class_names:
            removed_files[class_name] = []
            folder = dst_dir_val + class_name + "/"
            files = os.listdir(folder)
            total_files[class_name] = len(files)
            random.seed(seed)
            random.shuffle(files)
            for i in range(len(files)):
                if (i+1) / len(files) > val_ratio:
                    os.remove(folder + files[i])
                    removed_files[class_name].append(files[i])

        for class_name in class_names:
            folder = dst_dir_train + class_name + "/"
            files = os.listdir(folder)
            for file in files:
                if file not in removed_files[class_name]:
                    os.remove(folder + file)

        for class_name in class_names:
            train_amount = len(removed_files[class_name])
            nb_images[class_name] = [train_amount, total_files[class_name] - train_amount]

    return col_index, nb_images
