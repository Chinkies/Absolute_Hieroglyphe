import csv
import os
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix


def test(seed, epochs, batch_size, col_index, col_name, image, folder, csv_file, val_ratio, old_dataset, plots_folder):
    weight_file = f'models/model_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.weights.h5'
    data_file = f'{plots_folder}/{col_name}/data_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.txt'
    labelised_csv_file = 'data/Tableau_Dataset_compl._MB_labélisé.csv'

    # -------------------- Config --------------------

    img_height = 100
    img_width = 100

    tf.keras.utils.set_random_seed(seed)

    # -------------------- Datasets --------------------

    data_dir_train = pathlib.Path('dataset/train/')
    data_dir_val = pathlib.Path('dataset/val/')

    if old_dataset:
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir_train,
            validation_split=0.2,
            subset="validation",
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size)
    else:
        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir_val,
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size)

    class_names = val_ds.class_names
    num_classes = len(class_names)
    class_names_inv = {class_names[i]: i for i in range(num_classes)}

    val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    # -------------------- Layers --------------------

    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(num_classes)
    ])

    # -------------------- Model load --------------------

    # seams useless, but actually it builds the model, where model.build() doesn't work
    model.predict(val_ds, batch_size=batch_size, verbose=0)

    model.load_weights(weight_file)

    # -------------------- Confusion Matrix --------------------

    if not os.path.isdir(f"{plots_folder}/{col_name}"):
        os.makedirs(f"{plots_folder}/{col_name}")

    y_pred = model.predict(val_ds, batch_size=batch_size)
    y_pred = np.argmax(y_pred, axis=1)

    y_test_list = []
    for image_batch, labels_batch in val_ds:
        y_test_list.append(labels_batch)

    y_test = []
    for batch in y_test_list:
        for tensor in batch:
            y_test.append(int(tensor))

    conf_mat = confusion_matrix(y_test, y_pred)
    print("Confusion matrix :", conf_mat)

    fig = plt.figure()
    ax = fig.add_subplot()
    res = ax.imshow(np.array(conf_mat), cmap=plt.cm.Blues, interpolation='nearest')

    plt.xticks(range(num_classes), class_names)
    plt.yticks(range(num_classes), class_names)

    for x in range(len(conf_mat[0])):
        for tensor in range(len(conf_mat)):
            ax.annotate(str(conf_mat[x][tensor]), xy=(tensor, x),
                        horizontalalignment='center', verticalalignment='center')

    fig.colorbar(res)

    plt.title(f"Model confusion matrix for {col_name}")
    plt.savefig(f"{plots_folder}/{col_name}/cmat_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.png")
    plt.close()

    # -------------------- CSV & stats --------------------

    # prediction = test_image(model, batch_size, (img_width, img_height), image)
    # print(f"predicted class for {col_name} of {image} is", class_names[prediction])

    predictions = test_folder(model, batch_size, (img_width, img_height), folder)
    image_names = os.listdir(folder)

    rows = []
    if os.path.isfile(csv_file):
        file = open(csv_file, "r")
        reader = csv.reader(file)
        for row in reader:
            rows.append(row)
        file.close()
        first_row = rows[0]
    else:
        first_row = ["Image name"]

    print("Écriture du CSV")
    file = open(csv_file, "w")
    writer = csv.writer(file)
    writer.writerow(first_row + [col_name])
    for y in range(len(predictions)):
        prediction = class_names[predictions[y]]
        if rows:
            writer.writerow(rows[y + 1] + [prediction])
        else:
            image_name = image_names[y]
            writer.writerow([image_name, prediction])
    file.close()

    # Stats
    label_list = []
    if os.path.isfile(labelised_csv_file):
        file = open(labelised_csv_file, "r")
        reader = csv.reader(file)
        col_index2 = -1
        for row in reader:
            if col_index2 == -1:
                for y in range(len(row)):
                    if row[y] == col_name:
                        col_index2 = y
            else:
                label_list.append(class_names_inv[row[col_index2]])
        file.close()

    print("Lenght of label_list =", len(label_list))
    print("Lenght of predictions =", len(predictions))

    if not len(label_list) == len(predictions):
        print("Both length shoud be equal")
        return

    conf_mat = confusion_matrix(label_list, predictions)
    print("Confusion matrix :", conf_mat)

    trues, total = 0, 0
    for y in range(len(conf_mat)): # rows
        for x in range(len(conf_mat[0])): # columns
            total += conf_mat[y][x]
            if y == x:
                trues += conf_mat[y][x]

    mode = 'w'
    if os.path.isfile(data_file):
        mode = 'a'
    with open(data_file, mode) as f:
        f.write("\nlabel_list=" + str(len(label_list)))
        f.write("\npredictions=" + str(len(predictions)))
        f.write(f"\nTest accuracy = {trues / total:.4f}")
        print(f"Accuracy = {trues / total:.4f}")
        f.write("\n")

    fig = plt.figure()
    ax = fig.add_subplot()
    res = ax.imshow(np.array(conf_mat), cmap=plt.cm.Blues, interpolation='nearest')

    plt.xticks(range(num_classes), class_names)
    plt.yticks(range(num_classes), class_names)

    for x in range(len(conf_mat[0])):
        for tensor in range(len(conf_mat)):
            ax.annotate(str(conf_mat[x][tensor]), xy=(tensor, x),
                        horizontalalignment='center', verticalalignment='center')

    fig.colorbar(res)

    plt.title(f"Model confusion matrix for {col_name}")
    plt.savefig(f"{plots_folder}/{col_name}/csv_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.png")
    plt.close()


def test_image(model, batch_size, img_size, file):
    image = tf.keras.utils.load_img(file, target_size=img_size)
    input_arr = tf.keras.utils.img_to_array(image)
    input_arr = np.array([input_arr])

    y_pred = model.predict(input_arr, batch_size=batch_size)
    y_pred = np.argmax(y_pred, axis=1)
    return y_pred[0]


def test_folder(model, batch_size, img_size, folder):
    image_arr = []
    for file in os.listdir(folder):
        image = tf.keras.utils.load_img(folder + '/' + file, target_size=img_size)
        input_arr = tf.keras.utils.img_to_array(image)
        image_arr.append(input_arr)

    y_pred = model.predict(np.array(image_arr), batch_size=batch_size)
    y_pred = np.argmax(y_pred, axis=1)

    return y_pred
