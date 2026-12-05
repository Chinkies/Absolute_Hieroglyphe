import ctypes
import glob
import os
import pathlib
import site

import matplotlib.pyplot as plt

for so in sorted(glob.glob(site.getsitepackages()[0] + "/nvidia/*/lib/lib*.so*")):
    try: ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
    except OSError: pass
import tensorflow as tf

def train(seed, epochs, batch_size, col_index, col_name, val_ratio, nb_images, old_dataset, plots_folder):
    # -------------------- Config --------------------

    img_height = 100
    img_width = 100
    weight_file = f'models/model_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.weights.h5'
    data_file = f'{plots_folder}/{col_name}/data_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.txt'

    tf.keras.utils.set_random_seed(seed)

    # -------------------- Datasets --------------------

    data_dir_train = pathlib.Path('dataset/train/')
    data_dir_val = pathlib.Path('dataset/val/')

    if old_dataset:
        print("Using 'old dataset'")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir_train,
            validation_split=0.2,
            subset="training",
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size)

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir_train,
            validation_split=0.2,
            subset="validation",
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size)
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir_train,
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size)

        val_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir_val,
            seed=seed,
            image_size=(img_height, img_width),
            batch_size=batch_size)

    class_names = train_ds.class_names
    num_classes = len(class_names)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    # -------------------- Layers --------------------

    model = tf.keras.Sequential([
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(32, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),

        # tf.keras.layers.Conv2D(64, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
        # tf.keras.layers.ReLU(),
        # tf.keras.layers.Conv2D(64, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
        # tf.keras.layers.ReLU(),
        #
        # tf.keras.layers.SeparableConv2D(128, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.ReLU(),
        # tf.keras.layers.SeparableConv2D(128, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
        # tf.keras.layers.ReLU(),
        #
        # tf.keras.layers.SeparableConv2D(128, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.ReLU(),
        # tf.keras.layers.SeparableConv2D(128, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
        # tf.keras.layers.ReLU(),

        # TODO finir architecture GlyphNet
        # tf.keras.layers.SeparableConv2D(256, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.ReLU(),
        # tf.keras.layers.SeparableConv2D(256, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
        # tf.keras.layers.ReLU(),
        #
        # tf.keras.layers.SeparableConv2D(256, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.ReLU(),
        # tf.keras.layers.SeparableConv2D(256, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.MaxPooling2D(pool_size=(3, 3), strides=(2, 2)),
        # tf.keras.layers.ReLU(),

        # tf.keras.layers.SeparableConv2D(512, kernel_size=3, strides=(1, 1)),
        # tf.keras.layers.BatchNormalization(),
        # tf.keras.layers.ReLU(),
        # tf.keras.layers.GlobalAveragePooling2D(),
        # tf.keras.layers.Dropout(0.15),
        # tf.keras.layers.Softmax(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(num_classes)
    ])

    model.compile(
        optimizer='adam',
        loss=tf.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy'])

    # -------------------- Model training --------------------

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        shuffle=False
    )

    if not os.path.isdir("models"):
        os.mkdir("models")

    model.save_weights(weight_file)

    # -------------------- Plots --------------------

    if not os.path.isdir(f"{plots_folder}/{col_name}"):
        os.makedirs(f"{plots_folder}/{col_name}")

    # Accuracy
    plt.plot(history.history['accuracy'], scaley=False, color="tab:blue")
    plt.plot(history.history['val_accuracy'], scaley=False, color="tab:orange")
    plt.title(f"Model accuracy for {col_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend(['train', 'validation'], loc='upper left')
    plt.savefig(f"{plots_folder}/{col_name}/accu_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.png")
    plt.close()

    # Loss
    plt.plot(history.history['loss'], color="tab:green")
    plt.plot(history.history['val_loss'], color="tab:red")
    plt.title(f"Model loss for {col_name}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(['train', 'validation'], loc='upper left')
    plt.savefig(f"{plots_folder}/{col_name}/loss_s{seed}_b{batch_size}_e{epochs}_c{col_index}_r{val_ratio}_o{old_dataset}.png")
    plt.close()

    # Details
    train_amounts = {_i: 0 for _i in class_names}
    for batch in train_ds:
        for val in batch[1]:
            train_amounts[class_names[val]] += 1
    train_total = sum(train_amounts.values())

    val_amounts = {_i: 0 for _i in class_names}
    for batch in val_ds:
        for val in batch[1]:
            val_amounts[class_names[val]] += 1
    val_total = sum(val_amounts.values())

    true_val_ratio = val_total / (train_total + val_total)

    with open(data_file, "w") as f:
        f.write("---")
        f.write("\nnb_images=" + str(nb_images))
        print("nb_images", str(nb_images))
        f.write("\ntrain_amounts=" + str(train_amounts))
        print("traint_amounts", train_amounts)
        f.write("\ntrain_total=" + str(train_total))
        print("train_total", train_total)
        f.write("\nval_amounts=" + str(val_amounts))
        print("val_amounts", val_amounts)
        f.write("\nval_total=" + str(val_total))
        print("val_total", val_total)
        print("val_ratio", val_ratio)
        f.write(f"\ntrue_val_ratio={true_val_ratio:.4f}")
        print(f"true_val_ratio {true_val_ratio:.4f}")
        f.write(f"\nfinal accuracy={history.history['accuracy'][-1]:.4f}")
        f.write(f"\nfinal loss={history.history['loss'][-1]:.4f}")
        f.write(f"\nfinal val_accuracy={history.history['val_accuracy'][-1]:.4f}")
        f.write(f"\nfinal val_accuracy={history.history['val_loss'][-1]:.4f}")
        f.write("\n")
