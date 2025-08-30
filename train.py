import os
import cv2
import numpy as np
import tensorflow as tf
tf.config.run_functions_eagerly(True)
from data_loader import load_data
from model_utils import save_model, move_files
from model_utils import build_model

IMAGE_SIZE = (224, 224)
class_names_label = {"cancer": 0, "normal": 1}


def train_initial_model(train_dir, test_dir, models_dir):
    (train_images, train_labels), (test_images, test_labels) = load_data(train_dir, test_dir)

    train_images = tf.image.resize(train_images, IMAGE_SIZE)
    test_images = tf.image.resize(test_images, IMAGE_SIZE)

    model = build_model()

    model.fit(train_images, train_labels, batch_size=128, epochs=10, validation_split=0.2)

    # Evaluate on test data
    test_loss, test_acc = model.evaluate(test_images, test_labels)
    print(f"Evaluation — Loss: {test_loss:.4f}, Accuracy: {test_acc * 100:.2f}%")

    save_model(model, 1, models_dir)
    print("Initial model trained and saved as model_v1.h5")
    return model


def update_model(model, latest_version, new_dir, models_dir):
    new_images, new_labels = [], []

    for folder in os.listdir(new_dir):
        if folder not in class_names_label:
            continue
        label = class_names_label[folder]
        folder_path = os.path.join(new_dir, folder)
        for file in os.listdir(folder_path):
            img_path = os.path.join(folder_path, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE)
            img = img.astype("float32") / 255.0
            new_images.append(img)
            new_labels.append(label)

    if not new_images:
        print("No new images found. Skipping update.")
        return model

    new_images = np.array(new_images, dtype="float32")
    new_labels = np.array(new_labels, dtype="int32")

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    batch_size = min(len(new_images), 16)
    model.fit(new_images, new_labels, batch_size=batch_size, epochs=3)

    loss, acc = model.evaluate(new_images, new_labels, verbose=0)
    print(f"Update Evaluation — Loss: {loss:.4f}, Accuracy: {acc * 100:.2f}%")

    new_version = latest_version + 1
    save_model(model, new_version, models_dir)
    print(f"Model updated and saved as model_v{new_version}.h5")

    move_files(new_dir, os.path.join(os.path.dirname(new_dir), "processed/train"))
    return model
