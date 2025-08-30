import os
import shutil
import tensorflow as tf

def build_model(num_classes=2):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(150, 150, 3)),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(2, 2),

        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.5),

        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def get_latest_model_version(models_dir="models"):
    if not os.path.exists(models_dir):
        return None

    versions = [int(f.split("_v")[-1].split(".")[0]) for f in os.listdir(models_dir) if f.startswith("model_v")]
    return max(versions) if versions else None


def save_model(model, version, models_dir="models"):
    os.makedirs(models_dir, exist_ok=True)
    model.save(os.path.join(models_dir, f"model_v{version}.h5"))


def move_files(src_dir, dest_dir):
    """
    Copy files from src_dir to dest_dir, preserving subfolder structure,
    without deleting the source files.
    """
    if not os.path.exists(src_dir):
        return

    os.makedirs(dest_dir, exist_ok=True)

    for folder in os.listdir(src_dir):
        src_folder = os.path.join(src_dir, folder)
        dest_folder = os.path.join(dest_dir, folder)

        if os.path.isdir(src_folder):
            os.makedirs(dest_folder, exist_ok=True)

            for file in os.listdir(src_folder):
                src_file = os.path.join(src_folder, file)
                dest_file = os.path.join(dest_folder, file)

                shutil.copy2(src_file, dest_file)