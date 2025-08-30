import os
from model_utils import get_latest_model_version
from train import train_initial_model, update_model
from inference import predict_images
import warnings
import logging

warnings.filterwarnings("ignore")
logging.getLogger("absl").setLevel(logging.ERROR)

import tensorflow as tf
tf.config.run_functions_eagerly(True)

def main():
    models_dir = "models"
    train_dir = "content/processed/train"
    test_dir = "content/processed/test"
    new_dir = "content/new"
    input_dir = "content/input"

    latest_version = get_latest_model_version(models_dir)

    if latest_version is None:
        print("No trained model found. Training from scratch...")
        model = train_initial_model(train_dir, test_dir, models_dir)
    else:
        model_path = os.path.join(models_dir, f"model_v{latest_version}.h5")
        model = tf.keras.models.load_model(model_path)

        new_files_exist = os.path.exists(new_dir) and any(os.listdir(new_dir))
        if new_files_exist:
            model = update_model(model, latest_version, new_dir, models_dir)
        else:
            print("Using existing model for inference...")

    predict_images(model, input_dir)

if __name__ == "__main__":
    main()