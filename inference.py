import os
import numpy as np
import tensorflow as tf
from data_loader import class_names
from preprocessing import preprocess_image 

def predict_images(model, input_dir="content/input"):
    if not os.path.exists(input_dir):
        print(f"Input directory '{input_dir}' does not exist.")
        return

    files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
    if not files:
        print("No files present in the input directory.")
        return

    print("\nOUTPUT:")
    for file in files:
        try:
            img_path = os.path.join(input_dir, file)
            img = tf.keras.utils.load_img(img_path)
            img = tf.keras.utils.img_to_array(img)

            img_array = preprocess_image(img)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(img_array, verbose=0)
            pred_label = np.argmax(predictions, axis=1)[0]

            print(f"{file} -> {class_names[pred_label]}")
        except Exception as e:
            print(f"Failed to process {file}: {e}")
