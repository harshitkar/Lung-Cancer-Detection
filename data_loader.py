import os
import cv2
import numpy as np
from tqdm import tqdm
from preprocessing import preprocess_image

class_names = ['normal', 'abnormal']
class_names_label = {class_name: i for i, class_name in enumerate(class_names)}

def load_data(train_dir, test_dir):
    datasets = [train_dir, test_dir]
    output = []

    for dataset in datasets:
        images, labels = [], []
        print("Loading {}".format(dataset))

        for folder in os.listdir(dataset):
            label = class_names_label[folder]

            for file in tqdm(os.listdir(os.path.join(dataset, folder))):
                img_path = os.path.join(dataset, folder, file)
                img = cv2.imread(img_path)

                if img is not None:
                    img = preprocess_image(img)
                    images.append(img)
                    labels.append(label)

        images = np.array(images, dtype="float32")
        labels = np.array(labels, dtype="int32")
        output.append((images, labels))

    return output
