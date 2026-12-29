import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input

DRIVE = "/content/drive/MyDrive"
OUT = f"{DRIVE}/Extracted_Features_DS"

# name: (image folder, expected number of images)   <-- check these paths
DATASETS = {
    "CP-CHILD-A": (f"{DRIVE}/CP-CHILD-A/CP-CHILD-A", 8000),
    "CP-CHILD-B": (f"{DRIVE}/CP-CHILD-B", 1500),
    "PolypsSet":  (f"{DRIVE}/Polyps2", 35981),
}


def load(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return preprocess_input(tf.image.resize(img, (224, 224)))


model = ResNet50(include_top=False, weights="imagenet", pooling="avg")

for name, (folder, expected) in DATASETS.items():
    save_dir = f"{OUT}/{name}"
    if os.path.exists(f"{save_dir}/Database.csv"):
        print(name, "already done, skipping")
        continue

    paths = sorted(str(p) for p in Path(folder).rglob("*")
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    class_of = [Path(p).parent.name for p in paths]
    classes = sorted(set(class_of))
    print(f"\n{name}: {len(paths)} images, label 0, 1 = {classes}")
    if len(paths) != expected or len(classes) != 2:
        print(f"SKIPPED: expected {expected} images in 2 class folders. Check the path.")
        continue
    labels = np.array([classes.index(c) for c in class_of])

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(tf.data.AUTOTUNE)
    start = time.time()
    features = model.predict(ds)
    seconds = time.time() - start

    os.makedirs(save_dir, exist_ok=True)
    pd.DataFrame({"path": paths, "label": labels}).to_csv(f"{save_dir}/files.csv", index=False)
    df = pd.DataFrame(features)
    df["label"] = labels
    df.to_csv(f"{save_dir}/Database.csv", index=False)
    print(f"Saved {features.shape} to {save_dir} (extraction {seconds:.1f} s)")