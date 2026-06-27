import os
import shutil
import random

source_dir = "dataset_raw"
base_dir = "dataset"

splits = ["train", "val", "test"]
categories = ["normal", "benign", "malignant"]

# Create folder structure
for split in splits:
    for category in categories:
        os.makedirs(os.path.join(base_dir, split, category), exist_ok=True)

split_ratio = (0.7, 0.15, 0.15)

for category in categories:
    images = os.listdir(os.path.join(source_dir, category))
    random.shuffle(images)

    train_end = int(split_ratio[0] * len(images))
    val_end = int((split_ratio[0] + split_ratio[1]) * len(images))

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    for img in train_imgs:
        shutil.copy(os.path.join(source_dir, category, img),
                    os.path.join(base_dir, "train", category, img))

    for img in val_imgs:
        shutil.copy(os.path.join(source_dir, category, img),
                    os.path.join(base_dir, "val", category, img))

    for img in test_imgs:
        shutil.copy(os.path.join(source_dir, category, img),
                    os.path.join(base_dir, "test", category, img))

print("Dataset split completed")
