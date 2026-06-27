import os
import shutil

source = "The IQ-OTHNCCD lung cancer dataset/The IQ-OTHNCCD lung cancer dataset"
dest = "dataset_raw"

os.makedirs(os.path.join(dest, "benign"), exist_ok=True)
os.makedirs(os.path.join(dest, "malignant"), exist_ok=True)
os.makedirs(os.path.join(dest, "normal"), exist_ok=True)

# Copy Bengin → benign
for file in os.listdir(os.path.join(source, "Bengin cases")):
    shutil.copy(os.path.join(source, "Bengin cases", file),
                os.path.join(dest, "benign", file))

# Copy Malignant → malignant
for file in os.listdir(os.path.join(source, "Malignant cases")):
    shutil.copy(os.path.join(source, "Malignant cases", file),
                os.path.join(dest, "malignant", file))

# Copy Normal → normal
for file in os.listdir(os.path.join(source, "Normal cases")):
    shutil.copy(os.path.join(source, "Normal cases", file),
                os.path.join(dest, "normal", file))

print("Merged into normal, benign, and malignant folders")
