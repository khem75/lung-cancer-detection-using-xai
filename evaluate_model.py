import os
import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg') # Non-interactive backend to avoid GUI threads
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import seaborn as sns

print("Loading model...")
model = tf.keras.models.load_model("model.h5")

test_dir = "dataset/test"
os.makedirs("static/uploads", exist_ok=True)

test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical',
    shuffle=False
)

print("Predicting on test data...")
y_pred_prob = model.predict(test_data)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = test_data.classes

class_names = ["Normal", "Benign", "Malignant"]

print("Generating confusion matrix...")
cm = confusion_matrix(y_true, y_pred)
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("static/uploads/confusion_matrix.png", dpi=150)
plt.close()
print("Saved confusion matrix to static/uploads/confusion_matrix.png")

print("\nClassification Report:\n")
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)
with open("static/uploads/classification_report.txt", "w") as f:
    f.write(report)

print("Generating Multi-Class ROC Curves...")
# Binarize label classes for ROC plotting
y_true_bin = label_binarize(y_true, classes=[0, 1, 2])
n_classes = 3

plt.figure(figsize=(7, 6))
colors = ['#16a34a', '#d97706', '#dc2626'] # Green, Orange, Red

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=colors[i], lw=2.5,
             label=f'ROC {class_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-Class ROC Curve')
plt.legend(loc="lower right")
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig("static/uploads/roc_curve.png", dpi=150)
plt.close()
print("Saved ROC curve to static/uploads/roc_curve.png")
