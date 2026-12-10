import kagglehub
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

print("MEDICAL DIAGNOSIS PROJECT")
print("Downloading X-Ray Dataset...")

# 1. Download Kaggle Dataset
path = kagglehub.dataset_download(
    "paultimothymooney/chest-xray-pneumonia"
)

root = Path(path)

# 2. Find Dataset Folder
train_folder = next(
    (p for p in root.rglob("train")
     if (p / "NORMAL").is_dir()
     and (p / "PNEUMONIA").is_dir()),
    None
)

if train_folder is None:
    raise FileNotFoundError("Dataset folder not found!")

data_dir = train_folder.parent

print("Dataset Found:", data_dir)

# 3. Image Settings
IMAGE_SIZE = (150, 150)
BATCH_SIZE = 32

# 4. Load Training Data
train_data = tf.keras.utils.image_dataset_from_directory(
    data_dir / "train",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["NORMAL", "PNEUMONIA"]
)

# 5. Load Validation Data
val_data = tf.keras.utils.image_dataset_from_directory(
    data_dir / "train",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["NORMAL", "PNEUMONIA"]
)

# 6. Load Test Data
test_data = tf.keras.utils.image_dataset_from_directory(
    data_dir / "test",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_names=["NORMAL", "PNEUMONIA"],
    shuffle=False
)

# 7. Normalize Images
normalization = tf.keras.layers.Rescaling(1./255)

train_data = train_data.map(
    lambda x, y: (normalization(x), y)
)

val_data = val_data.map(
    lambda x, y: (normalization(x), y)
)

test_data = test_data.map(
    lambda x, y: (normalization(x), y)
)

# 8. Build CNN Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(150, 150, 3)),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128, activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        1, activation="sigmoid"
    )
])

# 9. Compile Model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 10. Train Model
print("Training Started...")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# 11. Evaluate Model
loss, accuracy = model.evaluate(test_data)

print("Test Accuracy:", accuracy * 100, "%")

# 12. Save Model
model.save("medical_diagnosis_model.keras")

print("Model Saved Successfully!")

# 13. Display Accuracy Graph
plt.plot(history.history["accuracy"],
         label="Training Accuracy")

plt.plot(history.history["val_accuracy"],
         label="Validation Accuracy")

plt.title("Medical Diagnosis CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

print("PROJECT COMPLETED!")