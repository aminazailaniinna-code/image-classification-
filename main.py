# ============================================================
# FACE IMAGE CLASSIFICATION PROJECT
# IMT 503 – Artificial Intelligence Assignment
# ============================================================
# This script trains a model to classify face images into
# multiple categories (e.g. happy, sad, angry, surprised, neutral)
# ============================================================

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────
# SETTINGS – Change these to match your dataset
# ──────────────────────────────────────────────
DATASET_PATH = "dataset"        # Folder containing your image subfolders
IMAGE_SIZE   = (64, 64)         # All images will be resized to this
BATCH_SIZE   = 32               # Number of images per training batch
EPOCHS       = 20               # Number of training rounds
TEST_SPLIT   = 0.2              # 20% of data used for testing


# ──────────────────────────────────────────────
# STEP 1: Load & Prepare the Dataset
# ──────────────────────────────────────────────
def load_dataset(dataset_path):
    """
    Loads images from subfolders.
    Each subfolder name = one class label.

    Example folder structure:
        dataset/
            happy/
                img1.jpg
                img2.jpg
            sad/
                img1.jpg
            angry/
                img1.jpg
    """
    print("\n📂 Loading dataset...")

    images = []
    labels = []
    class_names = []

    # Get class names from folder names
    for folder in sorted(os.listdir(dataset_path)):
        folder_path = os.path.join(dataset_path, folder)
        if os.path.isdir(folder_path):
            class_names.append(folder)

    print(f"✅ Found {len(class_names)} classes: {class_names}")

    # Load each image
    for label_index, class_name in enumerate(class_names):
        class_folder = os.path.join(dataset_path, class_name)
        count = 0
        for image_file in os.listdir(class_folder):
            if image_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_path = os.path.join(class_folder, image_file)
                try:
                    img = tf.keras.preprocessing.image.load_img(
                        image_path, target_size=IMAGE_SIZE
                    )
                    img_array = tf.keras.preprocessing.image.img_to_array(img)
                    images.append(img_array)
                    labels.append(label_index)
                    count += 1
                except Exception as e:
                    print(f"  ⚠️  Skipped {image_file}: {e}")
        print(f"  📸 {class_name}: {count} images loaded")

    images = np.array(images, dtype="float32") / 255.0   # Normalize to [0, 1]
    labels = np.array(labels)

    print(f"\n✅ Total images loaded: {len(images)}")
    return images, labels, class_names


# ──────────────────────────────────────────────
# STEP 2: Build the CNN Model
# ──────────────────────────────────────────────
def build_model(num_classes):
    """
    Builds a simple Convolutional Neural Network (CNN).
    Beginner-friendly and well-commented.
    """
    print("\n🏗️  Building the model...")

    model = models.Sequential([

        # --- Block 1: First feature detector ---
        layers.Conv2D(32, (3, 3), activation='relu',
                      input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
        layers.MaxPooling2D(2, 2),

        # --- Block 2: Second feature detector ---
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        # --- Block 3: Third feature detector ---
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),

        # --- Flatten & Classify ---
        layers.Flatten(),
        layers.Dropout(0.5),           # Prevents overfitting
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')  # Output layer
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model


# ──────────────────────────────────────────────
# STEP 3: Train the Model
# ──────────────────────────────────────────────
def train_model(model, X_train, y_train, X_val, y_val):
    """Trains the model and returns the training history."""
    print("\n🚀 Training the model...")

    # Data augmentation – creates slightly modified copies of images
    # so the model learns better from fewer images
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )
    datagen.fit(X_train)

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        verbose=1
    )

    print("\n✅ Training complete!")
    return history


# ──────────────────────────────────────────────
# STEP 4: Evaluate & Plot Results
# ──────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, class_names, history):
    """Evaluates the model and shows results."""
    print("\n📊 Evaluating the model...")

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅ Test Accuracy : {accuracy * 100:.2f}%")
    print(f"✅ Test Loss     : {loss:.4f}")

    # Predictions
    y_pred = np.argmax(model.predict(X_test), axis=1)

    # Classification report
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Plot training history
    plot_history(history)

    # Plot confusion matrix
    plot_confusion_matrix(y_test, y_pred, class_names)


def plot_history(history):
    """Plots accuracy and loss graphs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()

    # Loss
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('training_results.png')
    print("\n📈 Training graph saved as 'training_results.png'")
    plt.show()


def plot_confusion_matrix(y_test, y_pred, class_names):
    """Plots a confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]),
                     ha="center", va="center", color="white" if cm[i, j] > cm.max()/2 else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("📊 Confusion matrix saved as 'confusion_matrix.png'")
    plt.show()


# ──────────────────────────────────────────────
# STEP 5: Save the Model
# ──────────────────────────────────────────────
def save_model(model):
    """Saves the trained model to disk."""
    model.save('model/face_classifier.h5')
    print("\n💾 Model saved to 'model/face_classifier.h5'")


# ──────────────────────────────────────────────
# MAIN – Run Everything
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  FACE IMAGE CLASSIFICATION – IMT 503")
    print("=" * 50)

    # Check dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"\n❌ Dataset folder '{DATASET_PATH}' not found!")
        print("👉 Please create a 'dataset' folder with subfolders for each face class.")
        print("\nExample structure:")
        print("  dataset/")
        print("    happy/   ← put happy face images here")
        print("    sad/     ← put sad face images here")
        print("    angry/   ← put angry face images here")
        exit()

    # Run the pipeline
    X, y, class_names = load_dataset(DATASET_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, random_state=42, stratify=y
    )

    model = build_model(num_classes=len(class_names))
    history = train_model(model, X_train, y_train, X_test, y_test)
    evaluate_model(model, X_test, y_test, class_names, history)
    save_model(model)

    print("\n🎉 All done! Your face classifier is ready.")
