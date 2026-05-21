# ============================================================
# GENERATE SAMPLE DATASET (For Testing Only)
# ============================================================
# Run this if you don't have a real dataset yet.
# It creates dummy face-like images so you can test the code.
# Replace with real face images before final submission!
# ============================================================

import os
import numpy as np
from PIL import Image

CLASSES     = ["angry", "happy", "neutral", "sad", "surprised"]
IMAGES_PER_CLASS = 50   # Increase this when using real images
IMAGE_SIZE  = (64, 64)
SAVE_PATH   = "dataset"


def generate_sample_images():
    print("🎨 Generating sample dataset for testing...\n")

    for class_name in CLASSES:
        class_folder = os.path.join(SAVE_PATH, class_name)
        os.makedirs(class_folder, exist_ok=True)

        for i in range(IMAGES_PER_CLASS):
            # Generate a random colored image (placeholder for real faces)
            random_image = np.random.randint(0, 255, (*IMAGE_SIZE, 3), dtype=np.uint8)
            img = Image.fromarray(random_image, 'RGB')
            img.save(os.path.join(class_folder, f"{class_name}_{i+1:03d}.jpg"))

        print(f"  ✅ {class_name}: {IMAGES_PER_CLASS} images created")

    print(f"\n🎉 Sample dataset created in '{SAVE_PATH}' folder!")
    print("⚠️  These are random images for TESTING ONLY.")
    print("👉 Replace them with real face images for accurate results.\n")


if __name__ == "__main__":
    generate_sample_images()
