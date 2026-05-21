# ============================================================
# PREDICT – Classify a New Face Image
# ============================================================
# Run this AFTER training with main.py
# Usage: python predict.py path/to/your/image.jpg
# ============================================================

import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# ── Settings (must match main.py) ──
IMAGE_SIZE   = (64, 64)
MODEL_PATH   = "model/face_classifier.h5"

# ── Class names – update to match your dataset folders ──
CLASS_NAMES  = ["angry", "happy", "neutral", "sad", "surprised"]


def predict_image(image_path):
    """Loads an image and predicts its class."""

    # Load trained model
    print(f"📦 Loading model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load and preprocess the image
    print(f"🖼️  Loading image: {image_path}")
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=IMAGE_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Make prediction
    predictions = model.predict(img_array)[0]
    predicted_index = np.argmax(predictions)
    predicted_class = CLASS_NAMES[predicted_index]
    confidence = predictions[predicted_index] * 100

    # Display result
    print(f"\n✅ Predicted Class : {predicted_class.upper()}")
    print(f"✅ Confidence      : {confidence:.2f}%")

    print("\n📊 All Class Probabilities:")
    for name, prob in zip(CLASS_NAMES, predictions):
        bar = "█" * int(prob * 30)
        print(f"  {name:<12} {prob*100:5.1f}%  {bar}")

    # Show the image with prediction
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.title(f"Predicted: {predicted_class.upper()} ({confidence:.1f}%)", fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("prediction_result.png")
    plt.show()
    print("\n🖼️  Result saved as 'prediction_result.png'")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Please provide an image path.")
        print("Usage: python predict.py path/to/face_image.jpg")
    else:
        predict_image(sys.argv[1])
