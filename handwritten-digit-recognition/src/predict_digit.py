from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from tensorflow import keras

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "handwritten_digit_cnn.keras"
)

def predict_digit(image_path):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = keras.models.load_model(MODEL_PATH)

    image = Image.open(image_path).convert("L").resize((28, 28))
    image_array = np.asarray(image, dtype="float32") / 255.0
    image_array = image_array.reshape(1, 28, 28, 1)

    probabilities = model.predict(image_array, verbose=0)[0]
    predicted_digit = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))

    return predicted_digit, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Handwritten Digit Recognition"
    )
    parser.add_argument("image", help="Path to input image")
    args = parser.parse_args()

    digit, confidence = predict_digit(args.image)

    print("Predicted digit:", digit)
    print("Confidence:", f"{confidence:.4f}")
