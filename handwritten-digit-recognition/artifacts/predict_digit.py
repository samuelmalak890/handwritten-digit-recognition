import numpy as np
import tensorflow as tf
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "handwritten_digit_cnn.keras"
model = tf.keras.models.load_model(MODEL_PATH)

def predict_digit(image_28x28):
    """Predict a digit from a 28x28 grayscale NumPy-compatible image.

    Input pixel range can be [0, 255] or [0, 1].
    Returns (predicted_digit, probabilities).
    """
    image = np.asarray(image_28x28, dtype=np.float32)

    if image.shape != (28, 28):
        raise ValueError("Expected a 28x28 grayscale image.")

    if image.max() > 1.0:
        image = image / 255.0

    probabilities = model.predict(
        image.reshape(1, 28, 28, 1),
        verbose=0
    )[0]

    return int(np.argmax(probabilities)), probabilities.tolist()
