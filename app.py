import os

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


app = Flask(__name__)
CORS(app)  # Allow React frontend to access this API.

# Default model path points to model-training/model.h5 in project root.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model-training", "model.h5")

model = None
model_load_error = None


def load_prediction_model():
    """
    Load TensorFlow model once when server starts.
    """
    global model, model_load_error
    if not os.path.isfile(MODEL_PATH):
        model_load_error = (
            f"Model file not found at {MODEL_PATH}. Train or copy model.h5 first."
        )
        return
    model = tf.keras.models.load_model(MODEL_PATH)
    model_load_error = None


def preprocess_image(image_file):
    """
    Convert uploaded image to model-ready array:
    - RGB format
    - Resize to 224x224
    - MobileNetV2 preprocessing
    """
    img = Image.open(image_file).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return (
            jsonify(
                {
                    "error": model_load_error
                    or "Model is not loaded. Check backend logs and model path."
                }
            ),
            500,
        )

    """
    Predict endpoint:
    - Accepts file in form-data as key 'image'
    - Returns benign/malignant with confidence
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file found in request."}), 400

    image = request.files["image"]
    if image.filename == "":
        return jsonify({"error": "Empty filename. Please upload an image."}), 400

    try:
        processed = preprocess_image(image)
        pred_prob = float(model.predict(processed, verbose=0)[0][0])

        # Binary output: 0 -> benign, 1 -> malignant.
        prediction = "Malignant" if pred_prob >= 0.5 else "Benign"
        confidence = pred_prob if prediction == "Malignant" else (1 - pred_prob)

        return jsonify(
            {
                "prediction": prediction,
                "confidence": round(confidence, 4),
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500


if __name__ == "__main__":
    load_prediction_model()
    app.run(host="0.0.0.0", port=5000, debug=True)


# Load model when module is imported too (works for flask run).
load_prediction_model()
