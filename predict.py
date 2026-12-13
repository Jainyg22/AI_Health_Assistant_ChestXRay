import os
import cv2
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

# Model file paths
CNN_MODEL_PATH = "models/xray_model.keras"
RISK_MODEL_PATH = "models/risk_model.pkl"
RISK_ENCODER_PATH = "models/risk_label_encoder.pkl"


def load_cnn_model(model_path=CNN_MODEL_PATH):
    """Load the trained Chest X-Ray Keras model with explicit missing-file validation."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Required Chest X-Ray model file not found: '{model_path}'.")
    return tf.keras.models.load_model(model_path)


def load_risk_model(model_path=RISK_MODEL_PATH):
    """Load the trained XGBoost risk model with explicit missing-file validation."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Required risk model file not found: '{model_path}'.")
    return joblib.load(model_path)


def load_risk_label_encoder(encoder_path=RISK_ENCODER_PATH):
    """Load the saved risk label encoder with explicit missing-file validation."""
    if not os.path.exists(encoder_path):
        raise FileNotFoundError(f"Required label encoder file not found: '{encoder_path}'.")
    return joblib.load(encoder_path)


# Load pre-trained models on startup if present (allows clean import & error handling)
cnn_model = load_cnn_model() if os.path.exists(CNN_MODEL_PATH) else None
risk_model = load_risk_model() if os.path.exists(RISK_MODEL_PATH) else None
risk_label_encoder = load_risk_label_encoder() if os.path.exists(RISK_ENCODER_PATH) else None

# Inference settings
IMAGE_SIZE = (160, 160)
DISEASE_LABELS = ["Pneumonia", "Pleural Effusion", "Pneumothorax", "Atelectasis"]
THRESHOLD = float(os.getenv("XRAY_THRESHOLD", "0.50"))
MIN_IMAGE_DIM = 64
MAX_IMAGE_FILE_SIZE_MB = 20

RISK_FEATURE_COLUMNS = [
    "Age", "Gender", "BMI", "Temperature", "HeartRate", "RespiratoryRate",
    "SpO2", "SystolicBP", "DiastolicBP", "Glucose", "Hemoglobin", "Smoking",
    "Diabetes", "Hypertension", "HeartDisease", "PreviousLungDisease",
    "Fever", "Cough", "ChestPain", "Fatigue", "Breathlessness"
]

PHYSIOLOGICAL_RANGES = {
    "age": (0, 120, "years"),
    "height_cm": (50.0, 250.0, "cm"),
    "weight_kg": (10.0, 300.0, "kg"),
    "temperature": (90.0, 110.0, "°F"),
    "heart_rate": (30, 220, "bpm"),
    "resp_rate": (6, 60, "breaths/min"),
    "spo2": (50, 100, "%"),
    "sys_bp": (60, 260, "mmHg"),
    "dia_bp": (30, 160, "mmHg"),
    "glucose": (30, 600, "mg/dL"),
    "hemoglobin": (3.0, 25.0, "g/dL"),
}


def calculate_bmi(height_cm, weight_kg):
    """Calculate BMI (kg/m^2) from height in cm and weight in kg."""
    if height_cm is None or weight_kg is None:
        raise ValueError("Height and weight are required to calculate BMI.")
    if height_cm <= 0:
        raise ValueError("Height must be greater than 0 cm.")
    if weight_kg <= 0:
        raise ValueError("Weight must be greater than 0 kg.")
    height_m = float(height_cm) / 100.0
    return round(float(weight_kg) / (height_m ** 2), 1)


def encode_tri_state(value):
    """Encode 'Yes'/'No'/'Unknown' into 1.0, 0.0, or np.nan without silently converting Unknown to No."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "yes":
            return 1.0
        if normalized == "no":
            return 0.0
        if normalized == "unknown":
            return np.nan
    raise ValueError(f"Invalid tri-state value '{value}'. Expected 'Yes', 'No', or 'Unknown'.")


def validate_patient_inputs(
    age, height_cm, weight_kg, temperature, heart_rate, resp_rate,
    spo2, sys_bp, dia_bp, glucose, hemoglobin
):
    """Validate patient demographics, anthropometrics, and vitals against physiological ranges."""
    errors = []
    values = {
        "age": age,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "temperature": temperature,
        "heart_rate": heart_rate,
        "resp_rate": resp_rate,
        "spo2": spo2,
        "sys_bp": sys_bp,
        "dia_bp": dia_bp,
        "glucose": glucose,
        "hemoglobin": hemoglobin,
    }
    labels = {
        "age": "Age",
        "height_cm": "Height",
        "weight_kg": "Weight",
        "temperature": "Temperature",
        "heart_rate": "Heart Rate",
        "resp_rate": "Respiratory Rate",
        "spo2": "SpO2",
        "sys_bp": "Systolic BP",
        "dia_bp": "Diastolic BP",
        "glucose": "Glucose",
        "hemoglobin": "Hemoglobin",
    }

    for key, val in values.items():
        low, high, unit = PHYSIOLOGICAL_RANGES[key]
        if val is None or not (low <= val <= high):
            errors.append(f"{labels[key]} must be between {low} and {high} {unit}.")

    if sys_bp is not None and dia_bp is not None and sys_bp <= dia_bp:
        errors.append("Systolic BP must be greater than Diastolic BP.")

    return errors


def resolve_symptom_flags(explicit_symptoms, nlp_symptoms, temperature=None):
    """Resolve binary symptom flags, ensuring explicit inputs and measured fever (>=100.4°F) are not overridden by NLP."""
    nlp_set = {s.lower() for s in (nlp_symptoms or [])}
    symptom_keys = ["fever", "cough", "chest pain", "fatigue", "breathlessness"]
    resolved = {}
    for key in symptom_keys:
        explicit_val = (explicit_symptoms or {}).get(key, "From Notes (Auto)")
        if explicit_val == "Yes":
            resolved[key] = 1
        elif explicit_val == "No":
            resolved[key] = 0
        elif key == "fever" and temperature is not None and float(temperature) >= 100.4:
            resolved[key] = 1
        else:
            resolved[key] = 1 if key in nlp_set else 0
    return resolved

def validate_xray_image(
    image_path,
    min_dim=MIN_IMAGE_DIM,
    max_file_size_mb=MAX_IMAGE_FILE_SIZE_MB,
):
    """Validate that the X-ray image exists, is within size limits, is readable, and has sufficient dimensions."""
    if not image_path or not os.path.exists(image_path):
        raise ValueError(f"Unable to read image: file not found at '{image_path}'.")

    file_size = os.path.getsize(image_path)
    if file_size == 0:
        raise ValueError("Unable to assess image: file is empty (0 bytes).")
    max_bytes = max_file_size_mb * 1024 * 1024
    if file_size > max_bytes:
        raise ValueError(
            f"Unable to assess image: file size ({file_size / (1024 * 1024):.1f} MB) "
            f"exceeds maximum allowed {max_file_size_mb} MB."
        )

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image: unsupported or corrupted file '{image_path}'.")

    height, width = image.shape[:2]
    if height < min_dim or width < min_dim:
        raise ValueError(
            f"Unable to assess image: dimensions ({width}x{height}) are smaller than "
            f"minimum required {min_dim}x{min_dim} pixels."
        )
    return image


def preprocess_image(image_path):
    """Validate, resize, convert color, and normalize image for MobileNetV2."""
    image = validate_xray_image(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32) / 255.0
    return np.expand_dims(image, axis=0)


def predict_xray(image_path, threshold=THRESHOLD):
    """Run chest X-ray multi-label classification for the 4 trained conditions."""
    if not (0.0 < float(threshold) < 1.0):
        raise ValueError(f"Decision threshold must be between 0 and 1, got {threshold}.")

    active_cnn = cnn_model if cnn_model is not None else load_cnn_model()
    image = preprocess_image(image_path)
    probabilities = active_cnn.predict(image, verbose=0)[0]
    detected = []
    confidence = {}

    for disease, prob in zip(DISEASE_LABELS, probabilities):
        prob_val = round(float(prob), 3)
        confidence[disease] = prob_val
        if prob >= threshold:
            detected.append(disease)

    confidence = dict(sorted(confidence.items(), key=lambda x: x[1], reverse=True))
    status = "Supported finding detected" if detected else "No supported finding detected"

    return {
        "status": status,
        "detected_diseases": detected,
        "disease_confidence": confidence,
        "threshold": float(threshold),
        "note": (
            "Model probabilities reflect relative confidence for the 4 trained conditions "
            "(Pneumonia, Pleural Effusion, Pneumothorax, Atelectasis) only and are not equivalent "
            "to clinical certainty or a normal diagnosis."
        ),
    }

def predict_risk(patient_data):
    """Predict patient health risk level using XGBoost model."""
    columns = RISK_FEATURE_COLUMNS
    if len(patient_data) != len(columns):
        raise ValueError(
            f"Expected {len(columns)} patient features, got {len(patient_data)}."
        )

    active_risk_model = risk_model if risk_model is not None else load_risk_model()
    active_encoder = risk_label_encoder if risk_label_encoder is not None else load_risk_label_encoder()

    patient = pd.DataFrame([patient_data], columns=columns).astype(float)
    raw_prediction = active_risk_model.predict(patient)[0]
    risk_label = str(active_encoder.inverse_transform([raw_prediction])[0])

    probabilities = active_risk_model.predict_proba(patient)[0]
    confidence = {}
    for label, prob in zip(active_encoder.classes_, probabilities):
        confidence[str(label)] = round(float(prob), 3)

    return {
        "risk": risk_label,
        "risk_confidence": confidence
    }

def generate_gradcam(image_path, class_index=None, alpha=0.4):
    """Generate a Grad-CAM heatmap overlay for the chest X-ray prediction."""
    if not os.path.exists(image_path):
        raise ValueError(f"Unable to read image: {image_path}")
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise ValueError(f"Unable to read image: {image_path}")
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor(preprocess_image(image_path), dtype=tf.float32)

    active_cnn = cnn_model if cnn_model is not None else load_cnn_model()
    base_layer_name = "mobilenetv2_1.00_160"
    if not any(layer.name == base_layer_name for layer in active_cnn.layers):
        raise RuntimeError(f"Expected backbone layer '{base_layer_name}' not found in CNN model.")

    with tf.GradientTape() as tape:
        x = input_tensor
        conv_outputs = None
        after_base = False

        for layer in active_cnn.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if layer.name == base_layer_name:
                conv_outputs = layer(x, training=False)
                tape.watch(conv_outputs)
                x = conv_outputs
                after_base = True
            elif after_base:
                x = layer(x, training=False)
            else:
                x = layer(x, training=False)

        preds = x
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        target_score = preds[:, class_index]

    grads = tape.gradient(target_score, conv_outputs)
    if grads is None:
        raise RuntimeError("Failed to compute gradients for Grad-CAM.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled_grads[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    heatmap_np = heatmap.numpy()

    heatmap_resized = cv2.resize(heatmap_np, (orig_rgb.shape[1], orig_rgb.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_rgb, 1 - alpha, heatmap_colored_rgb, alpha, 0)
    return {
        "overlay_image": overlay,
        "target_disease": DISEASE_LABELS[class_index],
        "target_confidence": round(float(preds[0, class_index]), 3)
    }

def predict_patient(patient_data, image_path=None, threshold=THRESHOLD):
    """Combine risk prediction and optional X-ray analysis."""
    result = predict_risk(patient_data)
    if image_path:
        result.update(predict_xray(image_path, threshold=threshold))
    return result

if __name__ == "__main__":
    print("=" * 60)
    print("Prediction Module Loaded Successfully")
    print("=" * 60)

    # Sample high-risk patient vector for validation
    sample_patient = [
        60, 1, 28.5, 101.2, 105, 24, 89, 150, 90, 190, 11.5,
        1, 1, 1, 0, 0, 1, 1, 0, 1, 1
    ]

    risk_res = predict_risk(sample_patient)
    print("\n--- Risk Prediction Test ---")
    print("Risk Level:", risk_res["risk"])
    print("Risk Confidence:", risk_res["risk_confidence"])

    sample_image = "data/images/images_normalized/1000_IM-0003-2001.dcm.png"
    if os.path.exists(sample_image):
        xray_res = predict_xray(sample_image)
        print("\n--- X-ray Prediction Test ---")
        print("Detected Diseases:", xray_res["detected_diseases"])
        print("Disease Confidence:", xray_res["disease_confidence"])

        combined_res = predict_patient(sample_patient, sample_image)
        print("\n--- Combined Patient Prediction Test ---")
        print("Combined Result:", combined_res)
    else:
        print(f"\nSample image not found at {sample_image}")