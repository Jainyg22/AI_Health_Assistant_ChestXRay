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

# Load pre-trained models on startup
cnn_model = tf.keras.models.load_model(CNN_MODEL_PATH)
risk_model = joblib.load(RISK_MODEL_PATH)
risk_label_encoder = joblib.load(RISK_ENCODER_PATH)

# Inference settings
IMAGE_SIZE = (160, 160)
DISEASE_LABELS = ["Pneumonia", "Pleural Effusion", "Pneumothorax", "Atelectasis"]
THRESHOLD = 0.50

def preprocess_image(image_path):
    """Resize, convert color, and normalize image for MobileNetV2."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    image = image.astype(np.float32) / 255.0
    return np.expand_dims(image, axis=0)

def predict_xray(image_path):
    """Run chest X-ray disease classification."""
    image = preprocess_image(image_path)
    probabilities = cnn_model.predict(image, verbose=0)[0]
    detected = []
    confidence = {}

    for disease, prob in zip(DISEASE_LABELS, probabilities):
        confidence[disease] = round(float(prob), 3)
        if prob >= THRESHOLD:
            detected.append(disease)

    if not detected:
        detected.append("Normal")

    confidence = dict(sorted(confidence.items(), key=lambda x: x[1], reverse=True))
    return {
        "detected_diseases": detected,
        "disease_confidence": confidence
    }

def predict_risk(patient_data):
    """Predict patient health risk level using XGBoost model."""
    columns = [
        "Age", "Gender", "BMI", "Temperature", "HeartRate", "RespiratoryRate",
        "SpO2", "SystolicBP", "DiastolicBP", "Glucose", "Hemoglobin", "Smoking",
        "Diabetes", "Hypertension", "HeartDisease", "PreviousLungDisease",
        "Fever", "Cough", "ChestPain", "Fatigue", "Breathlessness"
    ]

    patient = pd.DataFrame([patient_data], columns=columns)
    raw_prediction = risk_model.predict(patient)[0]
    risk_label = str(risk_label_encoder.inverse_transform([raw_prediction])[0])

    probabilities = risk_model.predict_proba(patient)[0]
    confidence = {}
    for label, prob in zip(risk_label_encoder.classes_, probabilities):
        confidence[str(label)] = round(float(prob), 3)

    return {
        "risk": risk_label,
        "risk_confidence": confidence
    }

def predict_patient(patient_data, image_path=None):
    """Combine risk prediction and optional X-ray analysis."""
    result = predict_risk(patient_data)
    if image_path:
        result.update(predict_xray(image_path))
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