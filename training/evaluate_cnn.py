import os
import json
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

# File paths and configuration
MODEL_PATH = "models/xray_model.keras"
VAL_CSV_PATH = "data/val.csv"
IMAGE_DIR = os.path.join("data", "images", "images_normalized")
IMAGE_SIZE = (160, 160)
LABEL_COLUMNS = ["pneumonia", "pleural_effusion", "pneumothorax", "atelectasis"]
OUTPUT_JSON_PATH = "history/xray_per_disease_metrics.json"

def preprocess_image(image_path):
    """Load and normalize image for model input."""
    image = cv2.imread(image_path)
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE)
    return image.astype(np.float32) / 255.0

def evaluate():
    """Run validation dataset evaluation and calculate per-disease metrics."""
    print("=" * 60)
    print("Loading CNN Model for Per-Disease Evaluation...")
    print("=" * 60)
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    
    model = tf.keras.models.load_model(MODEL_PATH)
    val_df = pd.read_csv(VAL_CSV_PATH)
    
    images = []
    y_true = []
    valid_indices = []

    print(f"Loading validation images from {VAL_CSV_PATH}...")
    for idx, row in val_df.iterrows():
        img_path = os.path.join(IMAGE_DIR, str(row["filename"]))
        if os.path.exists(img_path):
            img = preprocess_image(img_path)
            if img is not None:
                images.append(img)
                labels = row[LABEL_COLUMNS].values.astype(np.float32)
                y_true.append(labels)
                valid_indices.append(idx)
    
    images = np.array(images, dtype=np.float32)
    y_true = np.array(y_true, dtype=np.float32)
    print(f"Successfully loaded {len(images)} valid images for evaluation.")
    
    print("Running Model Inference...")
    y_prob = model.predict(images, batch_size=32, verbose=1)
    
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    metrics_report = {
        "total_eval_samples": len(images),
        "disease_metrics_default_0.5": {},
        "threshold_analysis": {}
    }
    
    print("\n" + "=" * 60)
    print("PER-DISEASE EVALUATION METRICS (Threshold = 0.50)")
    print("=" * 60)
    print(f"{'Disease':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'ROC-AUC':<10}")
    print("-" * 70)
    
    for i, disease in enumerate(LABEL_COLUMNS):
        yt = y_true[:, i]
        yp_prob = y_prob[:, i]
        yp_bin = (yp_prob >= 0.50).astype(int)
        
        prec = float(precision_score(yt, yp_bin, zero_division=0))
        rec = float(recall_score(yt, yp_bin, zero_division=0))
        f1 = float(f1_score(yt, yp_bin, zero_division=0))
        try:
            auc = float(roc_auc_score(yt, yp_prob))
        except ValueError:
            auc = 0.0
            
        metrics_report["disease_metrics_default_0.5"][disease] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4)
        }
        
        disease_name = disease.replace("_", " ").title()
        print(f"{disease_name:<20} | {prec:<10.4f} | {rec:<10.4f} | {f1:<10.4f} | {auc:<10.4f}")
        
    print("-" * 70)
    
    print("\n" + "=" * 60)
    print("THRESHOLD ANALYSIS ACROSS LABELS")
    print("=" * 60)
    
    for t in thresholds:
        yp_bin = (y_prob >= t).astype(int)
        macro_prec = float(precision_score(y_true, yp_bin, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_true, yp_bin, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_true, yp_bin, average="macro", zero_division=0))
        
        metrics_report["threshold_analysis"][str(t)] = {
            "macro_precision": round(macro_prec, 4),
            "macro_recall": round(macro_rec, 4),
            "macro_f1": round(macro_f1, 4)
        }
        print(f"Threshold: {t:.2f} -> Macro Precision: {macro_prec:.4f}, Macro Recall: {macro_rec:.4f}, Macro F1: {macro_f1:.4f}")

    os.makedirs(os.path.dirname(OUTPUT_JSON_PATH), exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w") as f:
        json.dump(metrics_report, f, indent=4)
        
    print(f"\nPer-disease evaluation report saved to {OUTPUT_JSON_PATH}")

if __name__ == "__main__":
    evaluate()
