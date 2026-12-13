import hashlib
import importlib
import json
import os
import platform
from datetime import datetime, timezone


def _sha256(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _pkg_version(name):
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return "not_installed"


def export_model_metadata(output_path="models/model_metadata.json"):
    """Record reproducible model artifacts, training configurations, library versions, and evaluation paths."""
    model_files = [
        "models/xray_model.keras",
        "models/risk_model.pkl",
        "models/risk_label_encoder.pkl",
    ]
    artifacts = {}
    for path in model_files:
        artifacts[path] = {
            "exists": os.path.exists(path),
            "size_bytes": os.path.getsize(path) if os.path.exists(path) else None,
            "sha256": _sha256(path),
        }

    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": {
            "tensorflow": _pkg_version("tensorflow"),
            "xgboost": _pkg_version("xgboost"),
            "scikit-learn": _pkg_version("sklearn"),
            "shap": _pkg_version("shap"),
            "spacy": _pkg_version("spacy"),
            "streamlit": _pkg_version("streamlit"),
            "pandas": _pkg_version("pandas"),
            "numpy": _pkg_version("numpy"),
            "opencv": _pkg_version("cv2"),
            "pydantic": _pkg_version("pydantic"),
        },
        "training_configurations": {
            "xgboost_risk_model": {
                "script": "training/train_risk.py",
                "dataset": "data/patient_dataset.csv",
                "num_features": 21,
                "split": "80/20 stratified (random_state=42)",
                "hyperparameters": {
                    "n_estimators": 300,
                    "max_depth": 6,
                    "learning_rate": 0.05,
                    "subsample": 0.8,
                    "colsample_bytree": 0.8,
                    "random_state": 42,
                    "eval_metric": "mlogloss",
                },
            },
            "mobilenetv2_xray_model": {
                "script": "training/train_cnn.py",
                "architecture": "MobileNetV2 (ImageNet weights, last 20 layers unfrozen)",
                "input_shape": [160, 160, 3],
                "labels": ["Pneumonia", "Pleural Effusion", "Pneumothorax", "Atelectasis"],
                "loss": "binary_crossentropy",
                "optimizer": "Adam(learning_rate=3e-5)",
                "epochs": 15,
            },
        },
        "artifacts": artifacts,
        "evaluation_reports": [
            "evaluation_results/xgboost_evaluation.json",
            "evaluation_results/cnn_evaluation.json",
            "evaluation_results/nlp_evaluation.json",
            "evaluation_results/MODEL_EVALUATION_REPORT.md",
        ],
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metadata, f, indent=4)
    return metadata


if __name__ == "__main__":
    export_model_metadata()
    print("Saved models/model_metadata.json")
