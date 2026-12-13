import os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from predict import (
    DISEASE_LABELS,
    RISK_FEATURE_COLUMNS,
    generate_gradcam,
    risk_label_encoder,
    risk_model,
    validate_xray_image,
)

_TREE_EXPLAINER = None


def get_tree_explainer():
    """Return a cached SHAP TreeExplainer for the saved XGBoost risk model."""
    global _TREE_EXPLAINER
    if _TREE_EXPLAINER is None:
        _TREE_EXPLAINER = shap.TreeExplainer(risk_model)
    return _TREE_EXPLAINER


def _extract_multiclass_shap(shap_values, n_features, n_classes):
    """Normalize SHAP output across SHAP versions into shape (n_samples, n_features, n_classes)."""
    if isinstance(shap_values, list):
        # Older SHAP returns list of (n_samples, n_features) arrays per class
        return np.stack(shap_values, axis=-1)
    arr = np.asarray(shap_values)
    if arr.ndim == 3 and arr.shape[1] == n_features and arr.shape[2] == n_classes:
        return arr
    if arr.ndim == 3 and arr.shape[0] == n_classes and arr.shape[2] == n_features:
        return np.transpose(arr, (1, 2, 0))
    raise ValueError(f"Unexpected multi-class SHAP shape: {arr.shape}")


def explain_risk_prediction(patient_data, top_k=10):
    """Compute per-class and predicted-class SHAP explanations for a single 21-feature patient vector."""
    if len(patient_data) != len(RISK_FEATURE_COLUMNS):
        raise ValueError(
            f"Expected {len(RISK_FEATURE_COLUMNS)} patient features, got {len(patient_data)}."
        )

    patient_df = pd.DataFrame([patient_data], columns=RISK_FEATURE_COLUMNS).astype(float)
    pred_idx = int(risk_model.predict(patient_df)[0])
    class_names = [str(c) for c in risk_label_encoder.classes_]
    predicted_class = class_names[pred_idx]

    explainer = get_tree_explainer()
    raw_shap = explainer.shap_values(patient_df)
    shap_3d = _extract_multiclass_shap(raw_shap, len(RISK_FEATURE_COLUMNS), len(class_names))

    expected_vals = np.asarray(explainer.expected_value).reshape(-1)
    base_value = float(expected_vals[pred_idx]) if len(expected_vals) > pred_idx else float(expected_vals[0])

    pred_shap = shap_3d[0, :, pred_idx]
    all_class_shap = {
        cls_name: shap_3d[0, :, idx].tolist()
        for idx, cls_name in enumerate(class_names)
    }

    rows = []
    for feat, val, sv in zip(RISK_FEATURE_COLUMNS, patient_df.iloc[0].values, pred_shap):
        display_val = "Unknown (NaN)" if np.isnan(val) else round(float(val), 2)
        rows.append({
            "feature": feat,
            "value": display_val,
            "shap_value": round(float(sv), 4),
            "abs_shap": abs(float(sv)),
            "direction": "Pushes higher" if sv >= 0 else "Pushes lower",
        })

    contrib_df = pd.DataFrame(rows).sort_values("abs_shap", ascending=False).reset_index(drop=True)
    top_df = contrib_df.head(top_k).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = ["#d9534f" if v >= 0 else "#337ab7" for v in top_df["shap_value"]]
    labels = [f"{r['feature']} = {r['value']}" for _, r in top_df.iterrows()]
    ax.barh(labels, top_df["shap_value"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel(f"SHAP Value (Impact on '{predicted_class}' Log-Odds)")
    ax.set_title(f"Individual Prediction Explanation — Predicted Class: {predicted_class}")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    return {
        "predicted_class": predicted_class,
        "base_value": round(base_value, 4),
        "contributions": contrib_df.drop(columns=["abs_shap"]),
        "all_class_shap": all_class_shap,
        "figure": fig,
    }


def generate_shap_summary(data_path="data/patient_dataset.csv", max_samples=400, top_k=15):
    """Generate global multi-class SHAP feature importance and summary bar plot."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found for SHAP summary: {data_path}")

    df = pd.read_csv(data_path)
    X = df[RISK_FEATURE_COLUMNS].astype(float)
    if len(X) > max_samples:
        X = X.sample(n=max_samples, random_state=42)

    class_names = [str(c) for c in risk_label_encoder.classes_]
    explainer = get_tree_explainer()
    raw_shap = explainer.shap_values(X)
    shap_3d = _extract_multiclass_shap(raw_shap, len(RISK_FEATURE_COLUMNS), len(class_names))

    # Mean |SHAP| per feature per class
    mean_abs_per_class = np.mean(np.abs(shap_3d), axis=0)  # (21, 3)
    summary_df = pd.DataFrame({"feature": RISK_FEATURE_COLUMNS})
    for idx, cls_name in enumerate(class_names):
        summary_df[cls_name] = mean_abs_per_class[:, idx]
    summary_df["overall_importance"] = np.mean(mean_abs_per_class, axis=1)
    summary_df = summary_df.sort_values("overall_importance", ascending=False).reset_index(drop=True)

    plot_df = summary_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    left = np.zeros(len(plot_df))
    palette = {"High": "#d9534f", "Medium": "#f0ad4e", "Low": "#5cb85c"}
    for cls_name in class_names:
        vals = plot_df[cls_name].values
        ax.barh(
            plot_df["feature"],
            vals,
            left=left,
            label=f"Class: {cls_name}",
            color=palette.get(cls_name),
        )
        left += vals

    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Model Output)")
    ax.set_title("Global Multi-Class Feature Importance (SHAP Summary)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    return {
        "importance_table": summary_df,
        "figure": fig,
        "samples_used": len(X),
    }


def explain_xray_all_conditions(image_path, alpha=0.4):
    """Return original RGB image and Grad-CAM overlays for all 4 supported X-ray labels."""
    orig_bgr = validate_xray_image(image_path)
    orig_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    gradcam_by_disease = {}
    for idx, disease in enumerate(DISEASE_LABELS):
        gradcam_by_disease[disease] = generate_gradcam(image_path, class_index=idx, alpha=alpha)
    return {
        "original_image": orig_rgb,
        "gradcam_by_disease": gradcam_by_disease,
    }
