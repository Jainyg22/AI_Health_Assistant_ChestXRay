import json
import os
import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize

DISEASE_COLUMNS = ["pneumonia", "pleural_effusion", "pneumothorax", "atelectasis"]
DISEASE_DISPLAY = {
    "pneumonia": "Pneumonia",
    "pleural_effusion": "Pleural Effusion",
    "pneumothorax": "Pneumothorax",
    "atelectasis": "Atelectasis",
}
IMAGE_SIZE = (160, 160)


def compute_ece(y_true_bin, y_prob, n_bins=10):
    """Compute Expected Calibration Error (ECE) for binary probability predictions."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true_bin)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = np.mean(y_true_bin[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_xgboost(
    data_path="data/patient_dataset.csv",
    model_path="models/risk_model.pkl",
    encoder_path="models/risk_label_encoder.pkl",
    output_dir="evaluation_results",
):
    """Evaluate the saved XGBoost risk model on its stratified 20% test split."""
    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)

    df = pd.read_csv(data_path)
    total_rows = len(df)
    df_clean = df.dropna().reset_index(drop=True)
    excluded_rows = total_rows - len(df_clean)

    X = df_clean.drop("Risk", axis=1)
    y = df_clean["Risk"]

    label_encoder = joblib.load(encoder_path)
    model = joblib.load(model_path)
    y_encoded = label_encoder.transform(y)
    class_names = [str(c) for c in label_encoder.classes_]

    _, X_test, _, y_test = train_test_split(
        X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
    cm = confusion_matrix(y_test, y_pred)

    y_test_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
    roc_auc_ovr_macro = float(roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr"))
    roc_auc_ovr_weighted = float(roc_auc_score(y_test_bin, y_prob, average="weighted", multi_class="ovr"))
    multiclass_logloss = float(log_loss(y_test, y_prob))
    multiclass_brier = float(np.mean(np.sum((y_prob - y_test_bin) ** 2, axis=1)))

    per_class_rows = []
    per_class_dict = {}
    prec_arr = precision_score(y_test, y_pred, average=None, zero_division=0)
    rec_arr = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1_arr = f1_score(y_test, y_pred, average=None, zero_division=0)

    for idx, cls_name in enumerate(class_names):
        cls_auc = float(roc_auc_score(y_test_bin[:, idx], y_prob[:, idx]))
        cls_brier = float(brier_score_loss(y_test_bin[:, idx], y_prob[:, idx]))
        cls_ece = compute_ece(y_test_bin[:, idx], y_prob[:, idx])
        support = int(np.sum(y_test == idx))

        row = {
            "class": cls_name,
            "precision": round(float(prec_arr[idx]), 4),
            "recall": round(float(rec_arr[idx]), 4),
            "f1_score": round(float(f1_arr[idx]), 4),
            "roc_auc_ovr": round(cls_auc, 4),
            "brier_score": round(cls_brier, 4),
            "ece": round(cls_ece, 4),
            "support": support,
        }
        per_class_rows.append(row)
        per_class_dict[cls_name] = row

    # Plots: Confusion Matrix, ROC Curves, Calibration Curves
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(ax=ax, cmap="Blues")
    ax.set_title("XGBoost Risk Confusion Matrix (Test Split)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "plots", "xgboost_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for idx, cls_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_test_bin[:, idx], y_prob[:, idx])
        auc_val = per_class_dict[cls_name]["roc_auc_ovr"]
        ax.plot(fpr, tpr, label=f"{cls_name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("XGBoost One-vs-Rest ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "plots", "xgboost_roc_curves.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for idx, cls_name in enumerate(class_names):
        prob_true, prob_pred = calibration_curve(y_test_bin[:, idx], y_prob[:, idx], n_bins=10)
        ax.plot(prob_pred, prob_true, marker="o", label=f"{cls_name} (ECE={per_class_dict[cls_name]['ece']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("XGBoost Probability Calibration Curves")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "plots", "xgboost_calibration_curves.png"), dpi=150)
    plt.close(fig)

    summary = {
        "dataset_path": data_path,
        "total_dataset_rows": total_rows,
        "evaluated_test_samples": len(X_test),
        "excluded_rows": excluded_rows,
        "split_note": "80/20 stratified train/test split (random_state=42) on synthetic patient_dataset.csv; no separate validation set.",
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc_ovr_macro": round(roc_auc_ovr_macro, 4),
        "roc_auc_ovr_weighted": round(roc_auc_ovr_weighted, 4),
        "log_loss": round(multiclass_logloss, 4),
        "multiclass_brier_score": round(multiclass_brier, 4),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
        "per_class": per_class_dict,
    }

    with open(os.path.join(output_dir, "xgboost_evaluation.json"), "w") as f:
        json.dump(summary, f, indent=4)
    pd.DataFrame(per_class_rows).to_csv(os.path.join(output_dir, "xgboost_per_class.csv"), index=False)
    return summary


def check_patient_leakage(train_csv="data/train.csv", val_csv="data/val.csv"):
    """Check patient-level uid overlap between training and validation CSVs."""
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    train_uids = set(train_df["uid"].tolist())
    val_uids = set(val_df["uid"].tolist())
    overlap = sorted(train_uids.intersection(val_uids))
    return {
        "train_rows": len(train_df),
        "train_unique_uids": len(train_uids),
        "val_rows": len(val_df),
        "val_unique_uids": len(val_uids),
        "leaked_uid_count": len(overlap),
    }


def evaluate_cnn(
    train_csv="data/train.csv",
    val_csv="data/val.csv",
    model_path="models/xray_model.keras",
    image_dir=os.path.join("data", "images", "images_normalized"),
    output_dir="evaluation_results",
    thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
):
    """Evaluate MobileNetV2 chest X-ray model on validation data with leakage checks."""
    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)
    leakage_info = check_patient_leakage(train_csv, val_csv)

    val_df = pd.read_csv(val_csv)
    total_val_rows = len(val_df)
    images = []
    y_true = []
    excluded_records = []

    for idx, row in val_df.iterrows():
        filename = str(row["filename"])
        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            excluded_records.append({"row_index": int(idx), "filename": filename, "reason": "file_not_found"})
            continue
        bgr = cv2.imread(img_path)
        if bgr is None:
            excluded_records.append({"row_index": int(idx), "filename": filename, "reason": "unreadable_image"})
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, IMAGE_SIZE).astype(np.float32) / 255.0
        images.append(resized)
        y_true.append(row[DISEASE_COLUMNS].values.astype(np.float32))

    images_np = np.array(images, dtype=np.float32)
    y_true_np = np.array(y_true, dtype=np.float32)

    model = tf.keras.models.load_model(model_path)
    y_prob = model.predict(images_np, batch_size=32, verbose=0)

    per_disease_rows = []
    per_disease_dict = {}

    fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
    fig_pr, ax_pr = plt.subplots(figsize=(7, 5))
    fig_cm, axes_cm = plt.subplots(2, 2, figsize=(10, 8))

    for i, col in enumerate(DISEASE_COLUMNS):
        yt = y_true_np[:, i]
        yp = y_prob[:, i]
        yp_bin = (yp >= 0.50).astype(int)

        prec = float(precision_score(yt, yp_bin, zero_division=0))
        rec = float(recall_score(yt, yp_bin, zero_division=0))
        f1 = float(f1_score(yt, yp_bin, zero_division=0))
        roc_auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
        pr_auc = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0

        cm = confusion_matrix(yt, yp_bin, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        row = {
            "disease": DISEASE_DISPLAY[col],
            "positives": int(np.sum(yt)),
            "negatives": int(len(yt) - np.sum(yt)),
            "precision_0.5": round(prec, 4),
            "recall_sensitivity_0.5": round(rec, 4),
            "specificity_0.5": round(specificity, 4),
            "f1_score_0.5": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        }
        per_disease_rows.append(row)
        per_disease_dict[col] = row

        fpr, tpr, _ = roc_curve(yt, yp)
        ax_roc.plot(fpr, tpr, label=f"{DISEASE_DISPLAY[col]} (AUC={roc_auc:.4f})")

        pr_p, pr_r, _ = precision_recall_curve(yt, yp)
        ax_pr.plot(pr_r, pr_p, label=f"{DISEASE_DISPLAY[col]} (PR-AUC={pr_auc:.4f})")

        ax_c = axes_cm.flat[i]
        ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Neg", "Pos"]).plot(ax=ax_c, cmap="Blues", colorbar=False)
        ax_c.set_title(f"{DISEASE_DISPLAY[col]} (t=0.50)")

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("MobileNetV2 Per-Disease ROC Curves (Validation Set)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, alpha=0.3)
    plt.figure(fig_roc.number)
    plt.tight_layout()
    fig_roc.savefig(os.path.join(output_dir, "plots", "cnn_roc_curves.png"), dpi=150)
    plt.close(fig_roc)

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("MobileNetV2 Per-Disease Precision-Recall Curves (Validation Set)")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(True, alpha=0.3)
    plt.figure(fig_pr.number)
    plt.tight_layout()
    fig_pr.savefig(os.path.join(output_dir, "plots", "cnn_pr_curves.png"), dpi=150)
    plt.close(fig_pr)

    plt.figure(fig_cm.number)
    plt.tight_layout()
    fig_cm.savefig(os.path.join(output_dir, "plots", "cnn_confusion_matrices.png"), dpi=150)
    plt.close(fig_cm)

    # Threshold comparison on validation data only
    threshold_rows = []
    best_threshold = 0.5
    best_macro_f1 = -1.0
    for t in thresholds:
        yp_bin_all = (y_prob >= t).astype(int)
        macro_prec = float(precision_score(y_true_np, yp_bin_all, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_true_np, yp_bin_all, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_true_np, yp_bin_all, average="macro", zero_division=0))

        specs = []
        for i in range(len(DISEASE_COLUMNS)):
            cm_i = confusion_matrix(y_true_np[:, i], yp_bin_all[:, i], labels=[0, 1])
            tn, fp, _, _ = cm_i.ravel()
            specs.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
        macro_spec = float(np.mean(specs))

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_threshold = float(t)

        threshold_rows.append({
            "threshold": float(t),
            "macro_precision": round(macro_prec, 4),
            "macro_recall_sensitivity": round(macro_rec, 4),
            "macro_specificity": round(macro_spec, 4),
            "macro_f1": round(macro_f1, 4),
        })

    summary = {
        "val_csv_path": val_csv,
        "total_val_rows": total_val_rows,
        "evaluated_samples": len(images_np),
        "excluded_samples_count": len(excluded_records),
        "excluded_records": excluded_records,
        "leakage_check": leakage_info,
        "split_note": (
            "Evaluated on existing data/val.csv only; no independent held-out test set exists in data/. "
            "Threshold selection uses validation data only."
        ),
        "best_validation_threshold_by_macro_f1": best_threshold,
        "best_validation_macro_f1": round(best_macro_f1, 4),
        "per_disease_at_0.5": per_disease_dict,
        "threshold_comparison": threshold_rows,
    }

    with open(os.path.join(output_dir, "cnn_evaluation.json"), "w") as f:
        json.dump(summary, f, indent=4)
    pd.DataFrame(per_disease_rows).to_csv(os.path.join(output_dir, "cnn_per_disease.csv"), index=False)
    pd.DataFrame(threshold_rows).to_csv(os.path.join(output_dir, "cnn_thresholds.csv"), index=False)
    return summary


def write_evaluation_report(xgb_summary, cnn_summary, output_path="evaluation_results/MODEL_EVALUATION_REPORT.md"):
    """Write a comprehensive markdown evaluation report from measured JSON summaries."""
    leak = cnn_summary["leakage_check"]
    lines = [
        "# Model Evaluation Report",
        "",
        "> **Note:** Newly measured evaluation results are stored in `evaluation_results/` and kept separate from prior logs in `history/`.",
        "",
        "## 1. Data Split & Evaluation Limitations",
        f"- **XGBoost (`{xgb_summary['dataset_path']}`):** {xgb_summary['total_dataset_rows']} total rows; {xgb_summary['evaluated_test_samples']} test samples evaluated (20% stratified split, `random_state=42`), {xgb_summary['excluded_rows']} excluded. Dataset is synthetic (`create_patient_dataset.py`) and has no separate 3-way validation/test split.",
        f"- **MobileNetV2 (`{cnn_summary['val_csv_path']}`):** {cnn_summary['total_val_rows']} total validation rows; {cnn_summary['evaluated_samples']} evaluated, {cnn_summary['excluded_samples_count']} excluded.",
        f"- **Patient-Level Leakage Check:** Existing `data/train.csv` ({leak['train_rows']} rows, {leak['train_unique_uids']} unique `uid`s) and `data/val.csv` ({leak['val_rows']} rows, {leak['val_unique_uids']} unique `uid`s) share **{leak['leaked_uid_count']} overlapping patient `uid`s** because they were created prior to the `GroupShuffleSplit` fix.",
        "- **Independent Test Set:** No independent held-out test set currently exists in `data/`. Threshold comparison uses validation data (`data/val.csv`) only.",
        "",
        "## 2. XGBoost Risk Model Results",
        f"- **Accuracy:** {xgb_summary['accuracy']:.4f}",
        f"- **Macro F1:** {xgb_summary['macro_f1']:.4f} | **Weighted F1:** {xgb_summary['weighted_f1']:.4f}",
        f"- **ROC-AUC (OvR Macro / Weighted):** {xgb_summary['roc_auc_ovr_macro']:.4f} / {xgb_summary['roc_auc_ovr_weighted']:.4f}",
        f"- **Log Loss:** {xgb_summary['log_loss']:.4f} | **Multiclass Brier Score:** {xgb_summary['multiclass_brier_score']:.4f}",
        "",
        "| Class | Precision | Recall | F1-Score | ROC-AUC (OvR) | Brier | ECE | Support |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cls_name, row in xgb_summary["per_class"].items():
        lines.append(
            f"| {cls_name} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | "
            f"{row['roc_auc_ovr']:.4f} | {row['brier_score']:.4f} | {row['ece']:.4f} | {row['support']} |"
        )

    lines.extend([
        "",
        "## 3. MobileNetV2 Chest X-Ray Results (Threshold = 0.50)",
        "",
        "| Disease | Positives | Precision | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC | PR-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, row in cnn_summary["per_disease_at_0.5"].items():
        lines.append(
            f"| {row['disease']} | {row['positives']} | {row['precision_0.5']:.4f} | "
            f"{row['recall_sensitivity_0.5']:.4f} | {row['specificity_0.5']:.4f} | {row['f1_score_0.5']:.4f} | "
            f"{row['roc_auc']:.4f} | {row['pr_auc']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. MobileNetV2 Validation Threshold Comparison",
        f"- **Best Validation Threshold (Macro F1):** {cnn_summary['best_validation_threshold_by_macro_f1']:.2f} (Macro F1 = {cnn_summary['best_validation_macro_f1']:.4f})",
        "",
        "| Threshold | Macro Precision | Macro Sensitivity | Macro Specificity | Macro F1 |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in cnn_summary["threshold_comparison"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['macro_precision']:.4f} | "
            f"{row['macro_recall_sensitivity']:.4f} | {row['macro_specificity']:.4f} | {row['macro_f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Generated Artifacts",
        "- JSON: `evaluation_results/xgboost_evaluation.json`, `evaluation_results/cnn_evaluation.json`",
        "- CSV: `evaluation_results/xgboost_per_class.csv`, `evaluation_results/cnn_per_disease.csv`, `evaluation_results/cnn_thresholds.csv`",
        "- Plots: `evaluation_results/plots/xgboost_confusion_matrix.png`, `xgboost_roc_curves.png`, `xgboost_calibration_curves.png`, `cnn_roc_curves.png`, `cnn_pr_curves.png`, `cnn_confusion_matrices.png`",
    ])

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    xgb_res = evaluate_xgboost()
    cnn_res = evaluate_cnn()
    write_evaluation_report(xgb_res, cnn_res)
    print("Comprehensive evaluation complete. Results saved to evaluation_results/")
