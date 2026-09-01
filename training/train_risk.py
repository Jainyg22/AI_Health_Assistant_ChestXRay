import os
import json
import joblib
import warnings

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# Paths

DATA_PATH = "data/patient_dataset.csv"

MODEL_DIR = "models"
PLOT_DIR = "plots"
HISTORY_DIR = "history"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

# Load Dataset

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("Dataset Loaded")
print(df.shape)
print("=" * 60)

# Features / Labels

X = df.drop("Risk", axis=1)
y = df["Risk"]

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Save label encoder
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "risk_label_encoder.pkl"))

# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42,
)

# Models

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        random_state=42,
        n_jobs=-1,
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="mlogloss",
    ),
}

results = {}

best_model = None
best_name = None
best_accuracy = 0

# Training Loop

for name, model in models.items():

    print(f"\nTraining {name} ...")

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred, average="weighted")
    rec = recall_score(y_test, pred, average="weighted")
    f1 = f1_score(y_test, pred, average="weighted")

    results[name] = {
        "Accuracy": round(acc,4),
        "Precision": round(prec,4),
        "Recall": round(rec,4),
        "F1 Score": round(f1,4),
    }

    print(classification_report(
        y_test,
        pred,
        target_names=label_encoder.classes_
    ))

    if acc > best_accuracy:

        best_accuracy = acc
        best_model = model
        best_name = name
        best_predictions = pred

print("\n")
print("="*60)
print("BEST MODEL :", best_name)
print("Accuracy :", round(best_accuracy*100,2),"%")
print("="*60)

# Save Best Model

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR,"risk_model.pkl")
)

# Save Metrics

with open(
    os.path.join(HISTORY_DIR,"risk_metrics.json"),
    "w"
) as f:

    json.dump(results,f,indent=4)

# Confusion Matrix

cm = confusion_matrix(
    y_test,
    best_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

disp.plot()

plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOT_DIR,
        "risk_confusion_matrix.png"
    )
)

plt.close()

# Feature Importance

importance = best_model.feature_importances_

feature_df = pd.DataFrame({

    "Feature":X.columns,
    "Importance":importance

})

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8,6))

plt.barh(
    feature_df["Feature"],
    feature_df["Importance"]
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOT_DIR,
        "risk_feature_importance.png"
    )
)

plt.close()

print("\nTraining Completed Successfully.")

print("\nMetrics Saved")

print("\nPlots Saved")

print("\nBest Model Saved")