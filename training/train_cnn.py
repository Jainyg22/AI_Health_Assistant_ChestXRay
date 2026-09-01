import os
import pickle
import matplotlib.pyplot as plt
import tensorflow as tf

from dataset import create_dataset
from model import build_model

# CONFIGURATION
TRAIN_CSV = "data/train.csv"
VAL_CSV = "data/val.csv"

MODEL_PATH = "models/xray_model.keras"
HISTORY_PATH = "history/history.pkl"

os.makedirs("models", exist_ok=True)
os.makedirs("history", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# LOAD DATA
print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

train_dataset = create_dataset(TRAIN_CSV, training=True)
val_dataset = create_dataset(VAL_CSV, training=False)

print("Dataset Loaded Successfully\n")

# BUILD MODEL
print("=" * 60)
print("Building Model...")
print("=" * 60)

model = build_model()

# CALLBACKS

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_auc",
    mode="max",
    save_best_only=True,
    verbose=1
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_auc",
    mode="max",
    patience=4,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

csv_logger = tf.keras.callbacks.CSVLogger(
    "history/training_log.csv"
)

# TRAIN

print("=" * 60)
print("Training Started")
print("=" * 60)

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=15,

    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr,
        csv_logger
    ]

)

# SAVE HISTORY

with open(HISTORY_PATH, "wb") as f:
    pickle.dump(history.history, f)

print("\nHistory Saved")

# EVALUATION

print("\nEvaluating...\n")

results = model.evaluate(val_dataset)

for name, value in zip(model.metrics_names, results):
    print(f"{name:20s}: {value:.4f}")

# PLOTS

plt.figure(figsize=(8,5))

# Works for both "accuracy" and "binary_accuracy"
train_acc = history.history.get(
    "accuracy",
    history.history.get("binary_accuracy")
)

val_acc = history.history.get(
    "val_accuracy",
    history.history.get("val_binary_accuracy")
)

plt.plot(train_acc, label="Train")
plt.plot(val_acc, label="Validation")

plt.title("Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.grid(True)

plt.savefig("plots/accuracy.png")
plt.figure(figsize=(8,5))

plt.plot(
    history.history["loss"],
    label="Train"
)

plt.plot(
    history.history["val_loss"],
    label="Validation"
)

plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("plots/loss.png")
plt.close()

print("\nPlots Saved")

print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(f"Best Model : {MODEL_PATH}")
print(f"History    : {HISTORY_PATH}")
print("Plots      : plots/")