import pandas as pd

df = pd.read_csv("data/cnn_dataset.csv")

print("=" * 60)
print("DATASET SHAPE")
print("=" * 60)
print(df.shape)

print("\n")

print("=" * 60)
print("COLUMNS")
print("=" * 60)
print(df.columns.tolist())

print("\n")

print("=" * 60)
print("NULL VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n")

print("=" * 60)
print("LABEL COUNTS")
print("=" * 60)

label_cols = [
    "normal",
    "pneumonia",
    "pleural_effusion",
    "pneumothorax",
    "atelectasis"
]

for col in label_cols:
    print(f"{col:<20} {df[col].sum()}")

print("\n")

print("=" * 60)
print("ROWS WITH NO LABEL")
print("=" * 60)

rows = (df[label_cols].sum(axis=1) == 0).sum()

print(rows)

print("\n")

print("=" * 60)
print("FIRST 10 LABELS")
print("=" * 60)

print(df[label_cols].head(10))