import pandas as pd
import os


# Load Dataset

df = pd.read_csv("data/master_dataset.csv")


# Combine findings + impression

df["report"] = (
    df["findings"].fillna("") + " " +
    df["impression"].fillna("")
).str.lower()


# Disease Keywords

disease_map = {
    "normal": [
        "normal",
        "no acute",
        "negative"
    ],

    "pneumonia": [
        "pneumonia",
        "consolidation",
        "infiltrate"
    ],

    "pleural_effusion": [
        "pleural effusion",
        "effusion"
    ],

    "pneumothorax": [
        "pneumothorax"
    ],

    "atelectasis": [
        "atelectasis"
    ]
}


# Generate Binary Labels

for disease, keywords in disease_map.items():
    df[disease] = df["report"].apply(
        lambda text: int(any(k in text for k in keywords))
    )


# Fix Normal Label


disease_cols = [
    "pneumonia",
    "pleural_effusion",
    "pneumothorax",
    "atelectasis"
]

df["normal"] = (
    df[disease_cols].sum(axis=1) == 0
).astype(int)


# Keep only existing images

IMAGE_DIR = os.path.join(
    "data",
    "images",
    "images_normalized"
)

df["image_path"] = df["filename"].apply(
    lambda x: os.path.join(IMAGE_DIR, x)
)

# Keep only images that actually exist
df = df[df["image_path"].apply(os.path.exists)]


# Save Dataset

cnn_df = df[
    [
        "uid",
        "filename",
        "projection",
        "findings",
        "impression",
        "report",
        "normal",
        "pneumonia",
        "pleural_effusion",
        "pneumothorax",
        "atelectasis"
    ]
]

cnn_df.to_csv(
    "data/cnn_dataset.csv",
    index=False
)
print("="*60)
print("CNN DATASET CREATED")
print("="*60)

print(cnn_df.head())

print()

print(cnn_df.iloc[:,7:].sum())

print()

print(cnn_df.shape)