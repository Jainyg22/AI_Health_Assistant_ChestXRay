import os
import re
import sys
import pandas as pd

# Allow importing nlp.py from repository root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nlp import clean_text, is_negated_in_sentence

# Disease Keywords
disease_map = {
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


def has_positive_mention(report_text, keywords):
    """Return 1 if any keyword appears in a non-negated sentence context, else 0."""
    cleaned = clean_text(str(report_text))
    sentences = re.split(r"[\.\;\n]+", cleaned)
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        for kw in keywords:
            if re.search(rf"\b{re.escape(kw)}\b", sentence):
                if not is_negated_in_sentence(kw, sentence):
                    return 1
    return 0


def build_cnn_dataset(
    master_csv="data/master_dataset.csv",
    output_csv="data/cnn_dataset.csv",
    image_dir=os.path.join("data", "images", "images_normalized")
):
    """Build negation-aware multi-label chest X-ray dataset CSV."""
    df = pd.read_csv(master_csv)

    # Combine findings + impression
    df["report"] = (
        df["findings"].fillna("") + " " +
        df["impression"].fillna("")
    ).str.lower()

    # Generate negation-aware binary labels
    for disease, keywords in disease_map.items():
        df[disease] = df["report"].apply(
            lambda text: has_positive_mention(text, keywords)
        )

    disease_cols = list(disease_map.keys())
    df["normal"] = (df[disease_cols].sum(axis=1) == 0).astype(int)

    # Keep only existing images
    df["image_path"] = df["filename"].apply(
        lambda x: os.path.join(image_dir, x)
    )
    df = df[df["image_path"].apply(os.path.exists)]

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
    cnn_df.to_csv(output_csv, index=False)
    return cnn_df


if __name__ == "__main__":
    cnn_df = build_cnn_dataset()
    print("=" * 60)
    print("CNN DATASET CREATED (Negation-Aware)")
    print("=" * 60)
    print(cnn_df.head())
    print()
    print(cnn_df.iloc[:, 6:].sum())
    print()
    print(cnn_df.shape)