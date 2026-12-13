import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def split_by_patient(
    input_csv="data/cnn_dataset.csv",
    train_csv="data/train.csv",
    val_csv="data/val.csv",
    test_size=0.2,
    random_state=42
):
    """Split dataset into train/val sets grouped by patient uid to prevent leakage."""
    df = pd.read_csv(input_csv)
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state
    )
    train_idx, val_idx = next(splitter.split(df, groups=df["uid"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)
    return train_df, val_df


if __name__ == "__main__":
    train_df, val_df = split_by_patient()
    print("=" * 50)
    print("Dataset Split Complete (Patient-Grouped)")
    print("=" * 50)
    print(f"Training Images   : {len(train_df)} (Unique patients: {train_df['uid'].nunique()})")
    print(f"Validation Images : {len(val_df)} (Unique patients: {val_df['uid'].nunique()})")