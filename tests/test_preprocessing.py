import pandas as pd
from preprocessing.create_multilabel_dataset import disease_map, has_positive_mention
from preprocessing.split_dataset import split_by_patient


def test_negated_radiology_report_not_labeled_positive():
    report = "No focal consolidation, pneumothorax, or pleural effusion. Clear lungs."
    assert has_positive_mention(report, disease_map["pneumonia"]) == 0
    assert has_positive_mention(report, disease_map["pleural_effusion"]) == 0
    assert has_positive_mention(report, disease_map["pneumothorax"]) == 0


def test_positive_radiology_report_labeled_positive():
    report = "Right lower lobe consolidation consistent with pneumonia. No pneumothorax."
    assert has_positive_mention(report, disease_map["pneumonia"]) == 1
    assert has_positive_mention(report, disease_map["pneumothorax"]) == 0


def test_split_by_patient_prevents_uid_leakage(tmp_path):
    df = pd.DataFrame({
        "uid": [1, 1, 2, 2, 3, 4, 5, 6, 7, 8],
        "filename": [f"img_{i}.png" for i in range(10)],
        "pneumonia": [0, 0, 1, 1, 0, 1, 0, 0, 1, 0],
    })
    in_csv = tmp_path / "cnn.csv"
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    df.to_csv(in_csv, index=False)

    train_df, val_df = split_by_patient(str(in_csv), str(train_csv), str(val_csv))
    assert set(train_df["uid"]).isdisjoint(set(val_df["uid"]))
    assert len(train_df) + len(val_df) == len(df)
