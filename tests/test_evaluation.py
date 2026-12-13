import numpy as np
import pandas as pd
from training.evaluate_models import check_patient_leakage, compute_ece


def test_compute_ece_perfect_and_imperfect_calibration():
    y_true = np.array([0, 0, 1, 1])
    y_prob_perfect = np.array([0.0, 0.0, 1.0, 1.0])
    assert compute_ece(y_true, y_prob_perfect) == 0.0

    y_prob_overconfident = np.array([0.9, 0.9, 0.9, 0.9])
    assert abs(compute_ece(y_true, y_prob_overconfident) - 0.4) < 1e-6


def test_check_patient_leakage_detects_overlap(tmp_path):
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    pd.DataFrame({"uid": [1, 2, 3]}).to_csv(train_csv, index=False)
    pd.DataFrame({"uid": [3, 4, 5]}).to_csv(val_csv, index=False)

    leak = check_patient_leakage(str(train_csv), str(val_csv))
    assert leak["leaked_uid_count"] == 1
    assert leak["train_rows"] == 3
    assert leak["val_rows"] == 3
