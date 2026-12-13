import os
import matplotlib.pyplot as plt
import numpy as np
import pytest

from explainability import (
    explain_risk_prediction,
    explain_xray_all_conditions,
    generate_shap_summary,
)
from predict import DISEASE_LABELS

SAMPLE_PATIENT = [
    65, 1, 28.5, 101.5, 108, 26, 88, 155, 94, 195, 11.2,
    1.0, 1.0, 1.0, 0.0, 0.0, 1, 1, 0, 1, 1
]
SAMPLE_IMAGE = "data/images/images_normalized/1000_IM-0003-2001.dcm.png"


def test_explain_risk_prediction_multiclass_and_nan():
    res = explain_risk_prediction(SAMPLE_PATIENT, top_k=8)
    assert res["predicted_class"] in ["Low", "Medium", "High"]
    assert set(res["all_class_shap"].keys()) == {"Low", "Medium", "High"}
    assert len(res["contributions"]) == 21
    assert set(res["contributions"]["direction"]).issubset({"Pushes higher", "Pushes lower"})
    plt.close(res["figure"])

    patient_with_nan = list(SAMPLE_PATIENT)
    patient_with_nan[11] = np.nan
    res_nan = explain_risk_prediction(patient_with_nan)
    assert "Unknown (NaN)" in res_nan["contributions"]["value"].values
    plt.close(res_nan["figure"])


def test_explain_risk_prediction_invalid_length():
    with pytest.raises(ValueError, match="Expected 21 patient features"):
        explain_risk_prediction([45, 1, 24.5])


def test_generate_shap_summary():
    res = generate_shap_summary(max_samples=50, top_k=10)
    assert res["samples_used"] == 50
    table = res["importance_table"]
    assert len(table) == 21
    assert {"feature", "High", "Low", "Medium", "overall_importance"}.issubset(table.columns)
    plt.close(res["figure"])


def test_explain_xray_all_conditions():
    if not os.path.exists(SAMPLE_IMAGE):
        pytest.skip("Sample X-ray image not present in workspace")

    res = explain_xray_all_conditions(SAMPLE_IMAGE)
    orig = res["original_image"]
    assert orig.ndim == 3 and orig.shape[2] == 3
    assert set(res["gradcam_by_disease"].keys()) == set(DISEASE_LABELS)
    for disease in DISEASE_LABELS:
        cam = res["gradcam_by_disease"][disease]
        assert cam["target_disease"] == disease
        assert cam["overlay_image"].shape == orig.shape
