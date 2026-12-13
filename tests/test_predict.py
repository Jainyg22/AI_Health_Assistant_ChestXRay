import os
import cv2
import numpy as np
import pytest
import predict
from predict import (
    DISEASE_LABELS,
    calculate_bmi,
    encode_tri_state,
    generate_gradcam,
    predict_patient,
    predict_risk,
    predict_xray,
    resolve_symptom_flags,
    validate_patient_inputs,
)

SAMPLE_PATIENT_21 = [
    60, 1, 28.5, 101.2, 105, 24, 89, 150, 90, 190, 11.5,
    1, 1, 1, 0, 0, 1, 1, 0, 1, 1
]
SAMPLE_IMAGE = "data/images/images_normalized/1000_IM-0003-2001.dcm.png"


def test_predict_risk_valid_21_features():
    res = predict_risk(SAMPLE_PATIENT_21)
    assert res["risk"] in ["Low", "Medium", "High"]
    assert isinstance(res["risk_confidence"], dict)
    assert abs(sum(res["risk_confidence"].values()) - 1.0) < 0.02


def test_predict_risk_rejects_wrong_feature_count():
    with pytest.raises(ValueError, match="Expected 21 patient features"):
        predict_risk([45, 1, 24.5])


def test_predict_xray_invalid_path():
    with pytest.raises(ValueError, match="Unable to read image"):
        predict_xray("nonexistent_xray_file.png")


def test_predict_xray_and_gradcam_valid_image():
    if not os.path.exists(SAMPLE_IMAGE):
        pytest.skip("Sample X-ray image not present in workspace")

    xray_res = predict_xray(SAMPLE_IMAGE)
    assert len(xray_res["detected_diseases"]) >= 1
    for disease, prob in xray_res["disease_confidence"].items():
        assert disease in DISEASE_LABELS
        assert 0.0 <= prob <= 1.0

    gradcam_res = generate_gradcam(SAMPLE_IMAGE)
    assert gradcam_res["target_disease"] in DISEASE_LABELS
    assert 0.0 <= gradcam_res["target_confidence"] <= 1.0
    assert gradcam_res["overlay_image"].ndim == 3
    assert gradcam_res["overlay_image"].shape[2] == 3


def test_predict_patient_without_image():
    res = predict_patient(SAMPLE_PATIENT_21, image_path=None)
    assert "risk" in res
    assert "detected_diseases" not in res


def test_calculate_bmi_valid_and_invalid():
    assert calculate_bmi(170.0, 70.0) == 24.2
    with pytest.raises(ValueError):
        calculate_bmi(0, 70.0)
    with pytest.raises(ValueError):
        calculate_bmi(170.0, -5.0)


def test_encode_tri_state_all_medical_history_options():
    assert encode_tri_state("Yes") == 1.0
    assert encode_tri_state("No") == 0.0
    assert np.isnan(encode_tri_state("Unknown"))
    with pytest.raises(ValueError):
        encode_tri_state("Maybe")


def test_validate_patient_inputs_physiological_ranges():
    assert validate_patient_inputs(45, 170.0, 70.0, 98.6, 80, 18, 98, 120, 80, 100, 13.5) == []
    errors = validate_patient_inputs(150, 170.0, 70.0, 98.6, 80, 18, 98, 110, 120, 100, 13.5)
    assert any("Age" in e for e in errors)
    assert any("Systolic BP must be greater than Diastolic BP" in e for e in errors)


def test_resolve_symptom_flags_does_not_override_explicit_inputs():
    explicit = {
        "fever": "No",
        "cough": "Yes",
        "chest pain": "From Notes (Auto)",
        "fatigue": "From Notes (Auto)",
        "breathlessness": "No",
    }
    nlp_symptoms = ["fever", "chest pain", "breathlessness"]
    resolved = resolve_symptom_flags(explicit, nlp_symptoms)
    assert resolved["fever"] == 0
    assert resolved["cough"] == 1
    assert resolved["chest pain"] == 1
    assert resolved["fatigue"] == 0
    assert resolved["breathlessness"] == 0


def test_predict_risk_with_tri_state_unknown_medical_history():
    bmi = calculate_bmi(170.0, 70.0)
    patient_unknown_history = [
        45, 1, bmi, 98.6, 80, 18, 98, 120, 80, 100, 13.5,
        encode_tri_state("Unknown"),
        encode_tri_state("No"),
        encode_tri_state("Yes"),
        encode_tri_state("Unknown"),
        encode_tri_state("No"),
        0, 1, 0, 0, 0,
    ]
    res = predict_risk(patient_unknown_history)
    assert res["risk"] in ["Low", "Medium", "High"]
    assert abs(sum(res["risk_confidence"].values()) - 1.0) < 0.02


def _make_dummy_xray(tmp_path, size=(160, 160)):
    img_path = tmp_path / "dummy_xray.png"
    img = np.full((size[0], size[1], 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)
    return str(img_path)


def test_predict_xray_all_below_threshold_never_claims_normal(tmp_path, monkeypatch):
    img_path = _make_dummy_xray(tmp_path)
    monkeypatch.setattr(
        predict.cnn_model,
        "predict",
        lambda *args, **kwargs: np.array([[0.12, 0.25, 0.08, 0.30]], dtype=np.float32),
    )
    res = predict_xray(img_path, threshold=0.50)
    assert res["status"] == "No supported finding detected"
    assert res["detected_diseases"] == []
    assert "Normal" not in res["detected_diseases"]
    assert set(res["disease_confidence"].keys()) == set(DISEASE_LABELS)


def test_predict_xray_one_disease_above_threshold(tmp_path, monkeypatch):
    img_path = _make_dummy_xray(tmp_path)
    monkeypatch.setattr(
        predict.cnn_model,
        "predict",
        lambda *args, **kwargs: np.array([[0.72, 0.20, 0.10, 0.15]], dtype=np.float32),
    )
    res = predict_xray(img_path, threshold=0.50)
    assert res["status"] == "Supported finding detected"
    assert res["detected_diseases"] == ["Pneumonia"]


def test_predict_xray_multiple_diseases_above_threshold_and_configurable(tmp_path, monkeypatch):
    img_path = _make_dummy_xray(tmp_path)
    monkeypatch.setattr(
        predict.cnn_model,
        "predict",
        lambda *args, **kwargs: np.array([[0.65, 0.80, 0.42, 0.10]], dtype=np.float32),
    )
    res_default = predict_xray(img_path, threshold=0.50)
    assert res_default["status"] == "Supported finding detected"
    assert set(res_default["detected_diseases"]) == {"Pneumonia", "Pleural Effusion"}

    res_lower = predict_xray(img_path, threshold=0.40)
    assert set(res_lower["detected_diseases"]) == {"Pneumonia", "Pleural Effusion", "Pneumothorax"}


def test_missing_model_files_raise_clear_error():
    with pytest.raises(FileNotFoundError, match="Chest X-Ray model"):
        predict.load_cnn_model("models/does_not_exist.keras")
    with pytest.raises(FileNotFoundError, match="risk model"):
        predict.load_risk_model("models/does_not_exist.pkl")
    with pytest.raises(FileNotFoundError, match="label encoder"):
        predict.load_risk_label_encoder("models/does_not_exist_enc.pkl")


def test_predict_xray_invalid_corrupted_and_small_image(tmp_path):
    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="unsupported or corrupted"):
        predict_xray(str(corrupt_file))

    tiny_img = _make_dummy_xray(tmp_path, size=(32, 32))
    with pytest.raises(ValueError, match="smaller than minimum required"):
        predict_xray(tiny_img)
