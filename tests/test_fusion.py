import pytest
from fusion import build_multimodal_representation, fuse_multimodal_findings


def test_fusion_handles_missing_xray_and_missing_notes():
    risk_res = {"risk": "Low", "risk_confidence": {"Low": 0.85, "Medium": 0.10, "High": 0.05}}
    fused = fuse_multimodal_findings(risk_res, xray_result=None, nlp_result=None)

    assert fused["fused_triage_level"] == "Low"
    assert fused["available_modalities"] == ["tabular_risk"]
    assert fused["missing_modalities"] == ["chest_xray", "clinical_nlp"]
    assert fused["original_outputs"]["tabular_risk"]["risk"] == "Low"
    assert len(fused["contributions"]) == 3


def test_fusion_escalates_on_critical_xray_and_preserves_originals():
    risk_res = {"risk": "Medium", "risk_confidence": {"Low": 0.15, "Medium": 0.70, "High": 0.15}}
    xray_res = {
        "status": "Supported finding detected",
        "detected_diseases": ["Pneumothorax"],
        "disease_confidence": {"Pneumothorax": 0.78, "Pneumonia": 0.10, "Pleural Effusion": 0.05, "Atelectasis": 0.04},
        "threshold": 0.50,
    }
    fused = fuse_multimodal_findings(risk_res, xray_result=xray_res, nlp_result=None)

    assert fused["fused_triage_level"] == "High"
    assert fused["original_outputs"]["tabular_risk"]["risk"] == "Medium"
    assert fused["original_outputs"]["chest_xray"]["detected_diseases"] == ["Pneumothorax"]


def test_fusion_detects_concordance_and_discordance():
    risk_res = {"risk": "Low", "risk_confidence": {"Low": 0.80, "Medium": 0.15, "High": 0.05}}
    xray_res = {
        "status": "Supported finding detected",
        "detected_diseases": ["Pneumonia"],
        "disease_confidence": {"Pneumonia": 0.62, "Pleural Effusion": 0.10, "Pneumothorax": 0.05, "Atelectasis": 0.05},
        "threshold": 0.50,
    }
    nlp_concordant = {
        "Diseases": ["Pneumonia"],
        "Symptoms": ["cough"],
        "Severity": ["severe"],
        "Negated_Diseases": [],
        "Negated_Symptoms": [],
        "Uncertain_Findings": [],
        "Historical_Findings": [],
        "Family_History": [],
        "Entities": [{"entity": "Pneumonia"}],
    }
    fused_conc = fuse_multimodal_findings(risk_res, xray_res, nlp_concordant)
    assert fused_conc["fused_triage_level"] == "High"
    assert any("Concordant positive finding" in note for note in fused_conc["concordance"])

    nlp_discordant = {
        "Diseases": [],
        "Symptoms": [],
        "Severity": [],
        "Negated_Diseases": ["Pneumonia"],
        "Negated_Symptoms": [],
        "Uncertain_Findings": ["Pleural Effusion"],
        "Historical_Findings": [],
        "Family_History": [],
        "Entities": [{"entity": "Pneumonia"}],
    }
    fused_disc = fuse_multimodal_findings(risk_res, xray_res, nlp_discordant)
    assert any("Discordant finding" in note for note in fused_disc["concordance"])
    assert any("Uncertain clinical note" in note for note in fused_disc["concordance"])


def test_build_multimodal_representation_requires_risk_result():
    with pytest.raises(ValueError, match="risk_result"):
        build_multimodal_representation(None)
