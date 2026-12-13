import concurrent.futures
import json
import logging
import pytest

import crew_agent
from report_generator import StructuredHealthReport, generate_report


def test_rule_based_report_includes_negated_findings():
    patient = {"Name": "Jane Doe", "Age": 52, "Gender": "Female"}
    nlp_res = {
        "Diseases": ["Pleural Effusion"],
        "Symptoms": ["breathlessness"],
        "Severity": ["moderate"],
        "Negated_Diseases": ["Pneumonia"],
        "Negated_Symptoms": ["fever"],
    }
    report = generate_report(patient, "High", ["Pleural Effusion"], nlp_res)
    assert "AI POWERED PATIENT HEALTH REPORT" in report
    assert "Pleural Effusion" in report
    assert "Ruled-Out Diseases: Pneumonia" in report
    assert "Denied / Absent Symptoms: fever" in report


def test_crew_agent_raises_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        crew_agent.generate_ai_report(
            patient="Name: Test",
            diseases=["Pneumonia"],
            confidence={"Pneumonia": 0.72},
            risk="High",
            symptoms="cough",
            severity="moderate",
        )


def test_validated_report_accepts_valid_mocked_gemini_json(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    valid_payload = {
        "patient_summary": "Age: 55 | Gender: Male",
        "model_findings": ["Pneumonia"],
        "nlp_findings": {"Symptoms": ["cough"]},
        "risk_prediction": "High",
        "confidence_values": {"Pneumonia": 0.72},
        "limitations": ["Evaluates 4 trained conditions only."],
        "general_follow_up": ["Consult a clinician for evaluation."],
        "educational_disclaimer": "For educational use only; not a medical diagnosis.",
    }
    monkeypatch.setattr(
        crew_agent,
        "_run_crewai_call",
        lambda *args, **kwargs: f"```json\n{json.dumps(valid_payload)}\n```",
    )

    res = crew_agent.generate_validated_report(
        patient="Age: 55 | Gender: Male",
        diseases=["Pneumonia"],
        confidence={"Pneumonia": 0.72},
        risk="High",
        symptoms="cough",
        severity="moderate",
    )
    assert res["used_fallback"] is False
    assert res["validation_passed"] is True
    StructuredHealthReport(**res["structured_report"])


def test_validated_report_rejects_hallucinated_disease_and_falls_back(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    hallucinated_payload = {
        "patient_summary": "Age: 55",
        "model_findings": ["Tuberculosis"],  # Not in supplied diseases!
        "nlp_findings": {},
        "risk_prediction": "High",
        "confidence_values": {"Pneumonia": 0.72},
        "limitations": ["Evaluates 4 conditions."],
        "general_follow_up": ["See a doctor."],
        "educational_disclaimer": "Educational only; not a medical diagnosis.",
    }
    monkeypatch.setattr(
        crew_agent,
        "_run_crewai_call",
        lambda *args, **kwargs: json.dumps(hallucinated_payload),
    )

    res = crew_agent.generate_validated_report(
        patient="Age: 55",
        diseases=["Pneumonia"],
        confidence={"Pneumonia": 0.72},
        risk="High",
        symptoms="cough",
        severity="moderate",
    )
    assert res["used_fallback"] is True
    assert res["validation_passed"] is False
    assert any("Invented" in err for err in res["validation_errors"])
    assert res["structured_report"]["model_findings"] == ["Pneumonia"]


def test_validated_report_timeout_logs_without_pii_and_falls_back(monkeypatch, caplog):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def raise_timeout(*args, **kwargs):
        raise concurrent.futures.TimeoutError()

    monkeypatch.setattr(crew_agent, "_run_crewai_call", raise_timeout)

    with caplog.at_level(logging.WARNING):
        res = crew_agent.generate_validated_report(
            patient="Name: SecretPatientXYZ | Age: 55",
            diseases=["Pneumonia"],
            confidence={"Pneumonia": 0.72},
            risk="High",
            symptoms="cough",
            severity="moderate",
        )

    assert res["used_fallback"] is True
    assert "timed out" in res["fallback_reason"].lower()
    assert "SecretPatientXYZ" not in caplog.text
