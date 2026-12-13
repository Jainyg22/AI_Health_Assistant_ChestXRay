from nlp import (
    analyze_report,
    analyze_report_baseline,
    clean_text,
    is_negated_in_sentence,
)
from training.evaluate_nlp import evaluate_nlp_systems


def test_clean_text_normalizes_synonyms():
    cleaned = clean_text("Patient has severe DYSPNEA and pyrexia!")
    assert "breathlessness" in cleaned
    assert "fever" in cleaned


def test_negation_scope_detection():
    sentence = "denies fever or chest pain, but presents with cough"
    assert is_negated_in_sentence("fever", sentence) is True
    assert is_negated_in_sentence("chest pain", sentence) is True
    assert is_negated_in_sentence("cough", sentence) is False


def test_analyze_report_extracts_positive_and_negated_findings():
    notes = (
        "Patient presents with severe dyspnea and productive cough. "
        "Denies fever or chest pain. "
        "Chest X-ray shows moderate pleural effusion without evidence of pneumonia."
    )
    res = analyze_report(notes)
    assert "Pleural Effusion" in res["Diseases"]
    assert "Pneumonia" in res["Negated_Diseases"]
    assert "Pneumonia" not in res["Diseases"]
    assert "breathlessness" in res["Symptoms"]
    assert "cough" in res["Symptoms"]
    assert "fever" in res["Negated_Symptoms"]
    assert "chest pain" in res["Negated_Symptoms"]
    assert "moderate" in res["Severity"]
    assert "severe" in res["Severity"]


def test_analyze_report_empty_input():
    res = analyze_report("")
    assert res == {
        "Diseases": [],
        "Symptoms": [],
        "Severity": [],
        "Negated_Diseases": [],
        "Negated_Symptoms": [],
        "Uncertain_Findings": [],
        "Historical_Findings": [],
        "Family_History": [],
        "Entities": [],
    }


def test_structured_nlp_required_seven_examples():
    # 1. Patient has pneumonia.
    r1 = analyze_report("Patient has pneumonia.")
    assert r1["Entities"][0]["entity"] == "Pneumonia"
    assert r1["Entities"][0]["status"] == "present"
    assert r1["Entities"][0]["temporality"] == "current"
    assert r1["Entities"][0]["experiencer"] == "patient"

    # 2. Patient has no pneumonia.
    r2 = analyze_report("Patient has no pneumonia.")
    assert r2["Entities"][0]["status"] == "absent"
    assert "Pneumonia" in r2["Negated_Diseases"]

    # 3. Patient had pneumonia last year.
    r3 = analyze_report("Patient had pneumonia last year.")
    assert r3["Entities"][0]["status"] == "present"
    assert r3["Entities"][0]["temporality"] == "historical"
    assert r3["Diseases"] == []

    # 4. Possible pneumonia.
    r4 = analyze_report("Possible pneumonia.")
    assert r4["Entities"][0]["status"] == "uncertain"
    assert r4["Diseases"] == []

    # 5. Family history of pneumonia.
    r5 = analyze_report("Family history of pneumonia.")
    assert r5["Entities"][0]["experiencer"] == "family"
    assert r5["Diseases"] == []

    # 6. Patient denies fever but reports cough.
    r6 = analyze_report("Patient denies fever but reports cough.")
    assert "fever" in r6["Negated_Symptoms"]
    assert "cough" in r6["Symptoms"]

    # 7. No evidence of effusion.
    r7 = analyze_report("No evidence of effusion.")
    assert "Pleural Effusion" in r7["Negated_Diseases"]
    assert r7["Entities"][0]["status"] == "absent"


def test_baseline_preserved_and_evaluation_runs(tmp_path):
    base = analyze_report_baseline("Patient denies fever but reports cough.")
    assert "cough" in base["Symptoms"]
    assert "fever" in base["Negated_Symptoms"]

    eval_out = tmp_path / "nlp_eval.json"
    metrics = evaluate_nlp_systems(output_path=str(eval_out))
    assert metrics["num_notes"] == 12
    assert (
        metrics["full_structured_extraction"]["improved"]["f1_score"]
        > metrics["full_structured_extraction"]["baseline"]["f1_score"]
    )
