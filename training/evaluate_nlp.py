import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from nlp import analyze_report, analyze_report_baseline


def _compute_prf(gold_set, pred_set):
    tp = len(gold_set.intersection(pred_set))
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def evaluate_nlp_systems(
    dataset_path="data/nlp_eval_dataset.json",
    output_path="evaluation_results/nlp_evaluation.json",
):
    """Evaluate baseline vs improved clinical NLP on a synthetic labelled dataset."""
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    # 1. Active & Negated current patient findings (shared schema)
    gold_active_neg = set()
    base_active_neg = set()
    impr_active_neg = set()

    # 2. Full structured entity tuple: (note_id, entity, entity_type, status, temporality, experiencer)
    gold_structured = set()
    base_structured = set()
    impr_structured = set()

    for item in dataset:
        nid = item["id"]
        note = item["note"]

        for ent in item["entities"]:
            gold_structured.add((
                nid,
                ent["entity"],
                ent["entity_type"],
                ent["status"],
                ent["temporality"],
                ent["experiencer"],
            ))
            if ent["experiencer"] == "patient" and ent["temporality"] == "current":
                if ent["status"] == "present":
                    gold_active_neg.add((nid, f"present_{ent['entity_type']}", ent["entity"]))
                elif ent["status"] == "absent":
                    gold_active_neg.add((nid, f"absent_{ent['entity_type']}", ent["entity"]))

        base_res = analyze_report_baseline(note)
        for d in base_res["Diseases"]:
            base_active_neg.add((nid, "present_Disease", d))
            base_structured.add((nid, d, "Disease", "present", "current", "patient"))
        for d in base_res["Negated_Diseases"]:
            base_active_neg.add((nid, "absent_Disease", d))
            base_structured.add((nid, d, "Disease", "absent", "current", "patient"))
        for s in base_res["Symptoms"]:
            base_active_neg.add((nid, "present_Symptom", s))
            base_structured.add((nid, s, "Symptom", "present", "current", "patient"))
        for s in base_res["Negated_Symptoms"]:
            base_active_neg.add((nid, "absent_Symptom", s))
            base_structured.add((nid, s, "Symptom", "absent", "current", "patient"))

        impr_res = analyze_report(note)
        for d in impr_res["Diseases"]:
            impr_active_neg.add((nid, "present_Disease", d))
        for d in impr_res["Negated_Diseases"]:
            impr_active_neg.add((nid, "absent_Disease", d))
        for s in impr_res["Symptoms"]:
            impr_active_neg.add((nid, "present_Symptom", s))
        for s in impr_res["Negated_Symptoms"]:
            impr_active_neg.add((nid, "absent_Symptom", s))

        for ent in impr_res["Entities"]:
            impr_structured.add((
                nid,
                ent["entity"],
                ent["entity_type"],
                ent["status"],
                ent["temporality"],
                ent["experiencer"],
            ))

    results = {
        "dataset_path": dataset_path,
        "num_notes": len(dataset),
        "num_gold_structured_entities": len(gold_structured),
        "active_and_negated_findings": {
            "baseline": _compute_prf(gold_active_neg, base_active_neg),
            "improved": _compute_prf(gold_active_neg, impr_active_neg),
        },
        "full_structured_extraction": {
            "baseline": _compute_prf(gold_structured, base_structured),
            "improved": _compute_prf(gold_structured, impr_structured),
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    return results


if __name__ == "__main__":
    res = evaluate_nlp_systems()
    print(json.dumps(res, indent=4))
