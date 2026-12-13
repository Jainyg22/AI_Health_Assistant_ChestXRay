"""Multimodal late-fusion module combining XGBoost risk, Chest X-Ray CNN, and Clinical NLP outputs.

Note on trainable meta-classification:
    This repository's tabular vitals dataset (data/patient_dataset.csv) and Chest X-Ray
    dataset (data/cnn_dataset.csv) do not share patient IDs, so no patient-aligned
    multimodal ground-truth dataset is available to train or evaluate a meta-classifier.
    This module therefore implements a transparent, auditable rule-based fusion baseline
    and documents the leakage-safe protocol required if a patient-aligned dataset
    (e.g., MIMIC-IV + MIMIC-CXR) is introduced later.
"""

RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}
ORDER_TO_RISK = {0: "Low", 1: "Medium", 2: "High"}
SEVERE_DESCRIPTORS = {"severe", "extensive", "marked", "large"}


def build_multimodal_representation(risk_result, xray_result=None, nlp_result=None):
    """Build a consistent structured representation from the three independent model outputs."""
    if not risk_result or "risk" not in risk_result:
        raise ValueError("risk_result with a valid 'risk' key is required for multimodal fusion.")

    available = ["tabular_risk"]
    missing = []

    xray_status = (xray_result or {}).get("status", "Not Uploaded")
    has_xray = (
        xray_result is not None
        and xray_status in {"Supported finding detected", "No supported finding detected"}
    )
    if has_xray:
        available.append("chest_xray")
    else:
        missing.append("chest_xray")

    has_nlp = bool(
        nlp_result
        and any(
            nlp_result.get(k)
            for k in (
                "Diseases",
                "Symptoms",
                "Severity",
                "Negated_Diseases",
                "Negated_Symptoms",
                "Uncertain_Findings",
                "Historical_Findings",
                "Family_History",
                "Entities",
            )
        )
    )
    if has_nlp:
        available.append("clinical_nlp")
    else:
        missing.append("clinical_nlp")

    return {
        "available_modalities": available,
        "missing_modalities": missing,
        "tabular_risk": {
            "risk": risk_result["risk"],
            "risk_confidence": dict(risk_result.get("risk_confidence", {})),
        },
        "chest_xray": {
            "available": has_xray,
            "status": xray_status,
            "detected_diseases": list((xray_result or {}).get("detected_diseases", [])),
            "disease_confidence": dict((xray_result or {}).get("disease_confidence", {})),
            "threshold": (xray_result or {}).get("threshold"),
        },
        "clinical_nlp": {
            "available": has_nlp,
            "active_diseases": list((nlp_result or {}).get("Diseases", [])),
            "active_symptoms": list((nlp_result or {}).get("Symptoms", [])),
            "severity": list((nlp_result or {}).get("Severity", [])),
            "negated_diseases": list((nlp_result or {}).get("Negated_Diseases", [])),
            "negated_symptoms": list((nlp_result or {}).get("Negated_Symptoms", [])),
            "uncertain_findings": list((nlp_result or {}).get("Uncertain_Findings", [])),
            "historical_findings": list((nlp_result or {}).get("Historical_Findings", [])),
            "family_history": list((nlp_result or {}).get("Family_History", [])),
        },
    }


def fuse_multimodal_findings(risk_result, xray_result=None, nlp_result=None):
    """Fuse tabular risk, X-ray findings, and clinical NLP using transparent escalation & concordance rules."""
    rep = build_multimodal_representation(risk_result, xray_result, nlp_result)
    base_risk = rep["tabular_risk"]["risk"]
    if base_risk not in RISK_ORDER:
        raise ValueError(f"Unsupported risk level '{base_risk}'. Expected Low, Medium, or High.")

    tier = RISK_ORDER[base_risk]
    contributions = [
        {
            "modality": "Tabular Vitals & History (XGBoost)",
            "status": "Available",
            "signal": f"Baseline risk = {base_risk}",
            "impact": f"Sets initial triage tier to {base_risk}.",
        }
    ]
    concordance = []

    # 1. Chest X-Ray contribution (never averaged with tabular probabilities)
    xray = rep["chest_xray"]
    if not xray["available"]:
        contributions.append({
            "modality": "Chest X-Ray (MobileNetV2)",
            "status": f"Unavailable ({xray['status']})",
            "signal": "No usable X-ray prediction",
            "impact": "No imaging adjustment applied.",
        })
    elif xray["detected_diseases"]:
        detected = xray["detected_diseases"]
        high_conf_critical = any(
            d == "Pneumothorax" or xray["disease_confidence"].get(d, 0.0) >= 0.70
            for d in detected
        )
        if high_conf_critical and tier < RISK_ORDER["High"]:
            tier = min(tier + 1, RISK_ORDER["High"])
            impact = f"Escalated triage tier to {ORDER_TO_RISK[tier]} due to flagged {', '.join(detected)}."
        elif tier == RISK_ORDER["Low"]:
            tier = RISK_ORDER["Medium"]
            impact = f"Escalated triage tier from Low to Medium due to supported X-ray finding(s): {', '.join(detected)}."
        else:
            impact = f"Supports existing {ORDER_TO_RISK[tier]} triage tier ({', '.join(detected)})."

        contributions.append({
            "modality": "Chest X-Ray (MobileNetV2)",
            "status": "Available",
            "signal": f"Detected: {', '.join(detected)}",
            "impact": impact,
        })
    else:
        contributions.append({
            "modality": "Chest X-Ray (MobileNetV2)",
            "status": "Available",
            "signal": "No supported finding above threshold",
            "impact": "Does not rule out disease; baseline tier preserved.",
        })

    # 2. Clinical NLP contribution (scoped to current patient findings)
    nlp = rep["clinical_nlp"]
    if not nlp["available"]:
        contributions.append({
            "modality": "Clinical Notes (NLP)",
            "status": "Unavailable (No notes provided)",
            "signal": "No clinical text findings",
            "impact": "No NLP adjustment applied.",
        })
    else:
        active_dis = nlp["active_diseases"]
        sev_lower = {s.lower() for s in nlp["severity"]}
        has_severe = bool(sev_lower.intersection(SEVERE_DESCRIPTORS))

        if active_dis and has_severe and tier < RISK_ORDER["High"]:
            tier = RISK_ORDER["High"]
            nlp_impact = f"Escalated to High due to active disease(s) ({', '.join(active_dis)}) with severe descriptor."
        elif (active_dis or has_severe) and tier == RISK_ORDER["Low"]:
            tier = RISK_ORDER["Medium"]
            nlp_impact = "Escalated from Low to Medium due to active clinical note findings."
        else:
            nlp_impact = "Recorded clinical context without further tier escalation."

        signal_parts = []
        if active_dis:
            signal_parts.append(f"Active diseases: {', '.join(active_dis)}")
        if nlp["active_symptoms"]:
            signal_parts.append(f"Symptoms: {', '.join(nlp['active_symptoms'])}")
        if nlp["uncertain_findings"]:
            signal_parts.append(f"Uncertain: {', '.join(nlp['uncertain_findings'])}")
        if not signal_parts:
            signal_parts.append("Negated/historical/family findings only")

        contributions.append({
            "modality": "Clinical Notes (NLP)",
            "status": "Available",
            "signal": "; ".join(signal_parts),
            "impact": nlp_impact,
        })

    # 3. Cross-modal concordance / discordance checks
    if xray["available"] and nlp["available"]:
        xray_set = set(xray["detected_diseases"])
        nlp_pos_set = set(nlp["active_diseases"])
        nlp_neg_set = set(nlp["negated_diseases"])

        agreed = sorted(xray_set.intersection(nlp_pos_set))
        if agreed:
            concordance.append(
                f"Concordant positive finding across X-Ray and Clinical Notes: {', '.join(agreed)}."
            )

        discordant = sorted(xray_set.intersection(nlp_neg_set))
        if discordant:
            concordance.append(
                f"Discordant finding: X-Ray flagged {', '.join(discordant)}, but Clinical Notes negate it. Manual clinician review recommended."
            )

        if nlp["uncertain_findings"]:
            concordance.append(
                f"Uncertain clinical note mention(s) requiring follow-up: {', '.join(nlp['uncertain_findings'])}."
            )

    return {
        "fused_triage_level": ORDER_TO_RISK[tier],
        "fusion_method": "rule_based_escalation_v1",
        "available_modalities": rep["available_modalities"],
        "missing_modalities": rep["missing_modalities"],
        "contributions": contributions,
        "concordance": concordance,
        "original_outputs": {
            "tabular_risk": rep["tabular_risk"],
            "chest_xray": rep["chest_xray"],
            "clinical_nlp": rep["clinical_nlp"],
        },
        "meta_classifier_status": (
            "Not trained: no patient-aligned multimodal labelled dataset is available in this repository. "
            "Training a meta-classifier requires patient-aligned data (e.g., MIMIC-IV + MIMIC-CXR) "
            "with out-of-fold base predictions and patient-grouped splits (GroupKFold/GroupShuffleSplit)."
        ),
        "disclaimer": (
            "This multimodal triage summary combines independent model signals for decision-support "
            "demonstration only and is not a validated clinical diagnosis."
        ),
    }
