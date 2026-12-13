from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class StructuredHealthReport(BaseModel):
    """Structured JSON schema for AI and deterministic health assessment reports."""

    patient_summary: str
    model_findings: List[str] = Field(default_factory=list)
    nlp_findings: Dict[str, List[str]] = Field(default_factory=dict)
    risk_prediction: str
    confidence_values: Dict[str, float] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    general_follow_up: List[str] = Field(default_factory=list)
    educational_disclaimer: str


def build_structured_fallback_report(
    patient_info,
    risk_level,
    cnn_predictions,
    nlp_results,
    confidence=None,
):
    """Build a deterministic StructuredHealthReport strictly from supplied inputs."""
    diseases_list = list(cnn_predictions or [])
    conf_dict = {str(k): round(float(v), 3) for k, v in (confidence or {}).items()}
    nlp_dict = {
        "Diseases": list((nlp_results or {}).get("Diseases", [])),
        "Symptoms": list((nlp_results or {}).get("Symptoms", [])),
        "Severity": list((nlp_results or {}).get("Severity", [])),
        "Negated_Diseases": list((nlp_results or {}).get("Negated_Diseases", [])),
        "Negated_Symptoms": list((nlp_results or {}).get("Negated_Symptoms", [])),
        "Uncertain_Findings": list((nlp_results or {}).get("Uncertain_Findings", [])),
        "Historical_Findings": list((nlp_results or {}).get("Historical_Findings", [])),
        "Family_History": list((nlp_results or {}).get("Family_History", [])),
    }

    if isinstance(patient_info, dict):
        patient_summary = "; ".join(f"{k}: {v}" for k, v in patient_info.items())
    else:
        patient_summary = " ".join(str(patient_info).split())

    follow_up = []
    if risk_level == "High":
        follow_up.extend([
            "Prompt medical evaluation by a licensed clinician is advised.",
            "Monitor vital signs and oxygen saturation closely.",
        ])
    elif risk_level == "Medium":
        follow_up.extend([
            "Schedule a clinical review with a healthcare provider.",
            "Monitor symptoms and vitals for any progression.",
        ])
    else:
        follow_up.extend([
            "Continue routine preventive health check-ups.",
            "Consult a clinician if new or worsening symptoms develop.",
        ])

    if "Pneumonia" in diseases_list:
        follow_up.append("Chest X-ray score crossed threshold for Pneumonia; clinical correlation is advised.")
    if "Pleural Effusion" in diseases_list:
        follow_up.append("Chest X-ray score crossed threshold for Pleural Effusion; further clinical evaluation is advised.")
    if "Pneumothorax" in diseases_list:
        follow_up.append("Chest X-ray score crossed threshold for Pneumothorax; urgent clinical assessment is advised.")
    if "Atelectasis" in diseases_list:
        follow_up.append("Chest X-ray score crossed threshold for Atelectasis; follow-up imaging may be considered by a clinician.")

    limitations = [
        "Chest X-ray model evaluates only 4 trained conditions (Pneumonia, Pleural Effusion, Pneumothorax, Atelectasis).",
        "Model probability scores reflect relative model confidence, not clinical certainty.",
        "This automated summary is not a validated medical diagnosis.",
    ]

    return StructuredHealthReport(
        patient_summary=patient_summary,
        model_findings=diseases_list,
        nlp_findings=nlp_dict,
        risk_prediction=str(risk_level),
        confidence_values=conf_dict,
        limitations=limitations,
        general_follow_up=follow_up,
        educational_disclaimer=(
            "This report is generated for educational and demonstration purposes only "
            "and is not a medical diagnosis or substitute for professional medical care."
        ),
    )


def format_structured_report_text(structured: StructuredHealthReport) -> str:
    """Format a StructuredHealthReport into a readable text report."""
    lines = [
        "=" * 60,
        "AI POWERED PATIENT HEALTH REPORT",
        "=" * 60,
        f"\nGenerated On : {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        "\nPATIENT SUMMARY",
        "-" * 60,
        structured.patient_summary,
        "\nOVERALL RISK PREDICTION",
        "-" * 60,
        structured.risk_prediction,
        "\nCHEST X-RAY MODEL FINDINGS",
        "-" * 60,
    ]

    if not structured.model_findings:
        lines.append(
            "No supported finding detected among the 4 trained conditions "
            "(Pneumonia, Pleural Effusion, Pneumothorax, Atelectasis). "
            "This does not confirm the X-ray is medically normal."
        )
    else:
        for disease in structured.model_findings:
            conf = structured.confidence_values.get(disease)
            if conf is not None:
                lines.append(f"• {disease} (Model score: {conf * 100:.1f}%)")
            else:
                lines.append(f"• {disease}")

    lines.extend(["\nCLINICAL NOTES (NLP) FINDINGS", "-" * 60])
    for key, label in [
        ("Diseases", "Active Diseases"),
        ("Symptoms", "Active Symptoms"),
        ("Severity", "Severity"),
        ("Negated_Diseases", "Ruled-Out Diseases"),
        ("Negated_Symptoms", "Denied / Absent Symptoms"),
        ("Uncertain_Findings", "Uncertain Findings"),
        ("Historical_Findings", "Historical Findings"),
        ("Family_History", "Family History"),
    ]:
        vals = structured.nlp_findings.get(key, [])
        if vals:
            lines.append(f"{label}: {', '.join(vals)}")

    lines.extend(["\nLIMITATIONS", "-" * 60])
    for lim in structured.limitations:
        lines.append(f"• {lim}")

    lines.extend(["\nGENERAL FOLLOW-UP INFORMATION", "-" * 60])
    for item in structured.general_follow_up:
        lines.append(f"• {item}")

    lines.extend([
        "\nEDUCATIONAL DISCLAIMER",
        "-" * 60,
        structured.educational_disclaimer,
        "=" * 60,
    ])
    return "\n".join(lines)


def generate_report(patient_info, risk_level, cnn_predictions, nlp_results, confidence=None):
    """Build a deterministic text medical report from model predictions and NLP findings."""
    structured = build_structured_fallback_report(
        patient_info=patient_info,
        risk_level=risk_level,
        cnn_predictions=cnn_predictions,
        nlp_results=nlp_results,
        confidence=confidence,
    )
    return format_structured_report_text(structured)
