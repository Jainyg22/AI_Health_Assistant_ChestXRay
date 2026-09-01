from datetime import datetime

def generate_report(patient_info, risk_level, cnn_predictions, nlp_results):
    """Build a structured text medical report from model predictions and NLP findings."""
    report = []
    report.append("=" * 60)
    report.append("AI POWERED PATIENT HEALTH REPORT")
    report.append("=" * 60)
    report.append(f"\nGenerated On : {datetime.now().strftime('%d-%m-%Y %H:%M')}")

    # Patient demographics & vitals summary
    report.append("\nPATIENT INFORMATION")
    report.append("-" * 60)
    for key, value in patient_info.items():
        report.append(f"{key:<20}: {value}")

    # Patient risk assessment
    report.append("\nOVERALL RISK")
    report.append("-" * 60)
    report.append(risk_level)

    # X-ray image analysis findings
    report.append("\nCHEST X-RAY FINDINGS")
    report.append("-" * 60)
    if not cnn_predictions:
        report.append("No significant disease detected.")
    else:
        for disease in cnn_predictions:
            report.append(f"• {disease}")

    # Doctor clinical notes NLP results
    report.append("\nDOCTOR NOTES ANALYSIS")
    report.append("-" * 60)
    diseases = nlp_results.get("Diseases", [])
    symptoms = nlp_results.get("Symptoms", [])
    severity = nlp_results.get("Severity", [])

    report.append("\nDetected Diseases:")
    if diseases:
        for d in diseases:
            report.append(f"• {d}")
    else:
        report.append("None")

    report.append("\nSymptoms:")
    if symptoms:
        for s in symptoms:
            report.append(f"• {s}")
    else:
        report.append("None")

    report.append("\nSeverity:")
    if severity:
        for s in severity:
            report.append(f"• {s}")
    else:
        report.append("Not Mentioned")

    # Generate clinical recommendations based on risk & findings
    report.append("\nRECOMMENDATIONS")
    report.append("-" * 60)
    recommendations = []

    if risk_level == "High":
        recommendations.extend([
            "Immediate medical consultation is recommended.",
            "Monitor oxygen saturation regularly.",
            "Do not delay treatment if symptoms worsen."
        ])
    elif risk_level == "Medium":
        recommendations.extend([
            "Consult your physician.",
            "Follow prescribed medications.",
            "Monitor symptoms for changes."
        ])
    else:
        recommendations.extend([
            "Maintain a healthy lifestyle.",
            "Continue regular health check-ups."
        ])

    if "Pneumonia" in cnn_predictions:
        recommendations.append("Chest X-ray suggests Pneumonia. Clinical correlation is advised.")
    if "Pleural Effusion" in cnn_predictions:
        recommendations.append("Pleural Effusion detected. Consider further evaluation.")
    if "Pneumothorax" in cnn_predictions:
        recommendations.append("Possible Pneumothorax detected. Urgent evaluation is advised.")
    if "Atelectasis" in cnn_predictions:
        recommendations.append("Atelectasis detected. Follow-up imaging may be required.")

    for rec in recommendations:
        report.append(f"• {rec}")

    report.append("\nDISCLAIMER")
    report.append("-" * 60)
    report.append(
        "This AI-generated report is for educational purposes only and "
        "should not replace professional medical advice."
    )
    report.append("=" * 60)

    return "\n".join(report)

if __name__ == "__main__":
    patient = {"Name": "John Doe", "Age": 54, "Gender": "Male"}
    risk = "High"
    cnn = ["Pneumonia", "Pleural Effusion"]
    nlp = {
        "Diseases": ["Pneumonia", "Pleural Effusion"],
        "Symptoms": ["effusion", "opacity", "infiltrate"],
        "Severity": ["Moderate"]
    }
    print(generate_report(patient, risk, cnn, nlp))