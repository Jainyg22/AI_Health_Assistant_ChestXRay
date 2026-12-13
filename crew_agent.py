import concurrent.futures
import json
import logging
import os
import re
from dotenv import load_dotenv

from report_generator import (
    StructuredHealthReport,
    build_structured_fallback_report,
    format_structured_report_text,
)

# Load environment configuration
load_dotenv()

logger = logging.getLogger(__name__)
DEFAULT_LLM_TIMEOUT_SECONDS = int(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
DISALLOWED_PRESCRIPTION_PATTERN = re.compile(
    r"\b(?:prescribe|prescription|dosage|antibiotic|amoxicillin|ibuprofen|mg\s+daily)\b",
    re.IGNORECASE,
)


def _extract_json_payload(raw_output):
    """Extract JSON dictionary from raw CrewAI output or Pydantic model."""
    if isinstance(raw_output, StructuredHealthReport):
        return raw_output
    if isinstance(raw_output, dict):
        return StructuredHealthReport(**raw_output)

    text = str(raw_output).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)

    data = json.loads(text)
    return StructuredHealthReport(**data)


def validate_generated_report(
    generated: StructuredHealthReport,
    supplied_diseases,
    supplied_confidence,
    supplied_risk,
):
    """Validate LLM-generated structured report against supplied model inputs."""
    errors = []

    if str(generated.risk_prediction).strip() != str(supplied_risk).strip():
        errors.append(
            f"Risk prediction mismatch: generated '{generated.risk_prediction}' != supplied '{supplied_risk}'."
        )

    allowed_diseases = {str(d).strip() for d in (supplied_diseases or [])}
    for finding in generated.model_findings:
        if str(finding).strip() not in allowed_diseases:
            errors.append(f"Invented or unsupplied model finding detected: '{finding}'.")

    allowed_conf = {str(k): float(v) for k, v in (supplied_confidence or {}).items()}
    for k, v in generated.confidence_values.items():
        if str(k) not in allowed_conf:
            errors.append(f"Invented confidence key detected: '{k}'.")
        elif abs(float(v) - allowed_conf[str(k)]) > 0.02:
            errors.append(f"Confidence value mismatch for '{k}': {v} vs {allowed_conf[str(k)]}.")

    if not generated.educational_disclaimer or not generated.educational_disclaimer.strip():
        errors.append("Missing required educational disclaimer.")
    elif "validated medical diagnosis" in generated.educational_disclaimer.lower() and "not" not in generated.educational_disclaimer.lower():
        errors.append("Disclaimer improperly claims a validated medical diagnosis.")

    for rec in generated.general_follow_up:
        if DISALLOWED_PRESCRIPTION_PATTERN.search(rec):
            errors.append("Follow-up advice contains disallowed medication prescription language.")
            break

    return len(errors) == 0, errors


def _run_crewai_call(
    patient,
    diseases,
    confidence,
    risk,
    symptoms,
    severity,
    negated_diseases,
    negated_symptoms,
    model_name,
    api_key,
    timeout_seconds,
):
    """Execute CrewAI single-report task returning raw output."""
    from crewai import Agent, Task, Crew, LLM

    os.environ["GEMINI_API_KEY"] = api_key
    llm = LLM(
        model=model_name,
        api_key=api_key,
        temperature=0.1,
        timeout=timeout_seconds,
    )

    neg_diseases_str = ", ".join(negated_diseases) if negated_diseases else "None"
    neg_symptoms_str = ", ".join(negated_symptoms) if negated_symptoms else "None"

    health_agent = Agent(
        role="Medical Report Generator",
        goal="Summarize only the supplied clinical findings into the exact JSON schema without inventing facts.",
        backstory=(
            "You are an AI medical documentation assistant for educational use only. "
            "You must ONLY summarize the supplied inputs. Never invent diseases, patient details, "
            "probabilities, or medication prescriptions. Never state that the output is a medical diagnosis."
        ),
        llm=llm,
        verbose=False,
    )

    schema_keys = (
        "patient_summary (string), model_findings (list of strings), "
        "nlp_findings (object of string->list of strings), risk_prediction (string), "
        "confidence_values (object of string->float), limitations (list of strings), "
        "general_follow_up (list of strings), educational_disclaimer (string)"
    )

    task = Task(
        description=f"""
        Summarize ONLY the supplied data below into valid JSON with keys: {schema_keys}.
        Do NOT invent any disease, probability, patient attribute, or prescription.
        Keep model_findings strictly within: {diseases}.
        Keep risk_prediction strictly equal to: {risk}.
        Keep confidence_values strictly within: {confidence}.

        Supplied Data:
        - Patient Summary: {patient}
        - Model Findings: {diseases}
        - Confidence Values: {confidence}
        - Risk Prediction: {risk}
        - Symptoms: {symptoms}
        - Severity: {severity}
        - Ruled-Out Diseases: {neg_diseases_str}
        - Denied Symptoms: {neg_symptoms_str}
        """,
        expected_output="Valid JSON matching the StructuredHealthReport schema.",
        agent=health_agent,
    )

    crew = Crew(
        agents=[health_agent],
        tasks=[task],
        verbose=False,
    )
    return crew.kickoff()


def generate_validated_report(
    patient,
    diseases,
    confidence,
    risk,
    symptoms,
    severity,
    negated_diseases=None,
    negated_symptoms=None,
    nlp_results=None,
    timeout_seconds=DEFAULT_LLM_TIMEOUT_SECONDS,
):
    """Generate a validated structured report via CrewAI/Gemini with deterministic fallback."""
    model_name = os.getenv("MODEL", "gemini/gemini-1.5-flash")
    api_key = os.getenv("GEMINI_API_KEY")

    nlp_payload = nlp_results or {
        "Diseases": [],
        "Symptoms": [s.strip() for s in str(symptoms).split(",") if s.strip() and s.strip() != "None"],
        "Severity": [s.strip() for s in str(severity).split(",") if s.strip() and s.strip() != "Not Mentioned"],
        "Negated_Diseases": list(negated_diseases or []),
        "Negated_Symptoms": list(negated_symptoms or []),
    }

    fallback_structured = build_structured_fallback_report(
        patient_info=patient,
        risk_level=risk,
        cnn_predictions=diseases,
        nlp_results=nlp_payload,
        confidence=confidence,
    )

    if not api_key:
        logger.warning("LLM report skipped: GEMINI_API_KEY missing; using deterministic fallback.")
        return {
            "report_text": format_structured_report_text(fallback_structured),
            "structured_report": fallback_structured.model_dump(),
            "used_fallback": True,
            "validation_passed": True,
            "validation_errors": [],
            "fallback_reason": "GEMINI_API_KEY is not configured.",
        }

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(
                _run_crewai_call,
                patient,
                diseases,
                confidence,
                risk,
                symptoms,
                severity,
                negated_diseases,
                negated_symptoms,
                model_name,
                api_key,
                timeout_seconds,
            )
            raw_output = future.result(timeout=timeout_seconds)

        parsed = _extract_json_payload(raw_output)
        is_valid, val_errors = validate_generated_report(
            parsed,
            supplied_diseases=diseases,
            supplied_confidence=confidence,
            supplied_risk=risk,
        )
        if not is_valid:
            logger.warning(
                "LLM report failed validation (%d issues); using deterministic fallback.",
                len(val_errors),
            )
            return {
                "report_text": format_structured_report_text(fallback_structured),
                "structured_report": fallback_structured.model_dump(),
                "used_fallback": True,
                "validation_passed": False,
                "validation_errors": val_errors,
                "fallback_reason": "Generated LLM output failed grounding validation.",
            }

        return {
            "report_text": format_structured_report_text(parsed),
            "structured_report": parsed.model_dump(),
            "used_fallback": False,
            "validation_passed": True,
            "validation_errors": [],
            "fallback_reason": None,
        }

    except concurrent.futures.TimeoutError:
        logger.warning("LLM report timed out after %ss; using deterministic fallback.", timeout_seconds)
        return {
            "report_text": format_structured_report_text(fallback_structured),
            "structured_report": fallback_structured.model_dump(),
            "used_fallback": True,
            "validation_passed": False,
            "validation_errors": ["LLM request timed out."],
            "fallback_reason": f"LLM request timed out after {timeout_seconds}s.",
        }
    except Exception as exc:
        # Log only exception type, never patient-identifiable data
        logger.warning(
            "LLM report failed with %s; using deterministic fallback.",
            type(exc).__name__,
        )
        return {
            "report_text": format_structured_report_text(fallback_structured),
            "structured_report": fallback_structured.model_dump(),
            "used_fallback": True,
            "validation_passed": False,
            "validation_errors": [type(exc).__name__],
            "fallback_reason": f"LLM service error ({type(exc).__name__}).",
        }


def generate_ai_report(
    patient,
    diseases,
    confidence,
    risk,
    symptoms,
    severity,
    negated_diseases=None,
    negated_symptoms=None,
):
    """Backward-compatible entry point returning formatted report text."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in environment variables or secrets.")

    res = generate_validated_report(
        patient=patient,
        diseases=diseases,
        confidence=confidence,
        risk=risk,
        symptoms=symptoms,
        severity=severity,
        negated_diseases=negated_diseases,
        negated_symptoms=negated_symptoms,
    )
    return res["report_text"]
