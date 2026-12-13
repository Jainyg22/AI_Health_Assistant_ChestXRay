import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from predict import (
    DISEASE_LABELS,
    MAX_IMAGE_FILE_SIZE_MB,
    THRESHOLD as DEFAULT_XRAY_THRESHOLD,
    calculate_bmi,
    encode_tri_state,
    load_cnn_model,
    load_risk_label_encoder,
    load_risk_model,
    predict_risk,
    predict_xray,
    resolve_symptom_flags,
    validate_patient_inputs,
)
from explainability import (
    explain_risk_prediction,
    explain_xray_all_conditions,
    generate_shap_summary,
)
from fusion import fuse_multimodal_findings
from nlp import analyze_report
from crew_agent import generate_validated_report


@st.cache_resource
def load_cached_models():
    """Load and cache ML models once across Streamlit interactions."""
    return {
        "cnn_model": load_cnn_model(),
        "risk_model": load_risk_model(),
        "risk_label_encoder": load_risk_label_encoder(),
    }


@st.cache_resource
def get_cached_shap_summary():
    """Compute and cache global multi-class SHAP summary plot."""
    return generate_shap_summary()


def load_preview_image(uploaded_file):
    """Convert uploaded image (including 16-bit DICOM-derived PNGs) to 8-bit RGB for Streamlit display."""
    uploaded_file.seek(0)
    img = Image.open(uploaded_file)
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        min_val, max_val = float(arr.min()), float(arr.max())
        if max_val > min_val:
            arr = (arr - min_val) / (max_val - min_val) * 255.0
        else:
            arr = np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))
    if img.mode != "RGB":
        img = img.convert("RGB")
    uploaded_file.seek(0)
    return img


def validate_uploaded_file(uploaded_file):
    """Validate uploaded image extension and file size before saving temporarily."""
    ext = os.path.splitext(uploaded_file.name)[1].lower().lstrip(".")
    if ext not in {"png", "jpg", "jpeg"}:
        raise ValueError(f"Unsupported file type '.{ext}'. Please upload a PNG or JPG image.")
    max_bytes = MAX_IMAGE_FILE_SIZE_MB * 1024 * 1024
    if uploaded_file.size == 0:
        raise ValueError("Uploaded image file is empty.")
    if uploaded_file.size > max_bytes:
        raise ValueError(
            f"Uploaded image exceeds maximum allowed size of {MAX_IMAGE_FILE_SIZE_MB} MB."
        )
    return f".{ext}"

# Page configuration
st.set_page_config(
    page_title="Patient Health Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .app-subtitle {
        color: var(--text-color);
        opacity: 0.72;
        font-size: 0.98rem;
        margin-top: -0.45rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 0.9rem 1rem;
        border-radius: 0.8rem;
    }
    div[data-testid="stTabs"] button {
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🩺 Patient Health Assistant")
st.markdown(
    '<p class="app-subtitle">Enter patient information and review an AI-assisted health assessment.</p>',
    unsafe_allow_html=True,
)
st.caption("For educational purposes only. This application does not replace professional medical advice.")

# Sidebar input controls
st.sidebar.header("Patient Information")
name = st.sidebar.text_input("Patient Name", "John Doe")
sb_col1, sb_col2 = st.sidebar.columns(2)
with sb_col1:
    age = st.number_input("Age (yrs)", min_value=0, max_value=120, value=45)
with sb_col2:
    gender_text = st.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender_text == "Male" else 0

hw_col1, hw_col2 = st.sidebar.columns(2)
with hw_col1:
    height_cm = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0, step=0.5)
with hw_col2:
    weight_kg = st.number_input("Weight (kg)", min_value=10.0, max_value=300.0, value=70.0, step=0.5)
bmi = calculate_bmi(height_cm, weight_kg)
bmi_category = (
    "Underweight" if bmi < 18.5
    else "Normal" if bmi < 25.0
    else "Overweight" if bmi < 30.0
    else "Obesity"
)
st.sidebar.metric("Calculated BMI", f"{bmi:.1f} kg/m²", delta=bmi_category, delta_color="off")

st.sidebar.subheader("Vitals & Laboratory Values")
v1, v2 = st.sidebar.columns(2)
with v1:
    temperature = st.number_input("Temp (°F)", min_value=90.0, max_value=110.0, value=98.6, step=0.1)
    heart_rate = st.number_input("HR (bpm)", min_value=30, max_value=220, value=80)
    sys_bp = st.number_input("Systolic BP", min_value=60, max_value=260, value=120)
    glucose = st.number_input("Glucose", min_value=30, max_value=600, value=100)
with v2:
    spo2 = st.number_input("SpO₂ (%)", min_value=50, max_value=100, value=98)
    resp_rate = st.number_input("Resp Rate", min_value=6, max_value=60, value=18)
    dia_bp = st.number_input("Diastolic BP", min_value=30, max_value=160, value=80)
    hemoglobin = st.number_input("Hemoglobin", min_value=3.0, max_value=25.0, value=13.5, step=0.1)

st.sidebar.subheader("Medical History")
tri_state_options = ["Unknown", "No", "Yes"]
mh1, mh2 = st.sidebar.columns(2)
with mh1:
    smoking_text = st.selectbox("Smoking", tri_state_options, index=0)
    hypertension_text = st.selectbox("Hypertension", tri_state_options, index=0)
    prev_lung_text = st.selectbox("Prev. Lung Dis.", tri_state_options, index=0)
with mh2:
    diabetes_text = st.selectbox("Diabetes", tri_state_options, index=0)
    heart_disease_text = st.selectbox("Heart Disease", tri_state_options, index=0)

smoking = encode_tri_state(smoking_text)
diabetes = encode_tri_state(diabetes_text)
hypertension = encode_tri_state(hypertension_text)
heart_disease = encode_tri_state(heart_disease_text)
previous_lung_disease = encode_tri_state(prev_lung_text)

# Main UI input cards
left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("Chest X-ray")
        uploaded_image = st.file_uploader("Upload a chest X-ray (PNG or JPG)", type=["png", "jpg", "jpeg"])
        if uploaded_image is not None:
            try:
                preview_img = load_preview_image(uploaded_image)
                st.image(preview_img, caption="Uploaded image preview", use_container_width=True)
            except Exception as img_err:
                st.warning(f"Could not preview uploaded image: {img_err}")
        else:
            st.caption("Upload a frontal chest X-ray image in PNG or JPG format.")

with right:
    with st.container(border=True):
        st.subheader("Clinical Notes")
        doctor_notes = st.text_area(
            "Enter or paste the doctor’s clinical notes",
            height=220,
            placeholder="Example: Patient presents with severe dyspnea and cough. Denies fever or chest pain. Chest X-ray shows moderate pleural effusion.",
        )

analyze = st.button("Analyze Patient", type="primary", use_container_width=True)

# Main patient analysis workflow
if analyze:
    validation_errors = validate_patient_inputs(
        age=age,
        height_cm=height_cm,
        weight_kg=weight_kg,
        temperature=temperature,
        heart_rate=heart_rate,
        resp_rate=resp_rate,
        spo2=spo2,
        sys_bp=sys_bp,
        dia_bp=dia_bp,
        glucose=glucose,
        hemoglobin=hemoglobin,
    )
    if not name.strip():
        validation_errors.append("Patient Name cannot be empty.")
    if uploaded_image is None:
        validation_errors.append("Chest X-Ray image is required.")
    if not doctor_notes.strip():
        validation_errors.append("Clinical / Doctor Notes cannot be empty.")

    if validation_errors:
        for err in validation_errors:
            st.error(f"Validation Error: {err}")
        st.stop()

    has_unknown_history = any(
        val == "Unknown"
        for val in [smoking_text, diabetes_text, hypertension_text, heart_disease_text, prev_lung_text]
    )

    image_path = None
    upload_validation_error = None
    if uploaded_image is not None:
        try:
            suffix = validate_uploaded_file(uploaded_image)
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_image.getbuffer())
                image_path = tmp.name
        except ValueError as upload_err:
            upload_validation_error = str(upload_err)

    try:
        with st.spinner("Analyzing Patient..."):
            # Process doctor notes with NLP
            nlp_result = analyze_report(doctor_notes) if doctor_notes.strip() else {
                "Diseases": [], "Symptoms": [], "Severity": [],
                "Negated_Diseases": [], "Negated_Symptoms": []
            }

            # Resolve symptom flags from measured temperature (>=100.4°F) and NLP findings
            resolved_symptoms = resolve_symptom_flags(
                None,
                nlp_result["Symptoms"],
                temperature=temperature,
            )
            fever_flag = resolved_symptoms["fever"]
            cough_flag = resolved_symptoms["cough"]
            chest_pain_flag = resolved_symptoms["chest pain"]
            fatigue_flag = resolved_symptoms["fatigue"]
            breathlessness_flag = resolved_symptoms["breathlessness"]

            # Construct 21-feature array expected by XGBoost risk model
            patient_data = [
                age, gender, bmi, temperature, heart_rate, resp_rate, spo2,
                sys_bp, dia_bp, glucose, hemoglobin, smoking, diabetes,
                hypertension, heart_disease, previous_lung_disease,
                fever_flag, cough_flag, chest_pain_flag, fatigue_flag, breathlessness_flag
            ]

            # Run risk model prediction
            risk_result = predict_risk(patient_data)
            risk = risk_result["risk"]
            risk_confidence = risk_result["risk_confidence"]

            # Run X-ray image prediction & Grad-CAM if uploaded
            xray_result = None
            xray_explanations = None
            xray_explain_error = None
            xray_error = upload_validation_error
            xray_status = "Unable to assess" if upload_validation_error else "Not Uploaded"
            xray_note = None
            if image_path and not upload_validation_error:
                try:
                    xray_result = predict_xray(image_path, threshold=DEFAULT_XRAY_THRESHOLD)
                    xray_status = xray_result["status"]
                    diseases = xray_result["detected_diseases"]
                    disease_confidence = xray_result["disease_confidence"]
                    xray_note = xray_result.get("note")
                    try:
                        xray_explanations = explain_xray_all_conditions(image_path)
                    except Exception as cam_exc:
                        xray_explain_error = str(cam_exc)
                except Exception as exc:
                    xray_status = "Unable to assess"
                    xray_error = str(exc)
                    diseases = []
                    disease_confidence = {}
            else:
                diseases = []
                disease_confidence = {}

            # Run multimodal late fusion (kept separate from individual model outputs)
            fusion_result = fuse_multimodal_findings(
                risk_result=risk_result,
                xray_result=xray_result,
                nlp_result=nlp_result,
            )

            # Compute SHAP explanation for XGBoost risk prediction
            risk_shap = None
            risk_shap_error = None
            try:
                risk_shap = explain_risk_prediction(patient_data)
            except Exception as shap_exc:
                risk_shap_error = str(shap_exc)

            symptoms_str = ", ".join(nlp_result["Symptoms"]) if nlp_result["Symptoms"] else "None"
            severity_str = ", ".join(nlp_result["Severity"]) if nlp_result["Severity"] else "Not Mentioned"

            patient_str = f"""
            Name : {name}
            Age : {age} | Gender : {gender_text} | Height : {height_cm} cm | Weight : {weight_kg} kg | BMI : {bmi} kg/m²
            Temperature : {temperature} °F
            Heart Rate : {heart_rate} bpm
            Respiratory Rate : {resp_rate} breaths/min
            Blood Pressure : {sys_bp}/{dia_bp} mmHg
            SpO2 : {spo2}%
            Glucose : {glucose} mg/dL
            Hemoglobin : {hemoglobin} g/dL
            Medical History : Smoking={smoking_text}, Diabetes={diabetes_text}, Hypertension={hypertension_text}, Heart Disease={heart_disease_text}, Previous Lung Disease={prev_lung_text}
            """

            report_diseases = diseases if diseases else []

            # Generate validated report via CrewAI / Gemini API with deterministic fallback
            report_bundle = generate_validated_report(
                patient=patient_str,
                diseases=report_diseases,
                confidence=disease_confidence,
                risk=risk,
                symptoms=symptoms_str,
                severity=severity_str,
                negated_diseases=nlp_result["Negated_Diseases"],
                negated_symptoms=nlp_result["Negated_Symptoms"],
                nlp_results=nlp_result,
            )
            report = report_bundle["report_text"]
            structured_report = report_bundle["structured_report"]
            used_fallback = report_bundle["used_fallback"]
            fallback_reason = report_bundle["fallback_reason"]
            validation_errors = report_bundle["validation_errors"]
    finally:
        # Always remove temporary image file, even if an error occurred
        if image_path and os.path.exists(image_path):
            try:
                os.remove(image_path)
            except OSError:
                pass

    summary = pd.DataFrame({
        "Parameter": [
            "Name", "Age", "Gender", "Height", "Weight", "BMI",
            "Temperature", "Heart Rate", "Respiratory Rate", "SpO₂",
            "Blood Pressure", "Glucose", "Hemoglobin",
            "Smoking", "Diabetes", "Hypertension", "Heart Disease", "Previous Lung Disease"
        ],
        "Value": [
            str(name), f"{age} years", str(gender_text), f"{height_cm} cm", f"{weight_kg} kg", f"{bmi} kg/m²",
            f"{temperature} °F", f"{heart_rate} bpm", f"{resp_rate} breaths/min", f"{spo2}%",
            f"{sys_bp}/{dia_bp} mmHg", f"{glucose} mg/dL", f"{hemoglobin} g/dL",
            smoking_text, diabetes_text, hypertension_text, heart_disease_text, prev_lung_text
        ]
    })

    st.session_state["last_analysis"] = {
        "has_unknown_history": has_unknown_history,
        "risk": risk,
        "risk_confidence": risk_confidence,
        "xray_status": xray_status,
        "xray_error": xray_error,
        "xray_threshold": float(DEFAULT_XRAY_THRESHOLD),
        "diseases": diseases,
        "disease_confidence": disease_confidence,
        "xray_note": xray_note,
        "xray_explanations": xray_explanations,
        "xray_explain_error": xray_explain_error,
        "risk_shap": risk_shap,
        "risk_shap_error": risk_shap_error,
        "fusion_result": fusion_result,
        "nlp_result": nlp_result,
        "summary": summary,
        "report": report,
        "structured_report": structured_report,
        "used_fallback": used_fallback,
        "fallback_reason": fallback_reason,
        "validation_errors": validation_errors,
    }

if "last_analysis" in st.session_state:
    res = st.session_state["last_analysis"]
    has_unknown_history = res["has_unknown_history"]
    risk = res["risk"]
    risk_confidence = res["risk_confidence"]
    xray_status = res["xray_status"]
    xray_error = res["xray_error"]
    xray_threshold = res["xray_threshold"]
    diseases = res["diseases"]
    disease_confidence = res["disease_confidence"]
    xray_note = res["xray_note"]
    xray_explanations = res["xray_explanations"]
    xray_explain_error = res["xray_explain_error"]
    risk_shap = res["risk_shap"]
    risk_shap_error = res["risk_shap_error"]
    fusion_result = res["fusion_result"]
    nlp_result = res["nlp_result"]
    summary = res["summary"]
    report = res["report"]
    structured_report = res["structured_report"]
    used_fallback = res["used_fallback"]
    fallback_reason = res["fallback_reason"]
    validation_errors = res["validation_errors"]

    st.divider()
    st.header("Assessment Results")

    if has_unknown_history:
        st.info(
            "Some medical history details are marked as Unknown. "
            "They are treated as unrecorded, not as No."
        )

    # Main assessment: show risk and confidence directly.
    risk_col, xray_col = st.columns(2, gap="large")
    top_risk_prob = risk_confidence.get(risk, 0.0) * 100

    with risk_col:
        with st.container(border=True):
            st.subheader("Patient Risk")
            if risk == "High":
                st.error(f"**{risk} Risk**")
            elif risk == "Medium":
                st.warning(f"**{risk} Risk**")
            else:
                st.success(f"**{risk} Risk**")

            st.metric("Confidence in predicted risk", f"{top_risk_prob:.1f}%")
            st.caption("Model confidence is not a measure of clinical certainty.")
            st.markdown("**Risk probability breakdown**")
            for label, value in risk_confidence.items():
                st.write(f"{label}: {value * 100:.1f}%")
                st.progress(float(value))

    with xray_col:
        with st.container(border=True):
            st.subheader("Chest X-ray Findings")
            if xray_status == "Not Uploaded":
                st.info("No X-ray image was uploaded.")
            elif xray_status == "Unable to assess":
                st.warning("The uploaded X-ray could not be assessed.")
                if xray_error:
                    st.caption(xray_error)
            elif xray_status == "No supported finding detected":
                st.info(
                    "No supported finding was detected across the four evaluated conditions. "
                    "This does not confirm that the X-ray is medically normal."
                )
            elif diseases:
                st.warning("Potential findings detected")
                for finding in diseases:
                    st.write(f"• {finding}")
            else:
                st.info("No supported findings are available.")

            if disease_confidence:
                st.markdown("**Condition probabilities**")
                for condition, value in disease_confidence.items():
                    st.write(f"{condition}: {value * 100:.1f}%")
                    st.progress(float(value))
                if xray_note:
                    st.caption(xray_note)

    # SHAP and Grad-CAM are optional explanations, not required for the core assessment.
    with st.expander("Optional: Why did the model make these predictions?"):
        st.caption(
            "These explanations describe model behaviour. They do not establish medical "
            "causation or confirm disease locations."
        )
        st.markdown("**Factors influencing the patient-risk estimate**")
        if risk_shap_error:
            st.info("Risk-factor explanation is currently unavailable.")
        elif risk_shap is not None:
            st.pyplot(risk_shap["figure"], use_container_width=True)
            with st.expander("View factor contribution details"):
                st.dataframe(
                    risk_shap["contributions"].head(10),
                    use_container_width=True,
                    hide_index=True,
                )
            with st.expander("View overall feature patterns"):
                try:
                    global_shap = get_cached_shap_summary()
                    st.caption(f"Based on {global_shap['samples_used']} patient records.")
                    st.pyplot(global_shap["figure"], use_container_width=True)
                except Exception as global_exc:
                    st.info("Overall feature information is currently unavailable.")
                    st.caption(str(global_exc))
        else:
            st.info("Risk-factor explanation is not available for this assessment.")

        st.divider()
        st.markdown("**Chest X-ray visual highlights**")
        if xray_status in {"Not Uploaded", "Unable to assess"}:
            st.info("X-ray visual highlights are unavailable for this assessment.")
        elif xray_explain_error:
            st.info("X-ray visual highlights could not be generated.")
            st.caption(xray_explain_error)
        elif xray_explanations is not None:
            default_disease = (
                next(iter(disease_confidence), DISEASE_LABELS[0])
                if disease_confidence else DISEASE_LABELS[0]
            )
            default_idx = (
                DISEASE_LABELS.index(default_disease)
                if default_disease in DISEASE_LABELS else 0
            )
            selected_disease = st.selectbox(
                "Choose a condition to highlight",
                DISEASE_LABELS,
                index=default_idx,
                key="gradcam_disease_select",
            )
            cam_info = xray_explanations["gradcam_by_disease"][selected_disease]
            original_col, highlight_col = st.columns(2)
            with original_col:
                st.image(
                    xray_explanations["original_image"],
                    caption="Original X-ray",
                    use_container_width=True,
                )
            with highlight_col:
                st.image(
                    cam_info["overlay_image"],
                    caption=f"Highlighted image · {selected_disease}",
                    use_container_width=True,
                )
            st.caption(
                f"Model score for this condition: "
                f"{cam_info['target_confidence'] * 100:.1f}%"
            )
        else:
            st.info("X-ray visual highlights are not available.")

    with st.expander("View patient information summary"):
        st.dataframe(summary, use_container_width=True, hide_index=True)

    st.divider()
    st.header("Health Assessment Report")
    if used_fallback:
        st.info("A standard report format was used because the AI report service was unavailable.")

    st.markdown(
        """
        <style>
        /* Slightly reduce report text size while keeping headings readable. */
        div[data-testid="stMarkdownContainer"] p {
            line-height: 1.65;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(report)


# Footer notice
st.divider()
st.caption(
    "Educational use only. This application is not a substitute for professional "
    "medical diagnosis, treatment, or clinical decision-making."
)
