import os
import tempfile
import pandas as pd
import streamlit as st

from predict import predict_xray, predict_risk
from nlp import analyze_report
from report_generator import generate_report
from crew_agent import generate_ai_report

# Page configuration
st.set_page_config(
    page_title="AI Powered Patient Health Assistant",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 AI Powered Patient Health Assistant")
st.success("✅ System Ready")
st.caption("Upload a chest X-ray, enter patient details, and generate an AI-assisted health assessment report.")
st.divider()

# Sidebar input controls
st.sidebar.header("Patient Details")
name = st.sidebar.text_input("Patient Name", "John Doe")
age = st.sidebar.number_input("Age", 1, 100, 45)
gender_text = st.sidebar.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender_text == "Male" else 0

temperature = st.sidebar.number_input("Temperature (°F)", 95.0, 110.0, 98.6)
heart_rate = st.sidebar.number_input("Heart Rate (bpm)", 40, 180, 80)
resp_rate = st.sidebar.number_input("Respiratory Rate", 8, 40, 18)
spo2 = st.sidebar.number_input("SpO₂ (%)", 70, 100, 98)
sys_bp = st.sidebar.number_input("Systolic BP", 70, 220, 120)
dia_bp = st.sidebar.number_input("Diastolic BP", 40, 150, 80)
glucose = st.sidebar.number_input("Glucose", 50, 350, 100)
hemoglobin = st.sidebar.number_input("Hemoglobin", 5.0, 20.0, 13.5)
st.sidebar.divider()

# Main UI layout columns
left, right = st.columns(2)

with left:
    st.subheader("Upload Chest X-ray")
    uploaded_image = st.file_uploader("Upload PNG/JPG", type=["png", "jpg", "jpeg"])
    if uploaded_image is not None:
        st.image(uploaded_image, use_container_width=True)

with right:
    st.subheader("Doctor Notes")
    doctor_notes = st.text_area("Paste doctor notes", height=250)

st.divider()
analyze = st.button("Analyze Patient", use_container_width=True)

# Main patient analysis workflow
if analyze:
    image_path = None
    if uploaded_image is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded_image.getbuffer())
            image_path = tmp.name

    with st.spinner("Analyzing Patient..."):
        # Process doctor notes with NLP
        nlp_result = analyze_report(doctor_notes) if doctor_notes.strip() else {
            "Diseases": [], "Symptoms": [], "Severity": [],
            "Negated_Diseases": [], "Negated_Symptoms": []
        }

        # Map extracted symptoms to binary flags for risk model
        nlp_symptoms = [s.lower() for s in nlp_result["Symptoms"]]
        fever_flag = 1 if "fever" in nlp_symptoms else 0
        cough_flag = 1 if "cough" in nlp_symptoms else 0
        chest_pain_flag = 1 if "chest pain" in nlp_symptoms else 0
        fatigue_flag = 1 if "fatigue" in nlp_symptoms else 0
        breathlessness_flag = 1 if "breathlessness" in nlp_symptoms else 0

        # Construct 21-feature array expected by XGBoost risk model
        bmi_est = 24.5
        patient_data = [
            age, gender, bmi_est, temperature, heart_rate, resp_rate, spo2,
            sys_bp, dia_bp, glucose, hemoglobin, 0, 0, 0, 0, 0,
            fever_flag, cough_flag, chest_pain_flag, fatigue_flag, breathlessness_flag
        ]

        # Run risk model prediction
        risk_result = predict_risk(patient_data)
        risk = risk_result["risk"]
        risk_confidence = risk_result["risk_confidence"]

        # Run X-ray image prediction if uploaded
        if image_path:
            xray_result = predict_xray(image_path)
            diseases = xray_result["detected_diseases"]
            disease_confidence = xray_result["disease_confidence"]
        else:
            diseases = ["Not Uploaded"]
            disease_confidence = {}

        symptoms_str = ", ".join(nlp_result["Symptoms"]) if nlp_result["Symptoms"] else "None"
        severity_str = ", ".join(nlp_result["Severity"]) if nlp_result["Severity"] else "Not Mentioned"

        patient_str = f"""
        Name : {name}
        Age : {age} | Gender : {gender_text}
        Temperature : {temperature} °F
        Heart Rate : {heart_rate} bpm
        Respiratory Rate : {resp_rate}
        Blood Pressure : {sys_bp}/{dia_bp}
        SpO2 : {spo2}%
        Glucose : {glucose}
        Hemoglobin : {hemoglobin}
        """

        # Generate report via CrewAI / Gemini API
        report = generate_ai_report(
            patient=patient_str,
            diseases=diseases,
            confidence=disease_confidence,
            risk=risk,
            symptoms=symptoms_str,
            severity=severity_str
        )

    # Remove temporary image file
    if image_path and os.path.exists(image_path):
        try:
            os.remove(image_path)
        except Exception:
            pass

    st.success("Analysis Completed Successfully!")
    st.divider()

    st.header("📊 Prediction Results")
    risk_col, disease_col = st.columns(2)

    # Display risk level and confidence
    with risk_col:
        st.subheader("❤️ Patient Risk")
        if risk == "High":
            st.error(f"🔴 {risk}")
        elif risk == "Medium":
            st.warning(f"🟡 {risk}")
        else:
            st.success(f"🟢 {risk}")

        st.markdown("### Risk Confidence")
        for label, val in risk_confidence.items():
            st.write(f"**{label}**")
            st.progress(float(val))
            st.caption(f"{val * 100:.1f}%")

    # Display X-ray findings and disease confidence
    with disease_col:
        st.subheader("🩻 Chest X-ray Findings")
        if diseases == ["Not Uploaded"]:
            st.info("No X-ray image uploaded.")
        elif diseases == ["Normal"]:
            st.success("✅ No disease detected")
        else:
            for d in diseases:
                st.warning(f"⚠️ {d}")

        if disease_confidence:
            st.markdown("### Disease Confidence")
            for disease, val in disease_confidence.items():
                st.write(f"**{disease}**")
                st.progress(float(val))
                st.caption(f"{val * 100:.1f}%")

    # Display NLP analysis of doctor notes
    st.divider()
    st.header("📄 Doctor Notes Analysis")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Detected Diseases")
        if nlp_result["Diseases"]:
            for item in nlp_result["Diseases"]:
                st.write("•", item)
        else:
            st.info("None")

    with col2:
        st.subheader("Symptoms")
        if nlp_result["Symptoms"]:
            for item in nlp_result["Symptoms"]:
                st.write("•", item)
        else:
            st.info("None")

    with col3:
        st.subheader("Severity")
        if nlp_result["Severity"]:
            for item in nlp_result["Severity"]:
                st.write("•", item)
        else:
            st.info("Not Mentioned")

    # Display patient summary table
    st.divider()
    st.header("👤 Patient Summary")
    summary = pd.DataFrame({
        "Parameter": [
            "Name", "Age", "Gender", "Temperature", "Heart Rate",
            "Respiratory Rate", "SpO₂", "Blood Pressure", "Glucose", "Hemoglobin"
        ],
        "Value": [
            str(name), str(age), str(gender_text), str(temperature), str(heart_rate),
            str(resp_rate), str(spo2), f"{sys_bp}/{dia_bp}", str(glucose), str(hemoglobin)
        ]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    # Display AI report and download option
    st.divider()
    st.header("🤖 AI Generated Health Report")
    st.write(report)
    st.download_button(
        label="📥 Download Health Report",
        data=report,
        file_name="AI_Health_Report.txt",
        mime="text/plain"
    )

# Footer notice
st.divider()
st.markdown(
    """
    <div style="text-align:center; color:gray; padding:15px;">
        <h4>🩺 AI-Powered Patient Health Assistant</h4>
        <p>
            This application is intended for educational and demonstration purposes only.
            It should not be used as a substitute for professional medical diagnosis,
            treatment, or clinical decision-making.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)