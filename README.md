# 🩺 AI-Powered Patient Health Assistant (Capstone Project)

An end-to-end multimodal AI healthcare decision-support capstone combining **XGBoost** patient-vital risk prediction (with **SHAP** explanations), **MobileNetV2** multi-label Chest X-Ray classification (with **Grad-CAM** heatmaps), **spaCy + rule-based Clinical NLP** for physician notes, **transparent multimodal late-fusion**, and **validated CrewAI + Gemini** report generation with deterministic fallback.

> **Educational Disclaimer:** This application is intended strictly for educational and demonstration purposes. It is **not** a validated medical device and must not be used for clinical diagnosis, triage, or treatment decisions.

Live Here : https://aihealthassistantchestxray.streamlit.app/

---

## 🌟 Key Features

- **❤️ Vital & Patient Risk Prediction (XGBoost + SHAP):** Evaluates 21 clinical parameters—including height/weight-calculated **BMI**, vitals with physiological range validation, and tri-state (`Yes` / `No` / `Unknown`) medical history—with per-prediction and global multi-class **SHAP** explanations.
- **🩻 Chest X-Ray Multi-Label Classification (MobileNetV2 + Grad-CAM):** Evaluates 4 trained pulmonary conditions (*Pneumonia*, *Pleural Effusion*, *Pneumothorax*, *Atelectasis*) with configurable decision threshold, image size/dimension validation, safe status reporting (*Supported finding detected*, *No supported finding detected*, *Unable to assess*), and side-by-side **Grad-CAM** overlays.
- **📄 Clinical NLP Notes Extraction (spaCy + Rule-Based):** Extracts structured entities with `entity_type`, `status` (`present` / `absent` / `uncertain`), `temporality` (`current` / `historical`), `experiencer` (`patient` / `family`), `severity`, and `evidence` while preserving the original baseline (`analyze_report_baseline`).
- **🔗 Multimodal Late-Fusion:** Combines tabular risk, X-ray findings, and clinical NLP outputs via auditable escalation and cross-modal concordance/discordance rules while keeping original model outputs visible and separate.
- **🤖 Validated Health Report Generation:** CrewAI + Gemini generates structured JSON (`StructuredHealthReport`) validated against supplied inputs to prevent invented diseases or probabilities, with automatic deterministic fallback ([report_generator.py](file:///c:/AI_Health_Assistant_Capstone/report_generator.py)) on missing keys, timeouts, or API errors.

---

## 📁 Repository Structure

```text
├── app.py                         # Streamlit Web Application Interface
├── predict.py                     # Risk & X-Ray Inference, Validation, Grad-CAM
├── explainability.py              # Multi-class SHAP & Grad-CAM Explainability
├── fusion.py                      # Multimodal Late-Fusion Module
├── nlp.py                         # Upgraded Clinical NLP (spaCy + Baseline)
├── crew_agent.py                  # Validated CrewAI + Gemini Report Generator
├── report_generator.py            # Pydantic Schema & Deterministic Fallback
├── models/                        # Saved Models & Reproducibility Metadata
│   ├── risk_model.pkl
│   ├── risk_label_encoder.pkl
│   ├── xray_model.keras
│   └── model_metadata.json
├── training/                      # Training & Comprehensive Evaluation Scripts
│   ├── evaluate_models.py         # XGBoost + CNN Metrics, Calibration, ROC/PR Plots
│   └── evaluate_nlp.py            # Baseline vs. Improved NLP Benchmark
├── preprocessing/                 # Dataset Preprocessing & Patient-Grouped Split
├── evaluation_results/            # Measured JSON, CSV, Plots & Evaluation Report
├── tests/                         # Automated Pytest Suite
├── .github/workflows/ci.yml       # GitHub Actions CI (Lint, Imports, Tests)
├── requirements.txt               # Python Dependencies
└── README.md
```

---

## 🚀 Local Installation & Setup

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/AI_Health_Assistant_Capstone.git
   cd AI_Health_Assistant_Capstone
   ```

2. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. **Configure Environment Variables:**
   Create a `.env` file in the root directory (never commit `.env` or hardcode keys):
   ```env
   GEMINI_API_KEY=YOUR_GOOGLE_GEMINI_API_KEY
   MODEL=gemini/gemini-1.5-flash
   XRAY_THRESHOLD=0.50
   LLM_TIMEOUT_SECONDS=30
   ```
   | Variable | Required | Default | Description |
   | :--- | :---: | :--- | :--- |
   | `GEMINI_API_KEY` | Optional* | — | Google Gemini API key (*app falls back to deterministic report if unset) |
   | `MODEL` | No | `gemini/gemini-1.5-flash` | LiteLLM/CrewAI model identifier |
   | `XRAY_THRESHOLD` | No | `0.50` | Default decision threshold for X-ray labels |
   | `LLM_TIMEOUT_SECONDS` | No | `30` | Timeout in seconds for LLM report generation |

4. **Launch the Streamlit Web App:**
   ```bash
   streamlit run app.py
   ```

---

## 🧪 Running Tests & Evaluation

Run the full automated test suite:
```bash
python -m pytest tests/ -v
```

Run model and NLP evaluations (outputs saved to `evaluation_results/`):
```bash
python training/evaluate_models.py
python training/evaluate_nlp.py
```

---

## ⚠️ Known Model & Data Limitations

1. **Tabular Risk Dataset (`data/patient_dataset.csv`):** Synthetically generated (`create_patient_dataset.py`) with complete binary (`0`/`1`) history records. When `Unknown` (`NaN`) is selected in the UI, XGBoost routes missing values using its default split directions rather than a learned `"Unknown"` category.
2. **Chest X-Ray Scope & Existing Splits:** MobileNetV2 predicts only 4 conditions (*Pneumonia*, *Pleural Effusion*, *Pneumothorax*, *Atelectasis*). `"No supported finding detected"` does **not** mean an X-ray is medically normal. Additionally, the pre-existing `data/train.csv` and `data/val.csv` contain 41 overlapping patient `uid`s and pre-fix keyword labels; `preprocessing/create_multilabel_dataset.py` and `preprocessing/split_dataset.py` have been fixed for future retraining.
3. **Multimodal Late-Fusion:** Because the tabular dataset and Chest X-Ray dataset do not share patient IDs, late fusion uses a transparent rule-based baseline (`fusion.py`) rather than a trained meta-classifier.
4. **Explainability:** SHAP values reflect mathematical model contributions (not medical causation), and Grad-CAM heatmaps highlight influential image regions (not confirmed anatomical diagnoses).
