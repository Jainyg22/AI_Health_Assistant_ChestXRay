# 🩺 AI-Powered Patient Health Assistant (Capstone Project)

An end-to-end AI healthcare capstone combining XGBoost patient-vital risk prediction, MobileNetV2 multi-label Chest X-Ray classification, Clinical NLP for physician notes, and automated medical report generation via CrewAI and Google Gemini.

Live Here : https://aihealthassistantchestxray.streamlit.app/

---

## 🌟 Key Features

- **❤️ Vital & Patient Risk Prediction**: Trained XGBoost classifier (90.11% accuracy) evaluating 21 clinical parameters (demographics, vitals, history, and reported symptoms).
- **🩻 Chest X-Ray Multi-Label Classification**: Fine-tuned MobileNetV2 deep neural network predicting target pulmonary conditions: *Pneumonia*, *Pleural Effusion*, *Pneumothorax*, and *Atelectasis*.
- **📄 Clinical NLP Notes Extraction**: Custom lightweight NLP engine with text normalization, synonym mapping (`dyspnea` $\rightarrow$ `breathlessness`), and sentence-level negation scope detection (`no fever`, `denies chest pain`).
- **🤖 CrewAI + Gemini Health Report**: Automated agentic workflow composing patient summaries, clinical findings, recommendations, follow-up advice, and disclaimers.
- **🖥️ Interactive Streamlit Dashboard**: Clean web application interface for patient inputs, X-ray upload, prediction probabilities, and downloadable health reports.

---

## 📁 Full Repository Structure

```text
├── app.py                   # Streamlit Web Application Interface
├── predict.py               # Central Prediction Pipeline (Risk + X-Ray)
├── nlp.py                   # Clinical NLP Module (Extraction & Negation)
├── crew_agent.py            # CrewAI + Gemini Report Generation Agent
├── report_generator.py      # Rule-Based Report Generator (Fallback)
├── models/                  # Pre-trained Production Models
│   ├── risk_model.pkl       # Trained XGBoost Risk Model
│   ├── risk_label_encoder.pkl # Label Encoder for Risk Classes
│   └── xray_model.keras     # Trained MobileNetV2 Chest X-Ray Model
├── training/                # CNN Model Training & Evaluation Suite
│   ├── train_cnn.py         # MobileNetV2 Transfer Learning Script
│   ├── dataset.py           # TensorFlow Data Pipeline & Caching
│   ├── model.py             # MobileNetV2 Architecture & Metric Specs
│   └── evaluate_cnn.py      # Per-Disease Precision/Recall/F1 Evaluator
├── preprocessing/           # Data Preprocessing Scripts
├── data/                    # Dataset Metadata & Split CSVs
│   ├── train.csv            # Training Split
│   ├── val.csv              # Validation Split
│   └── patient_dataset.csv  # Patient Vital Synthetic Dataset
├── history/                 # Metrics & Training History Logs
├── requirements.txt         # Production Python Dependencies
└── README.md                # Project Documentation
```

---

## 🚀 Local Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/AI_Health_Assistant_Capstone.git
   cd AI_Health_Assistant_Capstone
   ```

2. **Create a Virtual Environment & Install Dependencies**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=YOUR_GOOGLE_GEMINI_API_KEY
   MODEL=gemini/gemini-3.6-flash
   ```

4. **Launch Streamlit Web App**:
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## 🌐 Deploying on Streamlit Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New App**.
3. Select your repository, set branch to `main`, and main file path to `app.py`.
4. In **Advanced Settings $\rightarrow$ Secrets**, add your environment secrets:
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   MODEL = "gemini/gemini-3.6-flash"
   ```
5. Click **Deploy!**
