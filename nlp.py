import re

# Synonym mapping to standardize medical terms
SYNONYM_MAP = {
    "dyspnea": "breathlessness",
    "shortness of breath": "breathlessness",
    "sob": "breathlessness",
    "difficulty breathing": "breathlessness",
    "pyrexia": "fever",
    "febrile": "fever",
    "high temperature": "fever",
    "coughing": "cough",
    "productive cough": "cough",
    "dry cough": "cough",
    "chest discomfort": "chest pain",
    "thoracic pain": "chest pain",
    "cp": "chest pain",
    "tiredness": "fatigue",
    "lethargy": "fatigue",
    "exhaustion": "fatigue",
    "infiltrates": "infiltrate",
    "opacities": "opacity",
    "effusions": "effusion",
    "scars": "scarring",
    "scar": "scarring"
}

# Target condition keywords
DISEASE_KEYWORDS = {
    "Pneumonia": ["pneumonia", "consolidation", "infiltrate"],
    "Pleural Effusion": ["pleural effusion", "effusion"],
    "Pneumothorax": ["pneumothorax"],
    "Atelectasis": ["atelectasis"],
    "Cardiomegaly": ["cardiomegaly", "enlarged heart", "heart enlargement"],
    "Edema": ["edema", "pulmonary edema"],
    "Emphysema": ["emphysema", "bullous emphysema"],
    "Fibrosis": ["fibrosis", "interstitial fibrosis"],
    "Opacity": ["opacity"],
    "Scarring": ["scarring"],
    "Granuloma": ["granuloma", "calcified granuloma"],
    "Nodule": ["nodule", "pulmonary nodule"],
    "Calcification": ["calcification", "calcified"],
    "COPD": ["copd", "chronic obstructive pulmonary disease"],
    "Hyperinflation": ["hyperinflation", "hyperinflated"],
    "Cavitary Lesion": ["cavitary", "cavity", "cavitary lesion"]
}

# Key symptom vocabulary
SYMPTOM_KEYWORDS = [
    "cough", "fever", "chest pain", "breathlessness", "fatigue", "wheezing",
    "hemoptysis", "sore throat", "chills", "sweats", "myalgia", "body ache",
    "sputum", "opacity", "effusion", "infiltrate", "consolidation",
    "atelectasis", "edema", "nodule"
]

# Severity descriptors
SEVERITY = [
    "mild", "moderate", "severe", "minimal", "small", "large",
    "marked", "patchy", "extensive"
]

# Words that indicate negation
NEGATION_TRIGGERS = [
    "no", "denies", "denied", "without", "negative for", "rules out",
    "rule out", "free of", "absence of", "no evidence of", "clear of"
]

NEGATION_REGEX = re.compile(rf"\b(?:{'|'.join(NEGATION_TRIGGERS)})\b", re.IGNORECASE)
BOUNDARIES_REGEX = re.compile(r"\b(?:but|however|although|except|with|presenting with)\b", re.IGNORECASE)

def clean_text(text):
    """Normalize text case, punctuation, and synonyms."""
    text = text.lower()
    text = re.sub(r"[^\w\s\.\;\n\,\-]", " ", text)
    for term, canonical in SYNONYM_MAP.items():
        text = re.sub(rf"\b{re.escape(term)}\b", canonical, text)
    return re.sub(r"\s+", " ", text).strip()

def is_negated_in_sentence(phrase, sentence):
    """Check if a phrase falls under the scope of a negation word in the sentence."""
    phrase_match = re.search(rf"\b{re.escape(phrase)}\b", sentence)
    if not phrase_match:
        return False
    
    phrase_start = phrase_match.start()
    neg_matches = list(NEGATION_REGEX.finditer(sentence[:phrase_start]))
    if not neg_matches:
        return False
    
    last_neg_pos = neg_matches[-1].end()
    between_text = sentence[last_neg_pos:phrase_start]
    if BOUNDARIES_REGEX.search(between_text):
        return False
    
    return True

def analyze_report(report):
    """Extract diseases, symptoms, severity, and ruled-out conditions from doctor notes."""
    cleaned = clean_text(report)
    sentences = re.split(r"[\.\;\n]+", cleaned)
    
    diseases, negated_diseases = set(), set()
    symptoms, negated_symptoms = set(), set()
    severity = set()

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        for disease, words in DISEASE_KEYWORDS.items():
            for word in words:
                if re.search(rf"\b{re.escape(word)}\b", sentence):
                    if is_negated_in_sentence(word, sentence):
                        negated_diseases.add(disease)
                    else:
                        diseases.add(disease)

        for symptom in SYMPTOM_KEYWORDS:
            if re.search(rf"\b{re.escape(symptom)}\b", sentence):
                if is_negated_in_sentence(symptom, sentence):
                    negated_symptoms.add(symptom)
                else:
                    symptoms.add(symptom)

        for level in SEVERITY:
            if re.search(rf"\b{re.escape(level)}\b", sentence):
                if not is_negated_in_sentence(level, sentence):
                    severity.add(level)

    final_diseases = sorted(list(diseases))
    final_negated_diseases = sorted(list(negated_diseases - diseases))
    final_symptoms = sorted(list(symptoms))
    final_negated_symptoms = sorted(list(negated_symptoms - symptoms))
    final_severity = sorted(list(severity))

    return {
        "Diseases": final_diseases,
        "Symptoms": final_symptoms,
        "Severity": final_severity,
        "Negated_Diseases": final_negated_diseases,
        "Negated_Symptoms": final_negated_symptoms
    }

if __name__ == "__main__":
    print("=" * 60)
    print("Clinical NLP Module Test")
    print("=" * 60)
    
    sample_notes = """
    Patient presents with severe dyspnea and productive cough.
    Denies fever, chest pain, or chills.
    Chest X-ray shows moderate right pleural effusion without evidence of pneumonia.
    Patient has past history of COPD.
    """
    
    res = analyze_report(sample_notes)
    print("\nSample Doctor Notes:")
    print(sample_notes.strip())
    print("\nExtracted NLP Findings:")
    print("Diseases Detected:", res["Diseases"])
    print("Symptoms Extracted:", res["Symptoms"])
    print("Severity Levels:", res["Severity"])
    print("Negated Diseases (Ruled Out):", res["Negated_Diseases"])
    print("Negated Symptoms (Ruled Out):", res["Negated_Symptoms"])