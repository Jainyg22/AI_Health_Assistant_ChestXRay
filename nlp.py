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
    "free of", "absence of", "no evidence of", "clear of", "not"
]

# Words that indicate clinical uncertainty
UNCERTAINTY_TRIGGERS = [
    "possible", "possibly", "probable", "probably", "suspected", "suspect",
    "likely", "unlikely", "may have", "might have", "could be", "questionable",
    "cannot exclude", "cannot rule out", "rule out", "equivocal", "uncertain",
    "differential"
]

# Words/phrases that indicate historical temporality
HISTORICAL_TRIGGERS = [
    "last year", "years ago", "months ago", "weeks ago", "past history",
    "history of", "hx of", "previous", "previously", "prior", "resolved",
    "remote", "former", "in childhood", "childhood"
]

# Words/phrases that indicate family-member experiencer
FAMILY_TRIGGERS = [
    "family history", "fhx", "mother", "father", "sister", "brother",
    "parent", "parents", "sibling", "grandparent", "aunt", "uncle",
    "relative", "family member"
]

NEGATION_REGEX = re.compile(rf"\b(?:{'|'.join(NEGATION_TRIGGERS)})\b", re.IGNORECASE)
UNCERTAINTY_REGEX = re.compile(rf"\b(?:{'|'.join(UNCERTAINTY_TRIGGERS)})\b", re.IGNORECASE)
HISTORICAL_REGEX = re.compile(
    rf"\b(?:{'|'.join(HISTORICAL_TRIGGERS)})\b|\b(?:in\s+(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)
FAMILY_REGEX = re.compile(rf"\b(?:{'|'.join(FAMILY_TRIGGERS)})\b", re.IGNORECASE)
BOUNDARIES_REGEX = re.compile(r"\b(?:but|however|although|except|with|presenting with)\b", re.IGNORECASE)
CLAUSE_SPLIT_REGEX = re.compile(r"\b(?:but|however|although|whereas|except)\b|;", re.IGNORECASE)

_SPACY_NLP = None


def _get_spacy_nlp():
    """Load spaCy English model lazily with a blank-English sentencizer fallback."""
    global _SPACY_NLP
    if _SPACY_NLP is None:
        try:
            import spacy
            try:
                _SPACY_NLP = spacy.load("en_core_web_sm")
            except OSError:
                _SPACY_NLP = spacy.blank("en")
                if "sentencizer" not in _SPACY_NLP.pipe_names:
                    _SPACY_NLP.add_pipe("sentencizer")
        except ImportError:
            _SPACY_NLP = False
    return _SPACY_NLP if _SPACY_NLP is not False else None


def clean_text(text):
    """Normalize text case, punctuation, and synonyms."""
    text = str(text).lower()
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


def analyze_report_baseline(report):
    """Baseline rule-based extraction preserved for benchmark comparison."""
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


def _segment_sentences(text):
    """Split raw clinical text into original sentences using spaCy when available."""
    if not text or not str(text).strip():
        return []
    nlp_model = _get_spacy_nlp()
    if nlp_model is not None:
        doc = nlp_model(str(text))
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        if sentences:
            return sentences
    return [s.strip() for s in re.split(r"[\.\n]+", str(text)) if s.strip()]


def _clause_tokens_lemmas(clause_text):
    """Return normalized text and lemma-normalized text for a clause using spaCy."""
    nlp_model = _get_spacy_nlp()
    norm_clause = clean_text(clause_text)
    if nlp_model is None:
        return norm_clause, norm_clause, False

    doc = nlp_model(clause_text)
    lemmas = [tok.lemma_.lower() for tok in doc if not tok.is_space]
    lemma_text = clean_text(" ".join(lemmas))
    has_past_had = any(
        tok.lemma_.lower() == "have" and tok.tag_ in {"VBD", "VBN"}
        for tok in doc
    )
    return norm_clause, lemma_text, has_past_had


def _detect_status(phrase, norm_clause):
    """Determine 'absent', 'uncertain', or 'present' status for a phrase within a clause."""
    match = re.search(rf"\b{re.escape(phrase)}\b", norm_clause)
    if not match:
        return "present"
    prefix = norm_clause[:match.start()]
    # Check uncertainty before negation for phrases like 'rule out' / 'cannot exclude'
    if UNCERTAINTY_REGEX.search(prefix) or UNCERTAINTY_REGEX.search(norm_clause):
        # Explicit 'no evidence of' / 'negative for' / 'free of' / 'denies' overrides generic uncertainty
        if re.search(r"\b(?:no|denies|denied|without|negative for|free of|absence of|no evidence of|clear of)\b", prefix):
            return "absent"
        return "uncertain"
    if is_negated_in_sentence(phrase, norm_clause):
        return "absent"
    return "present"


def _detect_temporality(norm_clause, has_past_had):
    """Determine 'historical' or 'current' temporality."""
    if HISTORICAL_REGEX.search(norm_clause) or has_past_had:
        return "historical"
    return "current"


def _detect_experiencer(norm_clause):
    """Determine 'family' or 'patient' experiencer."""
    if FAMILY_REGEX.search(norm_clause):
        return "family"
    return "patient"


def _extract_clause_severity(norm_clause):
    """Extract explicit severity descriptors present in the clause."""
    found = []
    for level in SEVERITY:
        if re.search(rf"\b{re.escape(level)}\b", norm_clause) and not is_negated_in_sentence(level, norm_clause):
            found.append(level)
    return ", ".join(found) if found else None


def analyze_report(report):
    """Extract structured clinical entities with status, temporality, experiencer, severity, and evidence."""
    if not report or not str(report).strip():
        return {
            "Diseases": [],
            "Symptoms": [],
            "Severity": [],
            "Negated_Diseases": [],
            "Negated_Symptoms": [],
            "Uncertain_Findings": [],
            "Historical_Findings": [],
            "Family_History": [],
            "Entities": [],
        }

    entities = []
    seen_keys = set()

    diseases_present, negated_diseases = set(), set()
    symptoms_present, negated_symptoms = set(), set()
    severity_present = set()
    uncertain_findings, historical_findings, family_history = set(), set(), set()

    # Track words already matched as Diseases in the same clause to avoid double-counting
    # overlapping radiology terms (e.g., effusion -> Pleural Effusion)
    for sentence in _segment_sentences(report):
        clauses = [c.strip() for c in CLAUSE_SPLIT_REGEX.split(sentence) if c.strip()]
        for clause in clauses:
            norm_clause, lemma_clause, has_past_had = _clause_tokens_lemmas(clause)
            temporality = _detect_temporality(norm_clause, has_past_had)
            experiencer = _detect_experiencer(norm_clause)
            clause_severity = _extract_clause_severity(norm_clause)

            matched_disease_words = set()

            for disease, words in DISEASE_KEYWORDS.items():
                for word in words:
                    in_norm = re.search(rf"\b{re.escape(word)}\b", norm_clause) is not None
                    in_lemma = re.search(rf"\b{re.escape(word)}\b", lemma_clause) is not None
                    if not (in_norm or in_lemma):
                        continue
                    target_text = norm_clause if in_norm else lemma_clause
                    status = _detect_status(word, target_text)
                    matched_disease_words.add(word)

                    key = (disease, "Disease", status, temporality, experiencer, sentence)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        entities.append({
                            "entity": disease,
                            "entity_type": "Disease",
                            "status": status,
                            "temporality": temporality,
                            "experiencer": experiencer,
                            "severity": clause_severity,
                            "evidence": sentence,
                        })

                    if experiencer == "family":
                        family_history.add(disease)
                    elif temporality == "historical":
                        historical_findings.add(disease)
                    elif status == "uncertain":
                        uncertain_findings.add(disease)
                    elif status == "absent":
                        negated_diseases.add(disease)
                    else:
                        diseases_present.add(disease)
                        if clause_severity:
                            for lvl in clause_severity.split(", "):
                                severity_present.add(lvl)
                    break

            for symptom in SYMPTOM_KEYWORDS:
                if symptom in matched_disease_words:
                    continue
                in_norm = re.search(rf"\b{re.escape(symptom)}\b", norm_clause) is not None
                in_lemma = re.search(rf"\b{re.escape(symptom)}\b", lemma_clause) is not None
                if not (in_norm or in_lemma):
                    continue
                target_text = norm_clause if in_norm else lemma_clause
                status = _detect_status(symptom, target_text)

                key = (symptom, "Symptom", status, temporality, experiencer, sentence)
                if key not in seen_keys:
                    seen_keys.add(key)
                    entities.append({
                        "entity": symptom,
                        "entity_type": "Symptom",
                        "status": status,
                        "temporality": temporality,
                        "experiencer": experiencer,
                        "severity": clause_severity,
                        "evidence": sentence,
                    })

                if experiencer == "family":
                    family_history.add(symptom)
                elif temporality == "historical":
                    historical_findings.add(symptom)
                elif status == "uncertain":
                    uncertain_findings.add(symptom)
                elif status == "absent":
                    negated_symptoms.add(symptom)
                else:
                    symptoms_present.add(symptom)
                    if clause_severity:
                        for lvl in clause_severity.split(", "):
                            severity_present.add(lvl)

    # Also capture standalone severity for backward compatibility with active findings
    if not severity_present and (diseases_present or symptoms_present):
        for sentence in _segment_sentences(report):
            norm_s = clean_text(sentence)
            for level in SEVERITY:
                if re.search(rf"\b{re.escape(level)}\b", norm_s) and not is_negated_in_sentence(level, norm_s):
                    severity_present.add(level)

    return {
        "Diseases": sorted(diseases_present),
        "Symptoms": sorted(symptoms_present),
        "Severity": sorted(severity_present),
        "Negated_Diseases": sorted(negated_diseases - diseases_present),
        "Negated_Symptoms": sorted(negated_symptoms - symptoms_present),
        "Uncertain_Findings": sorted(uncertain_findings),
        "Historical_Findings": sorted(historical_findings),
        "Family_History": sorted(family_history),
        "Entities": entities,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Clinical NLP Module Test")
    print("=" * 60)

    sample_notes = """
    Patient presents with severe dyspnea and productive cough.
    Denies fever, chest pain, or chills.
    Chest X-ray shows moderate right pleural effusion without evidence of pneumonia.
    Patient had pneumonia last year. Family history of COPD.
    """

    res = analyze_report(sample_notes)
    print("\nExtracted Structured Entities:")
    for ent in res["Entities"]:
        print(" ", ent)
