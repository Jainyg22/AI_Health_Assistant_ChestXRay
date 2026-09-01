import os
import random
import numpy as np
import pandas as pd

# ==========================================
# Configuration
# ==========================================

NUM_PER_CLASS = 6000
RANDOM_STATE = 42

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

os.makedirs("data", exist_ok=True)

# ==========================================
# Helper Functions
# ==========================================

def random_binary(prob):
    return int(np.random.rand() < prob)

def clip(value, low, high):
    return max(low, min(high, value))

# ==========================================
# Patient Profiles
# ==========================================

PATIENT_TYPES = {

    "Healthy": 0.30,

    "Respiratory Infection": 0.25,

    "Cardiac": 0.18,

    "Chronic": 0.15,

    "Severe Respiratory": 0.12

}

PROFILE_NAMES = list(PATIENT_TYPES.keys())

PROFILE_PROBS = list(PATIENT_TYPES.values())


def choose_profile():

    return np.random.choice(
        PROFILE_NAMES,
        p=PROFILE_PROBS
    )
# ==========================================
# Patient Generator
# ==========================================

def generate_patient():

    profile = choose_profile()

    # ----------------------------
    # HEALTHY
    # ----------------------------

    if profile == "Healthy":

        age = np.random.randint(18, 55)

        temperature = round(np.random.normal(98.4, 0.4), 1)

        heart_rate = np.random.randint(60, 90)

        respiratory_rate = np.random.randint(12, 18)

        spo2 = np.random.randint(97, 101)

        systolic = np.random.randint(105, 130)

        diastolic = np.random.randint(65, 85)

        bmi = round(np.random.uniform(19, 27), 1)

        smoking = random_binary(0.08)

        diabetes = random_binary(0.05)

        hypertension = random_binary(0.05)

        heart_disease = random_binary(0.02)

        previous_lung_disease = random_binary(0.03)

    # ----------------------------
    # RESPIRATORY INFECTION
    # ----------------------------

    elif profile == "Respiratory Infection":

        age = np.random.randint(20, 70)

        temperature = round(np.random.normal(99.8, 0.7), 1)

        heart_rate = np.random.randint(80, 105)

        respiratory_rate = np.random.randint(18, 24)

        spo2 = np.random.randint(92, 98)

        systolic = np.random.randint(110, 145)

        diastolic = np.random.randint(70, 92)

        bmi = round(np.random.uniform(20, 30), 1)

        smoking = random_binary(0.20)

        diabetes = random_binary(0.12)

        hypertension = random_binary(0.15)

        heart_disease = random_binary(0.05)

        previous_lung_disease = random_binary(0.20)

    # ----------------------------
    # CARDIAC
    # ----------------------------

    elif profile == "Cardiac":

        age = np.random.randint(45, 90)

        temperature = round(np.random.normal(98.7, 0.5), 1)

        heart_rate = np.random.randint(80, 115)

        respiratory_rate = np.random.randint(18, 26)

        spo2 = np.random.randint(90, 97)

        systolic = np.random.randint(145, 180)

        diastolic = np.random.randint(85, 110)

        bmi = round(np.random.uniform(24, 36), 1)

        smoking = random_binary(0.40)

        diabetes = random_binary(0.35)

        hypertension = random_binary(0.75)

        heart_disease = random_binary(0.70)

        previous_lung_disease = random_binary(0.08)

    # ----------------------------
    # CHRONIC
    # ----------------------------

    elif profile == "Chronic":

        age = np.random.randint(40, 90)

        temperature = round(np.random.normal(98.8, 0.5), 1)

        heart_rate = np.random.randint(75, 110)

        respiratory_rate = np.random.randint(18, 26)

        spo2 = np.random.randint(90, 97)

        systolic = np.random.randint(130, 170)

        diastolic = np.random.randint(80, 105)

        bmi = round(np.random.uniform(26, 38), 1)

        smoking = random_binary(0.30)

        diabetes = random_binary(0.70)

        hypertension = random_binary(0.60)

        heart_disease = random_binary(0.30)

        previous_lung_disease = random_binary(0.20)

    # ----------------------------
    # SEVERE RESPIRATORY
    # ----------------------------

    else:

        age = np.random.randint(50, 90)

        temperature = round(np.random.normal(101.2, 0.8), 1)

        heart_rate = np.random.randint(100, 135)

        respiratory_rate = np.random.randint(24, 34)

        spo2 = np.random.randint(82, 91)

        systolic = np.random.randint(120, 170)

        diastolic = np.random.randint(80, 105)

        bmi = round(np.random.uniform(22, 34), 1)

        smoking = random_binary(0.50)

        diabetes = random_binary(0.35)

        hypertension = random_binary(0.45)

        heart_disease = random_binary(0.25)

        previous_lung_disease = random_binary(0.60)

    gender = np.random.randint(0, 2)

    glucose = (
        np.random.randint(150, 240)
        if diabetes
        else np.random.randint(70, 140)
    )

    hemoglobin = round(np.random.uniform(10, 17), 1)

    # ==========================================
    # Symptoms (Profile Based)
    # ==========================================

    if profile == "Healthy":

        fever = random_binary(0.02)
        cough = random_binary(0.03)
        chest_pain = random_binary(0.02)
        fatigue = random_binary(0.08)
        breathlessness = random_binary(0.02)

    elif profile == "Respiratory Infection":

        fever = random_binary(0.75)
        cough = random_binary(0.85)
        chest_pain = random_binary(0.20)
        fatigue = random_binary(0.60)
        breathlessness = random_binary(0.35)

    elif profile == "Cardiac":

        fever = random_binary(0.05)
        cough = random_binary(0.15)
        chest_pain = random_binary(0.75)
        fatigue = random_binary(0.70)
        breathlessness = random_binary(0.60)

    elif profile == "Chronic":

        fever = random_binary(0.08)
        cough = random_binary(0.30)
        chest_pain = random_binary(0.30)
        fatigue = random_binary(0.75)
        breathlessness = random_binary(0.45)

    else:       # Severe Respiratory

        fever = random_binary(0.95)
        cough = random_binary(0.95)
        chest_pain = random_binary(0.45)
        fatigue = random_binary(0.90)
        breathlessness = random_binary(0.95)

    # ==========================================
    # Clinical Risk Score
    # ==========================================

    score = 0

    # Age
    if age >= 75:
        score += 3
    elif age >= 60:
        score += 2
    elif age >= 45:
        score += 1

    # BMI
    if bmi >= 35:
        score += 2
    elif bmi >= 30:
        score += 1

    # Temperature
    if temperature >= 101:
        score += 3
    elif temperature >= 100:
        score += 2
    elif temperature >= 99:
        score += 1

    # Heart Rate
    if heart_rate >= 120:
        score += 3
    elif heart_rate >= 100:
        score += 2
    elif heart_rate >= 90:
        score += 1

    # Respiratory Rate
    if respiratory_rate >= 30:
        score += 3
    elif respiratory_rate >= 24:
        score += 2
    elif respiratory_rate >= 20:
        score += 1

    # Oxygen Saturation (Most Important)
    if spo2 < 88:
        score += 5
    elif spo2 < 92:
        score += 3
    elif spo2 < 95:
        score += 1

    # Blood Pressure
    if systolic >= 170:
        score += 2
    elif systolic >= 150:
        score += 1

    # Diabetes Indicator
    if glucose >= 200:
        score += 2
    elif glucose >= 160:
        score += 1

    # Hemoglobin
    if hemoglobin < 10:
        score += 2
    elif hemoglobin < 12:
        score += 1

    # Medical History
    score += smoking * 1
    score += diabetes * 2
    score += hypertension * 2
    score += heart_disease * 3
    score += previous_lung_disease * 2

    # Symptoms
    score += fever * 2
    score += cough * 1
    score += chest_pain * 2
    score += fatigue * 1
    score += breathlessness * 3

    # ==========================================
    # Clinical Noise
    # ==========================================

    score += np.random.randint(-2, 3)

    score = max(score, 0)

    # 2% measurement noise

    if np.random.rand() < 0.02:

        temperature += np.random.normal(0, 0.5)
        heart_rate += np.random.randint(-8, 8)
        respiratory_rate += np.random.randint(-3, 3)
        spo2 += np.random.randint(-2, 2)

    temperature = round(np.clip(temperature, 96, 104), 1)
    heart_rate = int(np.clip(heart_rate, 50, 150))
    respiratory_rate = int(np.clip(respiratory_rate, 10, 40))
    spo2 = int(np.clip(spo2, 80, 100))

    # ==========================================
    # Risk Label
    # ==========================================

    if score <= 6:
        risk = "Low"

    elif score <= 13:
        risk = "Medium"

    else:
        risk = "High"

    # 1% Label Noise

    if np.random.rand() < 0.01:

        risk = np.random.choice(
            ["Low", "Medium", "High"]
        )

    
    if np.random.rand() < 0.0005:
        print(
            f"{profile:22} | Score={score:2} | Risk={risk:6} | "
            f"SpO2={spo2} | Temp={temperature} | HR={heart_rate} | RR={respiratory_rate}"
        )
    return [
    age,
    gender,
    bmi,
    temperature,
    heart_rate,
    respiratory_rate,
    spo2,
    systolic,
    diastolic,
    glucose,
    hemoglobin,
    smoking,
    diabetes,
    hypertension,
    heart_disease,
    previous_lung_disease,
    fever,
    cough,
    chest_pain,
    fatigue,
    breathlessness,
    risk
]


# ==========================================
# Dataset Generation
# ==========================================

TARGET_PER_CLASS = NUM_PER_CLASS

rows = []
counts = {
    "Low": 0,
    "Medium": 0,
    "High": 0
}

print("=" * 60)
print("Generating Balanced Patient Dataset...")
print("=" * 60)

while min(counts.values()) < TARGET_PER_CLASS:

    patient = generate_patient()
    risk = patient[21]

    if counts[risk] < TARGET_PER_CLASS:
        rows.append(patient)
        counts[risk] += 1

        total = sum(counts.values())

        if total % 1000 == 0:
            print(
                f"Generated: {total}/18000 | "
                f"Low={counts['Low']} "
                f"Medium={counts['Medium']} "
                f"High={counts['High']}"
            )


# ==========================================
# Create DataFrame
# ==========================================

columns = [
    "Age",
    "Gender",
    "BMI",
    "Temperature",
    "HeartRate",
    "RespiratoryRate",
    "SpO2",
    "SystolicBP",
    "DiastolicBP",
    "Glucose",
    "Hemoglobin",
    "Smoking",
    "Diabetes",
    "Hypertension",
    "HeartDisease",
    "PreviousLungDisease",
    "Fever",
    "Cough",
    "ChestPain",
    "Fatigue",
    "Breathlessness",
    "Risk"
]

df = pd.DataFrame(rows, columns=columns)

# Shuffle

df = df.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# Remove duplicates if any

df = df.drop_duplicates()

# Save

df.to_csv(
    "data/patient_dataset.csv",
    index=False
)

print("\n" + "=" * 60)
print("DATASET CREATED SUCCESSFULLY")
print("=" * 60)

print("\nClass Distribution:\n")
print(df["Risk"].value_counts())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nAverage Statistics by Risk:\n")
print(df.groupby("Risk").mean(numeric_only=True))


import matplotlib.pyplot as plt

for col in [
    "Age",
    "Temperature",
    "HeartRate",
    "RespiratoryRate",
    "SpO2"
]:

    df.boxplot(column=col, by="Risk")

    plt.title(col)

    plt.suptitle("")

    plt.show()