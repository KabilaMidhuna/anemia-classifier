import pandas as pd
import joblib
import numpy as np

model  = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
le     = joblib.load("models/label_encoder.pkl")

feature_names = ['WBC','LYMp','NEUTp','LYMn','NEUTn',
                 'RBC','HGB','HCT','MCV','MCH','MCHC','PLT','PDW','PCT']

# Check dataset distribution
df = pd.read_csv("data/anemia.csv")
print("📊 Dataset Distribution:")
print(df["Diagnosis"].value_counts())

# Check Leukemia samples
print("\n📊 Leukemia Average Values:")
leuk = df[df["Diagnosis"] == "Leukemia"]
print(leuk[feature_names].mean().round(2))

print("\n📊 Leukemia+Thrombo Average Values:")
lt = df[df["Diagnosis"] == "Leukemia with thrombocytopenia"]
print(lt[feature_names].mean().round(2))

# Test prediction
values = {
    'WBC'  : 14.8, 'LYMp' : 48.0, 'NEUTp': 42.0,
    'LYMn' : 7.1,  'NEUTn': 3.8,  'RBC'  : 3.9,
    'HGB'  : 10.9, 'HCT'  : 33.0, 'MCV'  : 87.0,
    'MCH'  : 28.2, 'MCHC' : 33.5, 'PLT'  : 110.0,
    'PDW'  : 16.8, 'PCT'  : 0.09
}

features    = [values[f] for f in feature_names]
features_df = pd.DataFrame([features], columns=feature_names)
scaled      = scaler.transform(features_df)
proba       = model.predict_proba(scaled)[0]

print("\n📊 Prediction Probabilities:")
print("="*55)
for cls, prob in sorted(zip(le.classes_, proba),
                        key=lambda x: x[1], reverse=True):
    bar = "█" * int(prob * 40)
    print(f"  {cls:35s} {prob*100:5.1f}%  {bar}")
print("="*55)