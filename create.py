import pandas as pd
import joblib
import numpy as np

model  = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
le     = joblib.load("models/label_encoder.pkl")

feature_names = ['WBC','LYMp','NEUTp','LYMn','NEUTn',
                 'RBC','HGB','HCT','MCV','MCH','MCHC','PLT','PDW','PCT']

# Check actual data averages per class
df = pd.read_csv("data/anemia.csv")
print("📊 Actual Average Values Per Class:")
print("="*80)
print(df.groupby("Diagnosis")[feature_names].mean().round(2).to_string())
print("="*80)