import pandas as pd
import numpy as np
import os

np.random.seed(42)

def gen(n, params, label):
    data = {}
    for feat, (low, high) in params.items():
        data[feat] = np.random.uniform(low, high, n)
    data["Diagnosis"] = label
    return pd.DataFrame(data)

features = ['WBC','LYMp','NEUTp','LYMn','NEUTn',
            'RBC','HGB','HCT','MCV','MCH','MCHC','PLT','PDW','PCT']

classes = {

    # ── Healthy ───────────────────────────────────────────────
    "Healthy": {
        "WBC"  : (4.5,  11.0),
        "LYMp" : (20.0, 40.0),
        "NEUTp": (50.0, 70.0),
        "LYMn" : (1.0,  4.8),
        "NEUTn": (1.8,  7.7),
        "RBC"  : (4.5,  5.9),
        "HGB"  : (13.0, 17.0),
        "HCT"  : (38.0, 52.0),
        "MCV"  : (80.0, 100.0),
        "MCH"  : (27.0, 33.0),
        "MCHC" : (32.0, 36.0),
        "PLT"  : (150,  400),
        "PDW"  : (9.0,  17.0),
        "PCT"  : (0.10, 0.50),
    },

    # ── Iron Deficiency ───────────────────────────────────────
    "Iron deficiency anemia": {
        "WBC"  : (5.0,  10.0),
        "LYMp" : (20.0, 35.0),
        "NEUTp": (55.0, 70.0),
        "LYMn" : (1.0,  3.5),
        "NEUTn": (2.0,  6.0),
        "RBC"  : (3.0,  4.4),
        "HGB"  : (6.0,  11.0),
        "HCT"  : (20.0, 35.0),
        "MCV"  : (50.0, 79.0),
        "MCH"  : (14.0, 26.0),
        "MCHC" : (24.0, 31.0),
        "PLT"  : (150,  450),
        "PDW"  : (13.0, 20.0),
        "PCT"  : (0.10, 0.25),
    },

    # ── Macrocytic ────────────────────────────────────────────
    "Macrocytic anemia": {
        "WBC"  : (3.0,  7.0),
        "LYMp" : (18.0, 30.0),
        "NEUTp": (55.0, 72.0),
        "LYMn" : (0.8,  3.0),
        "NEUTn": (1.5,  5.0),
        "RBC"  : (2.0,  3.8),
        "HGB"  : (6.0,  11.0),
        "HCT"  : (18.0, 32.0),
        "MCV"  : (100,  135),
        "MCH"  : (33.0, 48.0),
        "MCHC" : (30.0, 35.0),
        "PLT"  : (80,   200),
        "PDW"  : (13.0, 18.0),
        "PCT"  : (0.08, 0.20),
    },

    # ── Normocytic Hypochromic ────────────────────────────────
    "Normocytic hypochromic anemia": {
        "WBC"  : (5.0,  10.0),
        "LYMp" : (20.0, 35.0),
        "NEUTp": (55.0, 75.0),
        "LYMn" : (1.0,  3.5),
        "NEUTn": (2.0,  6.0),
        "RBC"  : (3.5,  4.8),
        "HGB"  : (8.0,  12.0),
        "HCT"  : (25.0, 38.0),
        "MCV"  : (80.0, 100.0),
        "MCH"  : (32.0, 42.0),
        "MCHC" : (28.0, 32.0),
        "PLT"  : (150,  350),
        "PDW"  : (12.0, 16.0),
        "PCT"  : (0.15, 0.35),
    },

    # ── Normocytic Normochromic ───────────────────────────────
    "Normocytic normochromic anemia": {
        "WBC"  : (4.5,  9.0),
        "LYMp" : (20.0, 35.0),
        "NEUTp": (55.0, 70.0),
        "LYMn" : (1.0,  3.5),
        "NEUTn": (2.0,  5.5),
        "RBC"  : (3.2,  4.5),
        "HGB"  : (8.0,  12.0),
        "HCT"  : (25.0, 38.0),
        "MCV"  : (80.0, 100.0),
        "MCH"  : (27.0, 33.0),
        "MCHC" : (32.0, 36.0),
        "PLT"  : (150,  380),
        "PDW"  : (9.0,  15.0),
        "PCT"  : (0.15, 0.40),
    },

    # ── Other Microcytic ──────────────────────────────────────
    "Other microcytic anemia": {
        "WBC"  : (5.0,  10.0),
        "LYMp" : (20.0, 35.0),
        "NEUTp": (55.0, 72.0),
        "LYMn" : (1.0,  3.5),
        "NEUTn": (2.0,  6.0),
        "RBC"  : (3.8,  5.2),
        "HGB"  : (9.0,  13.0),
        "HCT"  : (28.0, 42.0),
        "MCV"  : (55.0, 79.0),
        "MCH"  : (24.0, 30.0),
        "MCHC" : (30.0, 35.0),
        "PLT"  : (150,  350),
        "PDW"  : (13.0, 18.0),
        "PCT"  : (0.10, 0.25),
    },

    # ── Thrombocytopenia ──────────────────────────────────────
    # Key: PLT very low, PCT very low, WBC normal
    "Thrombocytopenia": {
        "WBC"  : (4.0,  8.0),
        "LYMp" : (20.0, 35.0),
        "NEUTp": (55.0, 75.0),
        "LYMn" : (1.0,  3.0),
        "NEUTn": (2.0,  5.0),
        "RBC"  : (4.2,  5.5),
        "HGB"  : (12.0, 16.0),
        "HCT"  : (36.0, 50.0),
        "MCV"  : (82.0, 105.0),
        "MCH"  : (26.0, 32.0),
        "MCHC" : (31.0, 35.0),
        "PLT"  : (10,   90),     # very low
        "PDW"  : (15.0, 20.0),   # high
        "PCT"  : (0.01, 0.08),   # very low
    },

    # ── Leukemia ──────────────────────────────────────────────
    # Key: WBC high, LYMp very high, LYMn very high
    # HGB low, PLT normal
    "Leukemia": {
        "WBC"  : (12.0, 30.0),   # very high
        "LYMp" : (45.0, 80.0),   # very high ← key feature
        "NEUTp": (15.0, 40.0),   # low
        "LYMn" : (5.0,  15.0),   # very high ← key feature
        "NEUTn": (2.0,  8.0),
        "RBC"  : (2.5,  4.5),    # low
        "HGB"  : (7.0,  12.0),   # low
        "HCT"  : (22.0, 38.0),   # low
        "MCV"  : (82.0, 95.0),
        "MCH"  : (26.0, 30.0),
        "MCHC" : (30.0, 34.0),
        "PLT"  : (150,  350),    # normal
        "PDW"  : (12.0, 16.0),
        "PCT"  : (0.15, 0.35),
    },

    # ── Leukemia with Thrombocytopenia ────────────────────────
    # Key: WBC high, LYMp high, PLT very low, PCT very low
    "Leukemia with thrombocytopenia": {
        "WBC"  : (10.0, 25.0),   # high
        "LYMp" : (40.0, 75.0),   # high ← key feature
        "NEUTp": (15.0, 42.0),   # low
        "LYMn" : (4.0,  12.0),   # high ← key feature
        "NEUTn": (2.0,  8.0),
        "RBC"  : (2.5,  4.5),    # low
        "HGB"  : (7.0,  13.0),   # low
        "HCT"  : (22.0, 40.0),
        "MCV"  : (82.0, 95.0),
        "MCH"  : (26.0, 30.0),
        "MCHC" : (30.0, 34.0),
        "PLT"  : (10,   120),    # very low ← key feature
        "PDW"  : (13.0, 18.0),
        "PCT"  : (0.01, 0.10),   # very low ← key feature
    },
}

# Generate 500 samples per class
dfs = []
for label, params in classes.items():
    dfs.append(gen(500, params, label))

df = pd.concat(dfs, ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

os.makedirs("data", exist_ok=True)
df.to_csv("data/anemia.csv", index=False)

print(f"✅ Dataset: {df.shape}")
print(df["Diagnosis"].value_counts())
print("\n✅ Saved to data/anemia.csv!")