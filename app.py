from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# ── Load Model ────────────────────────────────────────────────
model   = joblib.load("models/best_model.pkl")
scaler  = joblib.load("models/scaler.pkl")
le      = joblib.load("models/label_encoder.pkl")

# ── Food Recommendations ──────────────────────────────────────
recommendations = {
    "Healthy": {
        "description" : "No anemia detected. You are healthy!",
        "severity"    : "None",
        "eat"         : [
            "Brown Rice (Karuppu Arisi)",
            "Fruits & Vegetables",
            "Milk (Paal)",
            "Eggs (Muttai)",
            "Lentils (Paruppu)",
            "Nuts & Seeds"
        ],
        "avoid"       : [
            "Junk food",
            "Excess sugar",
            "Processed foods"
        ],
        "supplements" : ["Multivitamin (optional)"],
        "advice"      : "Maintain a balanced diet and exercise regularly."
    },
    "Iron deficiency anemia": {
        "description" : "Low iron levels causing small red blood cells.",
        "severity"    : "Moderate",
        "eat"         : [
            "Spinach (Palak / Keerai)",
            "Beetroot (Beetroot Poriyal)",
            "Pomegranate (Mathalam Pazham)",
            "Dates (Pericham Pazham)",
            "Jaggery (Vellam)",
            "Drumstick Leaves (Murungai Keerai)",
            "Sesame Seeds (Ellu)",
            "Horse Gram (Kollu)",
            "Ragi (Kezhvaragu)",
            "Chicken Liver (Kozhi Eral)",
            "Kidney Beans (Rajma)",
            "Amla (Nellikai)"
        ],
        "avoid"       : [
            "Tea & Coffee (blocks iron absorption)",
            "Milk with iron rich meals",
            "Excess calcium foods with iron meals"
        ],
        "supplements" : [
            "Ferrous Sulphate 200mg",
            "Vitamin C tablet (increases iron absorption)"
        ],
        "advice"      : "Consume Vitamin C rich foods along with iron rich foods to improve absorption. Consult a doctor if Hemoglobin is below 8 g/dL."
    },
    "Macrocytic anemia": {
        "description" : "Large red blood cells due to B12 or Folate deficiency.",
        "severity"    : "Moderate",
        "eat"         : [
            "Eggs (Muttai)",
            "Milk (Paal)",
            "Curd (Thayir)",
            "Paneer",
            "Chicken (Kozhi)",
            "Fish (Meen) — Salmon, Tuna",
            "Banana (Vazhai Pazham)",
            "Lentils (Paruppu)",
            "Spinach (Keerai)",
            "Broccoli",
            "Sunflower Seeds (Suryakanthi Vidhai)",
            "Fortified cereals"
        ],
        "avoid"       : [
            "Alcohol",
            "Raw egg whites",
            "Excess heat cooking (destroys B12)"
        ],
        "supplements" : [
            "Vitamin B12 1000mcg",
            "Folic Acid 5mg"
        ],
        "advice"      : "Get B12 and Folate blood levels tested. Vegetarians are at higher risk of B12 deficiency."
    },
    "Normocytic hypochromic anemia": {
        "description" : "Normal size but pale red blood cells.",
        "severity"    : "Moderate",
        "eat"         : [
            "Mutton (Aatu Iraichu)",
            "Chicken (Kozhi)",
            "Fish (Meen)",
            "Eggs (Muttai)",
            "Tofu",
            "Pumpkin Seeds (Poosanikai Vidhai)",
            "Watermelon (Tharbuzam)",
            "Tomatoes (Thakkali)",
            "Bell Peppers (Kudamilagai)",
            "Dark Chocolate"
        ],
        "avoid"       : [
            "Processed foods",
            "Excess sugar",
            "Alcohol"
        ],
        "supplements" : [
            "Iron + B12 combined supplement",
            "Multivitamin"
        ],
        "advice"      : "Follow up with doctor for further blood tests to identify root cause."
    },
    "Normocytic normochromic anemia": {
        "description" : "Normal red blood cells but reduced in count.",
        "severity"    : "Mild",
        "eat"         : [
            "Brown Rice (Karuppu Arisi)",
            "Sweet Potato (Sakkaravalli Kizhangu)",
            "Coconut Water (Thengai Neer)",
            "Papaya (Pappali)",
            "Guava (Koiya Pazham)",
            "Green Peas (Pattani)",
            "Almonds (Badam)",
            "Walnuts (Akrottu)",
            "Oats",
            "Turmeric Milk (Manjal Paal)"
        ],
        "avoid"       : [
            "Junk food",
            "Oily fried foods",
            "Excess salt"
        ],
        "supplements" : [
            "Multivitamin",
            "Iron supplement if advised by doctor"
        ],
        "advice"      : "Stay hydrated and maintain a balanced diet. Follow up with doctor regularly."
    },
    "Thrombocytopenia": {
        "description" : "Low platelet count affecting blood clotting.",
        "severity"    : "High",
        "eat"         : [
            "Papaya Leaf Juice (Pappali Ilai Juice)",
            "Papaya (Pappali Pazham)",
            "Pomegranate Juice (Mathalam Juice)",
            "Pumpkin (Poosanikai)",
            "Raisins (Kismis)",
            "Lean Meat (Kozhi / Meen)",
            "Milk (Paal)",
            "Spinach (Keerai)",
            "Wheatgrass Juice",
            "Giloy Juice"
        ],
        "avoid"       : [
            "Alcohol",
            "Aspirin / Ibuprofen",
            "Processed meats",
            "Excess garlic & ginger"
        ],
        "supplements" : [
            "Vitamin K",
            "Vitamin C",
            "Folic Acid"
        ],
        "advice"      : "Seek immediate medical attention if platelet count drops below 50,000. Avoid injury risk activities."
    },
    "Other microcytic anemia": {
        "description" : "Small red blood cells due to various causes.",
        "severity"    : "Moderate",
        "eat"         : [
            "Ragi (Finger Millet / Kezhvaragu)",
            "Horse Gram (Kollu)",
            "Green Moong Dal",
            "Curry Leaves (Karuvepillai)",
            "Moringa (Murungai Keerai)",
            "Tamarind (Puli)",
            "Black Sesame (Karuppu Ellu)",
            "Figs (Anjeer)",
            "Flax Seeds (Ali Vidhai)",
            "Amaranth (Thandukeerai)"
        ],
        "avoid"       : [
            "Tea immediately after meals",
            "Excess dairy with iron rich meals"
        ],
        "supplements" : [
            "Iron supplement",
            "Vitamin C"
        ],
        "advice"      : "Consult doctor for thalassemia screening. Avoid self medication."
    },
    "Leukemia": {
        "description" : "Cancer of blood forming tissues.",
        "severity"    : "Critical",
        "eat"         : [
            "Turmeric (Manjal) — anti-inflammatory",
            "Ginger (Inji)",
            "Green Tea",
            "Broccoli",
            "Blueberries",
            "Garlic (Poondu)",
            "Tomatoes (Thakkali)",
            "Carrots (Carrot)",
            "Whole grains",
            "Lentils (Paruppu)"
        ],
        "avoid"       : [
            "Raw / undercooked meat",
            "Unpasteurized dairy",
            "Raw sprouts",
            "Grapefruit"
        ],
        "supplements" : [
            "As prescribed by oncologist only"
        ],
        "advice"      : "⚠️ URGENT: Leukemia requires immediate medical attention. Please consult an oncologist immediately. These food suggestions only support treatment."
    },
    "Leukemia with thrombocytopenia": {
        "description" : "Leukemia combined with low platelet count.",
        "severity"    : "Critical",
        "eat"         : [
            "Soft cooked vegetables",
            "Well cooked lean meat",
            "Pasteurized dairy products",
            "Cooked lentils (Paruppu)",
            "Banana (Vazhai Pazham)",
            "Papaya (Pappali)",
            "Turmeric Milk (Manjal Paal)"
        ],
        "avoid"       : [
            "Raw fruits & vegetables",
            "Alcohol",
            "Aspirin / Ibuprofen",
            "Processed meats",
            "Unpasteurized products"
        ],
        "supplements" : [
            "As prescribed by oncologist only"
        ],
        "advice"      : "⚠️ CRITICAL: Requires immediate hospitalization and oncologist consultation. Do not delay treatment."
    }
}

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        import pandas as pd

        feature_names = ['WBC','LYMp','NEUTp','LYMn','NEUTn',
                         'RBC','HGB','HCT','MCV','MCH','MCHC','PLT','PDW','PCT']

        # Get form values
        features = [
            float(request.form["WBC"]),
            float(request.form["LYMp"]),
            float(request.form["NEUTp"]),
            float(request.form["LYMn"]),
            float(request.form["NEUTn"]),
            float(request.form["RBC"]),
            float(request.form["HGB"]),
            float(request.form["HCT"]),
            float(request.form["MCV"]),
            float(request.form["MCH"]),
            float(request.form["MCHC"]),
            float(request.form["PLT"]),
            float(request.form["PDW"]),
            float(request.form["PCT"]),
        ]

        # Create DataFrame with feature names
        features_df     = pd.DataFrame([features], columns=feature_names)
        features_scaled = scaler.transform(features_df)

        pred_encoded = model.predict(features_scaled)[0]
        pred_proba   = model.predict_proba(features_scaled)[0]
        pred_label   = le.inverse_transform([pred_encoded])[0]
        confidence   = round(max(pred_proba) * 100, 2)

        rec = recommendations.get(pred_label, recommendations["Healthy"])

        return render_template("index.html",
            prediction  = pred_label,
            confidence  = confidence,
            description = rec["description"],
            severity    = rec["severity"],
            eat         = rec["eat"],
            avoid       = rec["avoid"],
            supplements = rec["supplements"],
            advice      = rec["advice"]
        )

    except Exception as e:
        return render_template("index.html", error=str(e))
if __name__ == "__main__":
    app.run(debug=True)