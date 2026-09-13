from flask import Flask, render_template, request, send_file, jsonify
import joblib
import numpy as np
import pandas as pd
import shap
import os
import io
import csv

app = Flask(__name__)

# ── Load Model ────────────────────────────────────────────────
model  = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
le     = joblib.load("models/label_encoder.pkl")

# ── SHAP Explainer ────────────────────────────────────────────
explainer = shap.TreeExplainer(model)
print("✅ SHAP Explainer ready!")

# ── Feature Names ─────────────────────────────────────────────
feature_names = ['WBC','LYMp','NEUTp','LYMn','NEUTn',
                 'RBC','HGB','HCT','MCV','MCH','MCHC','PLT','PDW','PCT']

# ── Recommendations ───────────────────────────────────────────
recommendations = {
    "Healthy": {
        "description" : "No anemia detected. You are healthy!",
        "severity"    : "None",
        "eat"         : ["Brown Rice (Karuppu Arisi)","Fruits & Vegetables","Milk (Paal)","Eggs (Muttai)","Lentils (Paruppu)","Nuts & Seeds"],
        "avoid"       : ["Junk food","Excess sugar","Processed foods"],
        "supplements" : ["Multivitamin (optional)"],
        "advice"      : "Maintain a balanced diet and exercise regularly."
    },
    "Iron deficiency anemia": {
        "description" : "Low iron levels causing small red blood cells.",
        "severity"    : "Moderate",
        "eat"         : ["Spinach (Palak / Keerai)","Beetroot (Beetroot Poriyal)","Pomegranate (Mathalam Pazham)","Dates (Pericham Pazham)","Jaggery (Vellam)","Drumstick Leaves (Murungai Keerai)","Sesame Seeds (Ellu)","Horse Gram (Kollu)","Ragi (Kezhvaragu)","Chicken Liver (Kozhi Eral)","Kidney Beans (Rajma)","Amla (Nellikai)"],
        "avoid"       : ["Tea & Coffee (blocks iron absorption)","Milk with iron rich meals","Excess calcium foods with iron meals"],
        "supplements" : ["Ferrous Sulphate 200mg","Vitamin C tablet (increases iron absorption)"],
        "advice"      : "Consume Vitamin C rich foods along with iron rich foods to improve absorption. Consult a doctor if Hemoglobin is below 8 g/dL."
    },
    "Macrocytic anemia": {
        "description" : "Large red blood cells due to B12 or Folate deficiency.",
        "severity"    : "Moderate",
        "eat"         : ["Eggs (Muttai)","Milk (Paal)","Curd (Thayir)","Paneer","Chicken (Kozhi)","Fish (Meen)","Banana (Vazhai Pazham)","Lentils (Paruppu)","Spinach (Keerai)","Broccoli","Sunflower Seeds","Fortified cereals"],
        "avoid"       : ["Alcohol","Raw egg whites","Excess heat cooking"],
        "supplements" : ["Vitamin B12 1000mcg","Folic Acid 5mg"],
        "advice"      : "Get B12 and Folate blood levels tested. Vegetarians are at higher risk of B12 deficiency."
    },
    "Normocytic hypochromic anemia": {
        "description" : "Normal size but pale red blood cells.",
        "severity"    : "Moderate",
        "eat"         : ["Mutton (Aatu Iraichu)","Chicken (Kozhi)","Fish (Meen)","Eggs (Muttai)","Tofu","Pumpkin Seeds","Watermelon (Tharbuzam)","Tomatoes (Thakkali)","Bell Peppers (Kudamilagai)","Dark Chocolate"],
        "avoid"       : ["Processed foods","Excess sugar","Alcohol"],
        "supplements" : ["Iron + B12 combined supplement","Multivitamin"],
        "advice"      : "Follow up with doctor for further blood tests to identify root cause."
    },
    "Normocytic normochromic anemia": {
        "description" : "Normal red blood cells but reduced in count.",
        "severity"    : "Mild",
        "eat"         : ["Brown Rice (Karuppu Arisi)","Sweet Potato (Sakkaravalli Kizhangu)","Coconut Water (Thengai Neer)","Papaya (Pappali)","Guava (Koiya Pazham)","Green Peas (Pattani)","Almonds (Badam)","Walnuts (Akrottu)","Oats","Turmeric Milk (Manjal Paal)"],
        "avoid"       : ["Junk food","Oily fried foods","Excess salt"],
        "supplements" : ["Multivitamin","Iron supplement if advised by doctor"],
        "advice"      : "Stay hydrated and maintain a balanced diet. Follow up with doctor regularly."
    },
    "Thrombocytopenia": {
        "description" : "Low platelet count affecting blood clotting.",
        "severity"    : "High",
        "eat"         : ["Papaya Leaf Juice (Pappali Ilai Juice)","Papaya (Pappali Pazham)","Pomegranate Juice","Pumpkin (Poosanikai)","Raisins (Kismis)","Lean Meat (Kozhi / Meen)","Milk (Paal)","Spinach (Keerai)","Wheatgrass Juice","Giloy Juice"],
        "avoid"       : ["Alcohol","Aspirin / Ibuprofen","Processed meats","Excess garlic & ginger"],
        "supplements" : ["Vitamin K","Vitamin C","Folic Acid"],
        "advice"      : "Seek immediate medical attention if platelet count drops below 50,000."
    },
    "Other microcytic anemia": {
        "description" : "Small red blood cells due to various causes.",
        "severity"    : "Moderate",
        "eat"         : ["Ragi (Kezhvaragu)","Horse Gram (Kollu)","Green Moong Dal","Curry Leaves (Karuvepillai)","Moringa (Murungai Keerai)","Tamarind (Puli)","Black Sesame (Karuppu Ellu)","Figs (Anjeer)","Flax Seeds (Ali Vidhai)","Amaranth (Thandukeerai)"],
        "avoid"       : ["Tea immediately after meals","Excess dairy with iron rich meals"],
        "supplements" : ["Iron supplement","Vitamin C"],
        "advice"      : "Consult doctor for thalassemia screening. Avoid self medication."
    },
    "Leukemia": {
        "description" : "Cancer of blood forming tissues.",
        "severity"    : "Critical",
        "eat"         : ["Turmeric (Manjal)","Ginger (Inji)","Green Tea","Broccoli","Blueberries","Garlic (Poondu)","Tomatoes (Thakkali)","Carrots","Whole grains","Lentils (Paruppu)"],
        "avoid"       : ["Raw / undercooked meat","Unpasteurized dairy","Raw sprouts","Grapefruit"],
        "supplements" : ["As prescribed by oncologist only"],
        "advice"      : "URGENT: Leukemia requires immediate medical attention. Please consult an oncologist immediately."
    },
    "Leukemia with thrombocytopenia": {
        "description" : "Leukemia combined with low platelet count.",
        "severity"    : "Critical",
        "eat"         : ["Soft cooked vegetables","Well cooked lean meat","Pasteurized dairy","Cooked lentils (Paruppu)","Banana (Vazhai Pazham)","Papaya (Pappali)","Turmeric Milk (Manjal Paal)"],
        "avoid"       : ["Raw fruits & vegetables","Alcohol","Aspirin / Ibuprofen","Processed meats","Unpasteurized products"],
        "supplements" : ["As prescribed by oncologist only"],
        "advice"      : "CRITICAL: Requires immediate hospitalization and oncologist consultation."
    }
}

# ── Make Prediction ───────────────────────────────────────────
def make_prediction(features_dict):
    features    = [features_dict.get(f, 0) for f in feature_names]
    features_df = pd.DataFrame([features], columns=feature_names)
    scaled      = scaler.transform(features_df)

    proba      = model.predict_proba(scaled)[0]
    best_idx   = int(np.argmax(proba))
    pred_label = le.classes_[best_idx]
    confidence = round(float(proba[best_idx]) * 100, 2)

    all_proba  = {le.classes_[i]: round(float(p) * 100, 2) for i, p in enumerate(proba)}

    try:
        shap_values = explainer.shap_values(scaled)
        if isinstance(shap_values, list):
            shap_for_class = np.array(shap_values[best_idx]).flatten()
        elif hasattr(shap_values, 'values'):
            sv = shap_values.values
            if sv.ndim == 3:
                shap_for_class = sv[0, :, best_idx]
            elif sv.ndim == 2:
                shap_for_class = sv[0]
            else:
                shap_for_class = sv.flatten()
        else:
            shap_for_class = np.array(shap_values).flatten()

        shap_dict   = {feat: round(float(shap_for_class[i]), 4) for i, feat in enumerate(feature_names)}
        shap_sorted = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)

        shap_labeled = [{
            "feature"  : feat,
            "value"    : features_dict.get(feat, 0),
            "shap"     : val,
            "influence": "Increases risk" if val > 0 else "Decreases risk",
            "color"    : "red" if val > 0 else "green"
        } for feat, val in shap_sorted]

    except Exception as e:
        print(f"SHAP Error: {e}")
        shap_labeled = []

    return pred_label, confidence, shap_labeled, all_proba


# ── Build result dict for PDF ─────────────────────────────────
def build_result_dict(pred_label, confidence, shap_labeled, all_proba, features_dict, rec):
    sev_map   = {"None": "Normal", "Mild": "Mild", "Moderate": "Moderate",
                 "High": "Severe", "Critical": "Severe"}
    sev_level = sev_map.get(rec["severity"], "Moderate")

    risk_score = min(100, int(confidence * 0.4 +
        (60 if rec["severity"] in ["High","Critical"] else
         40 if rec["severity"] == "Moderate" else
         20 if rec["severity"] == "Mild" else 0)))
    risk_cat = "High" if risk_score >= 70 else "Medium" if risk_score >= 40 else "Low"

    normal_ranges = {
        "WBC": (4.5, 11.0), "LYMp": (20, 40), "NEUTp": (50, 70),
        "LYMn": (1.0, 4.8), "NEUTn": (1.8, 7.7), "RBC": (4.5, 5.9),
        "HGB": (13.0, 17.0), "HCT": (38, 52), "MCV": (80, 100),
        "MCH": (27, 33), "MCHC": (32, 36), "PLT": (150, 400),
        "PDW": (9, 17), "PCT": (0.1, 0.5)
    }

    explanations = []
    for item in shap_labeled[:6]:
        feat      = item["feature"]
        lo, hi    = normal_ranges.get(feat, (None, None))
        nr_str    = f"{lo}-{hi}" if lo is not None else "-"
        direction = "Above normal" if item["shap"] > 0 else "Below normal"
        explanations.append({
            "feature"  : feat,
            "value"    : round(item["value"], 2),
            "normal"   : nr_str,
            "direction": direction,
            "weight"   : abs(item["shap"]) * 100
        })

    return {
        "anemia_type"      : pred_label,
        "confidence"       : confidence,
        "severity"         : {"level": sev_level},
        "risk"             : {"category": risk_cat, "score": risk_score},
        "all_probabilities": all_proba,
        "explanations"     : explanations,
        "input_data"       : features_dict,
        "diet"             : {
            "summary"    : rec["description"],
            "foods"      : rec["eat"],
            "avoid"      : rec["avoid"],
            "supplements": ", ".join(rec["supplements"])
        }
    }


# ── Routes ────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = {}
        for f in feature_names:
            val = request.form.get(f)
            if val and val.strip():
                values[f] = float(val)

        missing = [f for f in feature_names if f not in values]
        if missing:
            return render_template("index.html", error=f"Missing: {', '.join(missing)}")

        patient_name   = request.form.get("patient_name", "")
        patient_age    = request.form.get("patient_age", "")
        patient_gender = request.form.get("patient_gender", "")
        patient_blood  = request.form.get("patient_blood", "")

        pred_label, confidence, shap_data, all_proba = make_prediction(values)
        rec = recommendations.get(pred_label, recommendations["Healthy"])

        return render_template("index.html",
            prediction     = pred_label,
            confidence     = confidence,
            description    = rec["description"],
            severity       = rec["severity"],
            eat            = rec["eat"],
            avoid          = rec["avoid"],
            supplements    = rec["supplements"],
            advice         = rec["advice"],
            shap_data      = shap_data,
            all_proba      = all_proba,
            cbc_values     = values,
            patient_name   = patient_name,
            patient_age    = patient_age,
            patient_gender = patient_gender,
            patient_blood  = patient_blood,
        )

    except Exception as e:
        return render_template("index.html", error=str(e))


# ── PDF Download Route ────────────────────────────────────────
@app.route("/download-report", methods=["POST"])
def download_report():
    try:
        from report_generator import generate_report

        # ── Patient profile ───────────────────────────────────
        patient_name   = request.form.get("patient_name",   "Patient")
        patient_age    = request.form.get("patient_age",    "")
        patient_gender = request.form.get("patient_gender", "")
        patient_blood  = request.form.get("patient_blood",  "")

        # ── CBC values ────────────────────────────────────────
        values = {}
        for f in feature_names:
            val = request.form.get(f)
            if val and val.strip():
                try:
                    values[f] = float(val)
                except:
                    pass

        # ── Re-run prediction with the same CBC values ────────
        # This is the only reliable way — avoids all JSON encoding issues
        pred_label, confidence, shap_data, all_proba = make_prediction(values)
        rec = recommendations.get(pred_label, recommendations["Healthy"])

        # ── Severity / risk ───────────────────────────────────
        sev_map    = {"None": "Normal", "Mild": "Mild", "Moderate": "Moderate",
                      "High": "Severe", "Critical": "Severe"}
        sev_level  = sev_map.get(rec["severity"], "Moderate")
        risk_score = min(100, int(confidence * 0.4 +
            (60 if rec["severity"] in ["High","Critical"] else
             40 if rec["severity"] == "Moderate" else
             20 if rec["severity"] == "Mild" else 0)))
        risk_cat = "High" if risk_score >= 70 else "Medium" if risk_score >= 40 else "Low"

        # ── SHAP explanations ─────────────────────────────────
        normal_ranges = {
            "WBC": (4.5, 11.0), "LYMp": (20, 40),  "NEUTp": (50, 70),
            "LYMn": (1.0, 4.8), "NEUTn": (1.8, 7.7),"RBC": (4.5, 5.9),
            "HGB": (13.0, 17.0),"HCT": (38, 52),    "MCV": (80, 100),
            "MCH": (27, 33),    "MCHC": (32, 36),   "PLT": (150, 400),
            "PDW": (9, 17),     "PCT": (0.1, 0.5)
        }
        explanations = []
        for item in shap_data[:6]:
            feat   = item.get("feature", "")
            lo, hi = normal_ranges.get(feat, (None, None))
            explanations.append({
                "feature"  : feat,
                "value"    : round(float(item.get("value", 0)), 2),
                "normal"   : f"{lo}-{hi}" if lo is not None else "-",
                "direction": "Above normal" if item.get("shap", 0) > 0 else "Below normal",
                "weight"   : abs(float(item.get("shap", 0))) * 100
            })

        # ── Build result dict ─────────────────────────────────
        result = {
            "anemia_type"      : pred_label,
            "confidence"       : confidence,
            "severity"         : {"level": sev_level},
            "risk"             : {"category": risk_cat, "score": risk_score},
            "all_probabilities": all_proba,
            "explanations"     : explanations,
            "input_data"       : values,
            "diet"             : {
                "summary"    : rec["description"],
                "foods"      : rec["eat"],
                "avoid"      : rec["avoid"],
                "supplements": ", ".join(rec["supplements"])
            },
            "patient": {
                "name"  : patient_name,
                "age"   : patient_age,
                "gender": patient_gender,
                "blood" : patient_blood,
            }
        }

        pdf_bytes = generate_report(result, patient_name=patient_name or "Patient")
        safe_name = (patient_name or "patient").replace(" ", "_")

        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"anemia_report_{safe_name}.pdf"
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Batch Prediction Route ────────────────────────────────────
@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    try:
        if "csv_file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["csv_file"]
        if file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        stream  = io.StringIO(file.stream.read().decode("utf-8"))
        reader  = csv.DictReader(stream)
        rows    = list(reader)

        if not rows:
            return jsonify({"error": "CSV file is empty"}), 400

        csv_cols     = set(rows[0].keys())
        missing_cols = [f for f in feature_names if f not in csv_cols]
        if missing_cols:
            return jsonify({
                "error": f"Missing columns: {', '.join(missing_cols)}. Required: {', '.join(feature_names)}"
            }), 400

        results, errors = [], []

        for idx, row in enumerate(rows, 1):
            try:
                values = {}
                for f in feature_names:
                    val = row.get(f, "").strip()
                    if val:
                        values[f] = float(val)

                missing = [f for f in feature_names if f not in values]
                if missing:
                    errors.append({"row": idx, "error": f"Missing values: {', '.join(missing)}"})
                    continue

                pred_label, confidence, shap_data, all_proba = make_prediction(values)
                rec          = recommendations.get(pred_label, recommendations["Healthy"])
                top_features = [s["feature"] for s in shap_data[:3]] if shap_data else []

                results.append({
                    "row"         : idx,
                    "patient"     : row.get("Name", row.get("name", f"Patient {idx}")),
                    "prediction"  : pred_label,
                    "confidence"  : confidence,
                    "severity"    : rec["severity"],
                    "description" : rec["description"],
                    "advice"      : rec["advice"],
                    "top_features": top_features,
                    "input"       : {f: round(values[f], 2) for f in feature_names}
                })

            except Exception as e:
                errors.append({"row": idx, "error": str(e)})

        return jsonify({
            "total"  : len(rows),
            "success": len(results),
            "failed" : len(errors),
            "results": results,
            "errors" : errors
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── Batch Results CSV Download ────────────────────────────────
@app.route("/batch-download-csv", methods=["POST"])
def batch_download_csv():
    try:
        import json
        data    = request.get_json()
        results = data.get("results", [])

        output     = io.StringIO()
        fieldnames = ["Row", "Patient", "Prediction", "Confidence (%)",
                      "Severity", "Description", "Top Features"] + feature_names

        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()

        for r in results:
            row_dict = {
                "Row"           : r["row"],
                "Patient"       : r["patient"],
                "Prediction"    : r["prediction"],
                "Confidence (%)": r["confidence"],
                "Severity"      : r["severity"],
                "Description"   : r["description"],
                "Top Features"  : ", ".join(r.get("top_features", [])),
            }
            for f in feature_names:
                row_dict[f] = r["input"].get(f, "")
            writer.writerow(row_dict)

        output.seek(0)
        return send_file(
            io.BytesIO(output.getvalue().encode("utf-8")),
            mimetype="text/csv",
            as_attachment=True,
            download_name="batch_anemia_results.csv"
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
