import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
import os
import time

# ── Load Data ─────────────────────────────────────────────────
df = pd.read_csv("data/anemia.csv")
print(f"✅ Loaded: {df.shape}")

# ── Encode Target ─────────────────────────────────────────────
le = LabelEncoder()
df["Diagnosis_Encoded"] = le.fit_transform(df["Diagnosis"])
print(f"✅ Classes: {list(le.classes_)}")

# ── Features & Target ─────────────────────────────────────────
X = df.drop(["Diagnosis", "Diagnosis_Encoded"], axis=1)
y = df["Diagnosis_Encoded"]

# ── Split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")

# ── Scale ─────────────────────────────────────────────────────
scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── Models ────────────────────────────────────────────────────
models = {
    "Random Forest" : RandomForestClassifier(
        n_estimators  = 300,
        class_weight  = "balanced",
        max_depth     = None,
        random_state  = 42
    ),
    "XGBoost" : XGBClassifier(
        n_estimators  = 300,
        learning_rate = 0.05,
        max_depth     = 6,
        random_state  = 42,
        eval_metric   = "mlogloss"
    ),
    "SVM" : SVC(
        kernel        = "rbf",
        probability   = True,
        class_weight  = "balanced",
        C             = 10,
        random_state  = 42
    )
}


results  = {}
trained  = {}

# ── Train Each Model with Details ─────────────────────────────
for name, model in models.items():
    print(f"\n{'='*55}")
    print(f"🔄 Training: {name}")
    print(f"{'='*55}")

    # Cross validation scores (5 fold)
    print(f"  ⏳ Running 5-Fold Cross Validation...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"  📊 Fold 1 Accuracy : {cv_scores[0]*100:.2f}%")
    print(f"  📊 Fold 2 Accuracy : {cv_scores[1]*100:.2f}%")
    print(f"  📊 Fold 3 Accuracy : {cv_scores[2]*100:.2f}%")
    print(f"  📊 Fold 4 Accuracy : {cv_scores[3]*100:.2f}%")
    print(f"  📊 Fold 5 Accuracy : {cv_scores[4]*100:.2f}%")
    print(f"  ─────────────────────────────────────────")
    print(f"  ✅ Mean CV Accuracy : {cv_scores.mean()*100:.2f}%")
    print(f"  ✅ Std Deviation    : ±{cv_scores.std()*100:.2f}%")

    # Final training
    print(f"\n  ⏳ Training on full train set...")
    start = time.time()
    model.fit(X_train, y_train)
    end   = time.time()
    print(f"  ✅ Training Time    : {end-start:.2f} seconds")

    # Test accuracy
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"  ✅ Test Accuracy    : {accuracy*100:.2f}%")

    results[name] = accuracy
    trained[name] = model

# ── Model Comparison ──────────────────────────────────────────
print(f"\n{'='*55}")
print(f"📊 FINAL MODEL COMPARISON")
print(f"{'='*55}")
print(f"  {'Model':<25} {'Accuracy':>10}")
print(f"  {'-'*40}")
for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    star = " 🏆" if name == max(results, key=results.get) else ""
    print(f"  {name:<25} {acc*100:>9.2f}%{star}")
print(f"{'='*55}")

# ── Best Model ────────────────────────────────────────────────
best_name  = max(results, key=results.get)
best_model = trained[best_name]
best_acc   = results[best_name]
print(f"\n🏆 Best Model  : {best_name}")
print(f"🎯 Accuracy    : {best_acc*100:.2f}%")

# ── Model Comparison Chart ────────────────────────────────────
plt.figure(figsize=(8, 5))
colors = ["#2ecc71" if name == best_name else "#3498db"
          for name in results.keys()]
bars   = plt.bar(results.keys(),
                 [v * 100 for v in results.values()],
                 color=colors, edgecolor="none", width=0.5)
plt.title("Model Accuracy Comparison", fontsize=14)
plt.ylabel("Accuracy (%)")
plt.ylim(50, 105)
for bar, acc in zip(bars, results.values()):
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.5,
             f"{acc*100:.1f}%",
             ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.show()
print("✅ Saved: model_comparison.png")

# ── Detailed Report of Best Model ─────────────────────────────
print(f"\n📋 Classification Report ({best_name}):")
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ── Confusion Matrix ──────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_,
            yticklabels=le.classes_)
plt.title(f"Confusion Matrix — {best_name}")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("✅ Saved: confusion_matrix.png")

# ── Feature Importance ────────────────────────────────────────
if best_name in ["Random Forest", "XGBoost"]:
    feat_imp = pd.Series(
        best_model.feature_importances_,
        index=df.drop(["Diagnosis","Diagnosis_Encoded"], axis=1).columns
    ).sort_values(ascending=False)

    plt.figure(figsize=(10, 5))
    feat_imp.plot(kind="bar", color="#e74c3c", edgecolor="none")
    plt.title(f"Feature Importance — {best_name}")
    plt.ylabel("Importance Score")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.show()
    print("✅ Saved: feature_importance.png")

# ── Save Best Model ───────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(scaler,     "models/scaler.pkl")
joblib.dump(le,         "models/label_encoder.pkl")
print(f"\n✅ Saved: models/best_model.pkl  ({best_name})")
print(f"✅ Saved: models/scaler.pkl")
print(f"✅ Saved: models/label_encoder.pkl")
print(f"\n🎉 Done! Best Model: {best_name} → {best_acc*100:.2f}%")
print(f"\n{'='*55}")
print(f"🔍 OVERFITTING CHECK")
print(f"{'='*55}")

for name, model in trained.items():
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = results[name]
    diff      = train_acc - test_acc

    if diff > 0.05:
        status = "⚠️  OVERFITTING"
    elif diff > 0.02:
        status = "🟡 SLIGHT OVERFIT"
    else:
        status = "✅ GOOD FIT"

    print(f"\n  {name}")
    print(f"  Train Accuracy : {train_acc*100:.2f}%")
    print(f"  Test Accuracy  : {test_acc*100:.2f}%")
    print(f"  Difference     : {diff*100:.2f}%")
    print(f"  Status         : {status}")

print(f"{'='*55}")