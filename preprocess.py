import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/anemia.csv")

# ── Class Distribution ────────────────────────────────────────
plt.figure(figsize=(12, 5))
colors = ['#2ecc71','#e74c3c','#f39c12','#3498db',
          '#9b59b6','#1abc9c','#e67e22','#e91e63','#607d8b']
df["Diagnosis"].value_counts().plot(
    kind="bar", color=colors, edgecolor="none"
)
plt.title("Class Distribution", fontsize=14)
plt.xlabel("Diagnosis")
plt.ylabel("Count")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("class_distribution.png", dpi=150)
plt.show()
print("✅ Saved: class_distribution.png")

# ── Feature Distributions ─────────────────────────────────────
features = ['HGB', 'RBC', 'MCV', 'MCH', 'MCHC', 'WBC', 'PLT']
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for i, feat in enumerate(features):
    for diagnosis in df["Diagnosis"].unique():
        subset = df[df["Diagnosis"] == diagnosis][feat]
        axes[i].hist(subset, alpha=0.5, label=diagnosis, bins=20)
    axes[i].set_title(feat)
    axes[i].set_xlabel("Value")

axes[-1].axis("off")
plt.suptitle("Feature Distribution by Diagnosis", fontsize=14)
plt.tight_layout()
plt.savefig("feature_distributions.png", dpi=150)
plt.show()
print("✅ Saved: feature_distributions.png")

# ── Correlation Heatmap ───────────────────────────────────────
plt.figure(figsize=(10, 8))
corr = df.drop("Diagnosis", axis=1).corr()
sns.heatmap(corr, annot=True, fmt=".2f",
            cmap="coolwarm", linewidths=0.5)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.show()
print("✅ Saved: correlation_heatmap.png")

# ── Key Stats per Class ───────────────────────────────────────
print("\n📊 Average HGB per Diagnosis:")
print(df.groupby("Diagnosis")["HGB"].mean().sort_values())

print("\n📊 Average MCV per Diagnosis:")
print(df.groupby("Diagnosis")["MCV"].mean().sort_values())