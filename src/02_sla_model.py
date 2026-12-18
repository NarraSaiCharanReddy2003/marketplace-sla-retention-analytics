import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

df = pd.read_csv("data/processed/orders_master.csv")
delivered = df[df["order_status"] == "delivered"].copy()

features = [
    "distance_km",
    "dispatch_delay_hrs",
    "item_count",
    "total_freight",
    "total_price",
    "product_weight_g",
    "is_same_state",
]

model_df = delivered[features + ["sla_breached", "review_score", "sla_delay_days"]].dropna()

X = model_df[features]
y = model_df["sla_breached"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
)
rf.fit(X_train, y_train)

probs = rf.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

print(f"ROC-AUC Score: {roc_auc_score(y_test, probs):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, preds))

# Chart 1: Feature Importance
imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=True)
plt.figure(figsize=(8, 4.5))
imp.plot(kind="barh", color="#1f77b4")
plt.title("Top Operational Drivers of SLA Breaches (Random Forest)")
plt.xlabel("Relative Feature Importance")
plt.tight_layout()
plt.savefig(OUT / "feature_importance.png", dpi=150)
plt.close()

# Chart 2: CSAT Drop-off Curve by SLA Delay Bucket
delivered["delay_bucket"] = pd.cut(
    delivered["sla_delay_days"],
    bins=[-100, -5, 0, 2, 5, 10, 100],
    labels=["Early >5d", "Early 0-5d", "Late 0-2d", "Late 2-5d", "Late 5-10d", "Late >10d"],
)
csat_curve = delivered.groupby("delay_bucket", observed=True)["review_score"].mean()

plt.figure(figsize=(8, 4.5))
sns.barplot(x=csat_curve.index, y=csat_curve.values, palette="RdYlGn_r")
plt.title("Customer Satisfaction (CSAT) Collapse by Delivery Delay")
plt.ylabel("Average Review Score (1-5)")
plt.xlabel("Actual vs. Estimated Delivery Window")
plt.ylim(1, 5)
plt.tight_layout()
plt.savefig(OUT / "csat_dropoff.png", dpi=150)
plt.close()

print("Saved charts to outputs/feature_importance.png and outputs/csat_dropoff.png")