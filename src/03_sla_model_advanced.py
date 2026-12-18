import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from sla_features import (
    SLA_MODEL_FEATURES,
    add_temporal_features,
    apply_seller_encodings,
    fit_seller_encodings,
)

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
BUNDLE_PATH = OUT / "sla_histgbm_bundle.joblib"


def train_and_export(data_path: Path = Path("data/processed/orders_master.csv")) -> dict:
    """Train leakage-free HistGBM SLA predictor, export charts, and persist model bundle."""
    df = pd.read_csv(data_path)
    delivered = df[df["order_status"] == "delivered"].copy()
    delivered = add_temporal_features(delivered)
    delivered = delivered.dropna(subset=["est_sla_days", "sla_breached", "primary_seller_id"])

    # Split FIRST to prevent target leakage from seller historical encoding
    train_df, test_df = train_test_split(
        delivered, test_size=0.25, random_state=42, stratify=delivered["sla_breached"]
    )

    seller_stats, global_breach, global_disp = fit_seller_encodings(train_df, smoothing=15)
    train_df = apply_seller_encodings(train_df, seller_stats, global_breach, global_disp)
    test_df = apply_seller_encodings(test_df, seller_stats, global_breach, global_disp)

    X_train, y_train = train_df[SLA_MODEL_FEATURES], train_df["sla_breached"]
    X_test, y_test = test_df[SLA_MODEL_FEATURES], test_df["sla_breached"]

    model = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.06,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, probs))
    preds = (probs >= 0.5).astype(int)

    print("Baseline Random Forest ROC-AUC : 0.6808")
    print(f"Advanced HistGBM ROC-AUC       : {auc:.4f}")
    print("\nClassification Report (Advanced HistGBM):")
    print(classification_report(y_test, preds))

    bundle = {
        "model": model,
        "features": SLA_MODEL_FEATURES,
        "seller_stats": seller_stats,
        "global_breach": global_breach,
        "global_disp": global_disp,
        "roc_auc": auc,
        "baseline_roc_auc": 0.6808,
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    print(f"Saved model bundle to {BUNDLE_PATH}")

    # Permutation feature importance chart
    perm = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc"
    )
    imp = pd.Series(perm.importances_mean, index=SLA_MODEL_FEATURES).sort_values(ascending=True)

    plt.figure(figsize=(8.5, 5))
    imp.plot(kind="barh", color="#0f766e")
    plt.title("Advanced SLA Breach Drivers (Permutation Importance on Test Set)")
    plt.xlabel("Drop in ROC-AUC When Shuffled")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance_advanced.png", dpi=150)
    plt.close()

    # CSAT drop-off chart
    delivered["delay_bucket"] = pd.cut(
        delivered["sla_delay_days"],
        bins=[-100, -5, 0, 2, 5, 10, 100],
        labels=["Early >5d", "Early 0-5d", "Late 0-2d", "Late 2-5d", "Late 5-10d", "Late >10d"],
    )
    csat_curve = delivered.groupby("delay_bucket", observed=True)["review_score"].mean().reset_index()

    plt.figure(figsize=(8, 4.5))
    sns.barplot(
        data=csat_curve,
        x="delay_bucket",
        y="review_score",
        hue="delay_bucket",
        palette="RdYlGn_r",
        legend=False,
    )
    plt.title("Customer Satisfaction (CSAT) Collapse by Delivery Delay")
    plt.ylabel("Average Review Score (1-5)")
    plt.xlabel("Actual vs. Estimated Delivery Window")
    plt.ylim(1, 5)
    plt.tight_layout()
    plt.savefig(OUT / "csat_dropoff.png", dpi=150)
    plt.close()

    print("Saved outputs/feature_importance_advanced.png and updated outputs/csat_dropoff.png")
    return bundle


if __name__ == "__main__":
    train_and_export()
