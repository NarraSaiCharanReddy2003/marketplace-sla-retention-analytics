import numpy as np
import pandas as pd

SLA_MODEL_FEATURES = [
    "distance_km",
    "dispatch_delay_hrs",
    "est_sla_days",
    "freight_to_price_ratio",
    "item_count",
    "total_freight",
    "total_price",
    "product_weight_g",
    "is_same_state",
    "purchase_month",
    "purchase_dow",
    "purchase_hour",
    "is_weekend",
    "seller_hist_breach_rate",
    "seller_med_dispatch",
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Compute great-circle distance in kilometers between lat/lon coordinates."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add promised SLA window and purchase calendar/hour features."""
    out = df.copy()
    for col in ["order_purchase_timestamp", "order_estimated_delivery_date"]:
        out[col] = pd.to_datetime(out[col], errors="coerce")

    out["est_sla_days"] = (
        out["order_estimated_delivery_date"] - out["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    out["purchase_month"] = out["order_purchase_timestamp"].dt.month
    out["purchase_dow"] = out["order_purchase_timestamp"].dt.day_of_week
    out["purchase_hour"] = out["order_purchase_timestamp"].dt.hour
    out["is_weekend"] = out["purchase_dow"].isin([5, 6]).astype(int)
    return out


def fit_seller_encodings(train_df: pd.DataFrame, smoothing: int = 15):
    """Fit Bayesian-smoothed seller breach rate and median dispatch delay strictly on train split."""
    global_breach = float(train_df["sla_breached"].mean())
    global_disp = float(train_df["dispatch_delay_hrs"].median())

    seller_stats = (
        train_df.groupby("primary_seller_id")
        .agg(
            seller_orders=("order_id", "count"),
            seller_breach_sum=("sla_breached", "sum"),
            seller_med_dispatch=("dispatch_delay_hrs", "median"),
        )
        .reset_index()
    )
    seller_stats["seller_hist_breach_rate"] = (
        seller_stats["seller_breach_sum"] + smoothing * global_breach
    ) / (seller_stats["seller_orders"] + smoothing)
    seller_stats["seller_med_dispatch"] = seller_stats["seller_med_dispatch"].fillna(global_disp)
    return seller_stats, global_breach, global_disp


def apply_seller_encodings(
    df: pd.DataFrame,
    seller_stats: pd.DataFrame,
    global_breach: float,
    global_disp: float,
) -> pd.DataFrame:
    """Merge pre-fitted seller encodings and fall back to global priors for unseen sellers."""
    out = df.merge(
        seller_stats[["primary_seller_id", "seller_hist_breach_rate", "seller_med_dispatch"]],
        on="primary_seller_id",
        how="left",
    )
    out["seller_hist_breach_rate"] = out["seller_hist_breach_rate"].fillna(global_breach)
    out["seller_med_dispatch"] = out["seller_med_dispatch"].fillna(global_disp)
    return out
