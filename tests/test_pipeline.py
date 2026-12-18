import math
import sys
from pathlib import Path

import duckdb
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sla_features import (  # noqa: E402
    SLA_MODEL_FEATURES,
    add_temporal_features,
    apply_seller_encodings,
    fit_seller_encodings,
    haversine_km,
)


def test_haversine_km_accuracy():
    assert math.isclose(haversine_km(-23.5505, -46.6333, -23.5505, -46.6333), 0.0, abs_tol=1e-6)
    # Sao Paulo to Rio de Janeiro is ~357 km
    dist = haversine_km(-23.5505, -46.6333, -22.9068, -43.1729)
    assert 350.0 <= dist <= 365.0


def test_temporal_features_and_weekend_flag():
    sample = pd.DataFrame(
        {
            "order_purchase_timestamp": ["2024-06-08 14:30:00", "2024-06-10 09:00:00"],
            "order_estimated_delivery_date": ["2024-06-18 14:30:00", "2024-06-20 09:00:00"],
        }
    )
    out = add_temporal_features(sample)
    assert list(out["est_sla_days"]) == [10.0, 10.0]
    assert list(out["purchase_month"]) == [6, 6]
    # 2024-06-08 is Saturday (dow=5 -> weekend=1), 2024-06-10 is Monday (dow=0 -> weekend=0)
    assert list(out["is_weekend"]) == [1, 0]


def test_bayesian_seller_encoding_and_unseen_fallback():
    train_df = pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "primary_seller_id": ["s1", "s1", "s2", "s2"],
            "sla_breached": [1, 1, 0, 0],
            "dispatch_delay_hrs": [100.0, 120.0, 20.0, 30.0],
        }
    )
    seller_stats, g_breach, g_disp = fit_seller_encodings(train_df, smoothing=15)
    assert math.isclose(g_breach, 0.5, abs_tol=1e-9)
    assert math.isclose(g_disp, 65.0, abs_tol=1e-9)

    test_df = pd.DataFrame({"primary_seller_id": ["s1", "unseen_seller"]})
    encoded = apply_seller_encodings(test_df, seller_stats, g_breach, g_disp)
    # s1 smoothed: (2 + 15 * 0.5) / (2 + 15) = 9.5 / 17
    assert math.isclose(encoded.loc[0, "seller_hist_breach_rate"], 9.5 / 17.0, rel_tol=1e-6)
    assert math.isclose(encoded.loc[1, "seller_hist_breach_rate"], g_breach, abs_tol=1e-9)
    assert math.isclose(encoded.loc[1, "seller_med_dispatch"], g_disp, abs_tol=1e-9)


def test_orders_master_integrity_and_duckdb_queries():
    db_path = ROOT / "data" / "processed" / "marketplace.duckdb"
    assert db_path.exists(), "Run src/01_prepare_data.py before running integration tests."

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        bad_durations = con.execute(
            "SELECT COUNT(*) FROM orders_master WHERE actual_delivery_days < 0"
        ).fetchone()[0]
        assert bad_durations == 0

        breach_vals = {
            row[0] for row in con.execute("SELECT DISTINCT sla_breached FROM orders_master").fetchall()
        }
        assert breach_vals.issubset({0, 1})

        sql_text = (ROOT / "sql" / "01_business_queries.sql").read_text(encoding="utf-8")
        stmts = [s.strip() for s in sql_text.split(";") if s.strip()]
        assert len(stmts) == 4
        for stmt in stmts:
            df = con.execute(stmt).df()
            assert len(df) > 0
    finally:
        con.close()


def test_saved_histgbm_bundle_and_predict_helper():
    bundle_path = ROOT / "outputs" / "sla_histgbm_bundle.joblib"
    assert bundle_path.exists(), "Run src/03_sla_model_advanced.py to generate model bundle."
    bundle = joblib.load(bundle_path)

    assert bundle["features"] == SLA_MODEL_FEATURES
    assert bundle["roc_auc"] >= 0.80

    # Import helper from app.py without executing main UI
    import app as control_tower

    res = control_tower.predict_sla_risk(
        bundle,
        {
            "primary_seller_id": None,
            "distance_km": 950.0,
            "dispatch_delay_hrs": 140.0,
            "est_sla_days": 14.0,
            "total_price": 120.0,
            "total_freight": 28.0,
            "product_weight_g": 1500.0,
            "item_count": 1,
            "is_same_state": 0,
            "purchase_month": 11,
            "purchase_dow": 4,
            "purchase_hour": 16,
        },
    )
    assert 0.0 <= res["probability"] <= 1.0
    assert res["tier"] in {"Low Risk", "Moderate Risk", "High Risk"}
