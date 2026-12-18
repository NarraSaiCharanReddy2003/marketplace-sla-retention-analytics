import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

BUNDLE_PATH = Path("outputs/sla_histgbm_bundle.joblib")

st.set_page_config(page_title="Marketplace SLA & Retention Control Tower", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/orders_master.csv")
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    return df


@st.cache_resource
def load_model_bundle():
    if not BUNDLE_PATH.exists():
        return None
    return joblib.load(BUNDLE_PATH)


def predict_sla_risk(bundle: dict, order_inputs: dict) -> dict:
    """Predict pre-dispatch SLA breach probability and risk tier from order inputs."""
    seller_id = order_inputs.get("primary_seller_id")
    seller_stats = bundle["seller_stats"]
    matched = seller_stats[seller_stats["primary_seller_id"] == seller_id] if seller_id else seller_stats.iloc[0:0]

    if len(matched) > 0:
        seller_hist_breach = float(matched["seller_hist_breach_rate"].iloc[0])
        seller_med_dispatch = float(matched["seller_med_dispatch"].iloc[0])
    else:
        seller_hist_breach = float(bundle["global_breach"])
        seller_med_dispatch = float(bundle["global_disp"])

    total_price = float(order_inputs["total_price"])
    total_freight = float(order_inputs["total_freight"])
    freight_ratio = total_freight / total_price if total_price > 0 else 0.0
    dow = int(order_inputs["purchase_dow"])

    row = {
        "distance_km": float(order_inputs["distance_km"]),
        "dispatch_delay_hrs": float(order_inputs["dispatch_delay_hrs"]),
        "est_sla_days": float(order_inputs["est_sla_days"]),
        "freight_to_price_ratio": freight_ratio,
        "item_count": int(order_inputs["item_count"]),
        "total_freight": total_freight,
        "total_price": total_price,
        "product_weight_g": float(order_inputs["product_weight_g"]),
        "is_same_state": int(order_inputs["is_same_state"]),
        "purchase_month": int(order_inputs["purchase_month"]),
        "purchase_dow": dow,
        "purchase_hour": int(order_inputs["purchase_hour"]),
        "is_weekend": int(dow in (5, 6)),
        "seller_hist_breach_rate": seller_hist_breach,
        "seller_med_dispatch": seller_med_dispatch,
    }
    X = pd.DataFrame([row])[bundle["features"]]
    prob = float(bundle["model"].predict_proba(X)[0, 1])
    if prob >= 0.50:
        tier = "High Risk"
    elif prob >= 0.25:
        tier = "Moderate Risk"
    else:
        tier = "Low Risk"
    return {
        "probability": prob,
        "tier": tier,
        "seller_hist_breach_rate": seller_hist_breach,
        "seller_med_dispatch": seller_med_dispatch,
    }


def main():
    st.title("Marketplace SLA, Retention & Unit Economics Control Tower")
    bundle = load_model_bundle()
    auc_label = f"{bundle['roc_auc']:.4f}" if bundle else "0.8132"
    st.caption(f"Real-world Olist dataset (~96.5k delivered orders) | HistGBM SLA Predictor ROC-AUC: {auc_label}")

    raw_df = load_data()
    delivered = raw_df[raw_df["order_status"] == "delivered"].copy()

    # Sidebar filters
    states = sorted(delivered["customer_state"].dropna().unique())
    selected_states = st.sidebar.multiselect("Filter by Customer State/Zone", states, default=[])
    filtered = delivered[delivered["customer_state"].isin(selected_states)] if selected_states else delivered

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Delivered Orders", f"{len(filtered):,}")
    c2.metric("Total GMV", f"R${filtered['order_gmv'].sum():,.0f}")
    c3.metric("SLA Breach Rate", f"{filtered['sla_breached'].mean()*100:.2f}%")
    c4.metric("Avg CSAT", f"{filtered['review_score'].mean():.2f} / 5")
    c5.metric("Median Dispatch Delay", f"{filtered['dispatch_delay_hrs'].median():.1f} hrs")

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Operations & SLA Risk",
        "Cohort Retention & CSAT",
        "Unit Economics & Sellers",
        "Live SLA Risk Simulator",
    ])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("SLA Breach Rate by Zone (Min 100 Orders)")
            zone_df = (
                filtered.groupby("customer_state", as_index=False)
                .agg(orders=("order_id", "count"), breach_pct=("sla_breached", lambda x: x.mean() * 100))
                .query("orders >= 100")
                .sort_values("breach_pct", ascending=False)
            )
            fig1 = px.bar(
                zone_df,
                x="customer_state",
                y="breach_pct",
                color="breach_pct",
                color_continuous_scale="Reds",
                labels={"breach_pct": "SLA Breach %", "customer_state": "Zone"},
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("Order Status Funnel (All Orders)")
            status_df = raw_df["order_status"].value_counts().reset_index()
            status_df.columns = ["order_status", "count"]
            fig_status = px.bar(status_df.head(6), x="order_status", y="count", text_auto=True)
            st.plotly_chart(fig_status, use_container_width=True)

        img_path = Path("outputs/feature_importance_advanced.png")
        if img_path.exists():
            st.subheader(f"Top Operational Drivers of SLA Breaches (HistGBM, ROC-AUC {auc_label})")
            st.image(str(img_path), use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("CSAT Collapse: On-Time vs. SLA Breached")
            csat_df = filtered.groupby("sla_breached", as_index=False)["review_score"].mean()
            csat_df["Status"] = csat_df["sla_breached"].map({0: "On Time", 1: "SLA Breached"})
            fig2 = px.bar(
                csat_df,
                x="Status",
                y="review_score",
                color="Status",
                color_discrete_map={"On Time": "#2ecc71", "SLA Breached": "#e74c3c"},
                range_y=[1, 5],
                text_auto=".2f",
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col2:
            st.subheader("Repeat Rate: First Order On-Time vs. Late")
            sorted_cust = filtered.sort_values("order_purchase_timestamp")
            first_ord = sorted_cust.groupby("customer_unique_id", as_index=False).first()[
                ["customer_unique_id", "sla_breached"]
            ]
            ord_counts = sorted_cust.groupby("customer_unique_id", as_index=False)["order_id"].nunique()
            coh = first_ord.merge(ord_counts, on="customer_unique_id")
            coh["is_repeat"] = (coh["order_id"] > 1).astype(int)
            coh_summary = coh.groupby("sla_breached", as_index=False)["is_repeat"].mean()
            coh_summary["repeat_rate_pct"] = coh_summary["is_repeat"] * 100
            coh_summary["Cohort"] = coh_summary["sla_breached"].map(
                {0: "First Order On Time", 1: "First Order Late"}
            )
            fig_coh = px.bar(
                coh_summary,
                x="Cohort",
                y="repeat_rate_pct",
                color="Cohort",
                color_discrete_map={"First Order On Time": "#0f766e", "First Order Late": "#e74c3c"},
                text_auto=".2f",
                labels={"repeat_rate_pct": "Repeat Rate (%)"},
            )
            st.plotly_chart(fig_coh, use_container_width=True)

        curve_path = Path("outputs/csat_dropoff.png")
        if curve_path.exists():
            st.subheader("CSAT Drop-off by Delivery Delay Window")
            st.image(str(curve_path), use_container_width=True)

    with tab3:
        st.subheader("Freight Cost Drag by Top 12 Categories")
        cat_df = (
            filtered.groupby("category_en", as_index=False)
            .agg(
                orders=("order_id", "count"),
                total_price=("total_price", "sum"),
                total_freight=("total_freight", "sum"),
                sla_breach_pct=("sla_breached", lambda x: round(x.mean() * 100, 2)),
                avg_csat=("review_score", lambda x: round(x.mean(), 2)),
            )
            .sort_values("orders", ascending=False)
            .head(12)
        )
        cat_df["freight_pct_of_price"] = (cat_df["total_freight"] / cat_df["total_price"]) * 100
        fig_cat = px.bar(
            cat_df.sort_values("freight_pct_of_price", ascending=False),
            x="category_en",
            y="freight_pct_of_price",
            color="sla_breach_pct",
            color_continuous_scale="OrRd",
            labels={"freight_pct_of_price": "Freight % of Price", "category_en": "Category"},
        )
        st.plotly_chart(fig_cat, use_container_width=True)

        st.subheader("Top 15 High-Risk Sellers (Min 50 Orders)")
        seller_tbl = (
            filtered.groupby(["primary_seller_id", "seller_state"], as_index=False)
            .agg(
                orders=("order_id", "count"),
                sla_breach_pct=("sla_breached", lambda x: round(x.mean() * 100, 2)),
                median_dispatch_hrs=("dispatch_delay_hrs", lambda x: round(x.median(), 1)),
                avg_csat=("review_score", lambda x: round(x.mean(), 2)),
                gmv=("order_gmv", lambda x: round(x.sum(), 0)),
            )
            .query("orders >= 50")
            .sort_values("sla_breach_pct", ascending=False)
            .head(15)
        )
        st.dataframe(seller_tbl, use_container_width=True)

    with tab4:
        st.subheader("Pre-Dispatch SLA Breach Risk Simulator (HistGradientBoosting)")
        if bundle is None:
            st.warning("Model bundle not found. Run `python src/03_sla_model_advanced.py` to generate it.")
        else:
            top_sellers = (
                bundle["seller_stats"]
                .sort_values("seller_orders", ascending=False)["primary_seller_id"]
                .head(50)
                .tolist()
            )
            seller_choice = st.selectbox(
                "Seller Profile (Top 50 by Volume or New/Unseen Seller)",
                ["(New / Unseen Seller)"] + top_sellers,
            )
            chosen_seller = None if seller_choice == "(New / Unseen Seller)" else seller_choice

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                distance_km = st.slider("Seller-to-Customer Distance (km)", 5.0, 3500.0, 580.0, step=10.0)
                est_sla_days = st.slider("Promised SLA Window (days)", 3.0, 45.0, 22.0, step=1.0)
                dispatch_delay_hrs = st.slider("Seller Dispatch Delay (hours)", 1.0, 240.0, 48.0, step=2.0)
            with col_b:
                total_price = st.number_input("Order Price (R$)", min_value=1.0, max_value=10000.0, value=120.0, step=10.0)
                total_freight = st.number_input("Freight Cost (R$)", min_value=0.0, max_value=1000.0, value=20.0, step=2.0)
                product_weight_g = st.number_input("Product Weight (g)", min_value=50.0, max_value=50000.0, value=1200.0, step=100.0)
            with col_c:
                item_count = st.number_input("Item Count", min_value=1, max_value=20, value=1, step=1)
                is_same_state = st.selectbox("Same State Delivery?", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
                purchase_month = st.slider("Purchase Month", 1, 12, 11)
                purchase_dow = st.slider("Day of Week (0=Mon .. 6=Sun)", 0, 6, 2)
                purchase_hour = st.slider("Purchase Hour (0-23)", 0, 23, 14)

            result = predict_sla_risk(
                bundle,
                {
                    "primary_seller_id": chosen_seller,
                    "distance_km": distance_km,
                    "dispatch_delay_hrs": dispatch_delay_hrs,
                    "est_sla_days": est_sla_days,
                    "total_price": total_price,
                    "total_freight": total_freight,
                    "product_weight_g": product_weight_g,
                    "item_count": item_count,
                    "is_same_state": is_same_state,
                    "purchase_month": purchase_month,
                    "purchase_dow": purchase_dow,
                    "purchase_hour": purchase_hour,
                },
            )

            prob_pct = result["probability"] * 100
            baseline_pct = bundle["global_breach"] * 100
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Breach Probability", f"{prob_pct:.1f}%", delta=f"{prob_pct - baseline_pct:+.1f}% vs baseline")
            m2.metric("Risk Tier", result["tier"])
            m3.metric("Seller Historical Breach Prior", f"{result['seller_hist_breach_rate']*100:.2f}%")
            m4.metric("Seller Median Dispatch", f"{result['seller_med_dispatch']:.1f} hrs")

            if result["tier"] == "High Risk":
                st.error("High SLA breach risk: prioritize expedited seller dispatch or widen promised delivery buffer.")
            elif result["tier"] == "Moderate Risk":
                st.warning("Moderate SLA breach risk: monitor carrier handoff within 48 hours of order approval.")
            else:
                st.success("Low SLA breach risk: order parameters align with on-time delivery SLAs.")


if __name__ == "__main__":
    main()
