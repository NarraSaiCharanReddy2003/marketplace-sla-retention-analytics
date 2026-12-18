# Marketplace SLA, Retention & Unit Economics Control Tower

An end-to-end analytics, DuckDB SQL business intelligence, machine learning, and executive decision-support project built on the **Olist Brazilian E-Commerce dataset** (`99,441` orders across `9` raw relational tables) to quantify how delivery SLA breaches impact **Customer Satisfaction (CSAT)**, **customer repeat retention**, and **GMV at risk**, and to predict SLA breach risk before dispatch.

![End-to-End Project Architecture & Knowledge Graph](outputs/project_end_to_end_graph.png)

---

## Key Verified Findings

| Metric / Analysis | On-Time Orders | SLA Breached Orders | Business Impact |
| --- | --- | --- | --- |
| **Delivered Orders Share** | `88,644` (`91.89%`) | `7,826` (`8.11%`) | `R$1,351,624.96` GMV exposed to SLA breaches |
| **Customer Satisfaction (CSAT)** | `4.29 / 5.00` | `2.57 / 5.00` | `-1.72` star drop; sharp cliff after `+2 days` late |
| **Average Dispatch Delay** | `61.8 hrs` | `127.7 hrs` | `>2x` slower seller handoff to carrier on breached orders |
| **First-Order Cohort Repeat Rate** | `3.04%` (`2,610 / 85,754`) | `2.51%` (`191 / 7,604`) | `17.4%` relative drop in repeat purchase rate |

---

## End-to-End Pipeline Architecture

1. **Shared Feature & Geo Engineering Module** ([src/sla_features.py](src/sla_features.py))
   - Provides reusable `haversine_km()`, `add_temporal_features()`, `fit_seller_encodings()`, `apply_seller_encodings()`, and `SLA_MODEL_FEATURES` shared across ETL, model training, live Streamlit inference, and unit tests.

2. **Data Preparation & Operational KPI Engineering** ([src/01_prepare_data.py](src/01_prepare_data.py))
   - Ingests `9` raw CSVs from `data/raw/` (`orders`, `order_items`, `order_payments`, `order_reviews`, `customers`, `sellers`, `products`, `product_category_name_translation`, `geolocation`).
   - Deduplicates geolocation by zip prefix (median `lat`/`lng`), aggregates items/payments/reviews to order grain, and maps Portuguese categories to English (`category_en`).
   - Computes `order_gmv`, `freight_to_price_ratio`, `distance_km`, `dispatch_delay_hrs`, `transit_days`, `actual_delivery_days`, `sla_delay_days`, `sla_breached`, and `is_same_state`, dropping corrupt negative delivery durations.
   - Persists `99,441` order rows (`96,478` delivered) to `data/processed/orders_master.csv` and DuckDB (`data/processed/marketplace.duckdb`, table `orders_master`).

3. **DuckDB SQL Business Queries & Runner** ([sql/01_business_queries.sql](sql/01_business_queries.sql), [src/04_run_sql_insights.py](src/04_run_sql_insights.py))
   - **Query 1:** SLA breach impact on CSAT, dispatch delay, distance, and GMV at risk.
   - **Query 2:** First-order on-time vs. late repeat retention using `customer_unique_id` (since Olist assigns a new `customer_id` per order).
   - **Query 3:** Worst 15 high-volume sellers (`>= 100` orders) ranked by SLA breach rate.
   - **Query 4:** Freight-to-GMV drag and SLA performance across the top 12 product categories.

4. **Predictive SLA Breach Modeling & Persisted Bundle**
   - **Baseline Random Forest** ([src/02_sla_model.py](src/02_sla_model.py)): `RandomForestClassifier` on `7` operational/geo features (`ROC-AUC: 0.6808`), plus `outputs/feature_importance.png` and `outputs/csat_dropoff.png`.
   - **Advanced HistGBM** ([src/03_sla_model_advanced.py](src/03_sla_model_advanced.py)): Adds temporal/SLA window features (`est_sla_days`, `purchase_month`, `purchase_dow`, `purchase_hour`, `is_weekend`), performs a **leakage-free 75/25 stratified split prior to target encoding**, applies **Bayesian-smoothed (`m=15`) seller historical breach rate and median dispatch delay**, trains `HistGradientBoostingClassifier` across `15` features (**`ROC-AUC: 0.8132`**), persists `outputs/sla_histgbm_bundle.joblib`, exports test-set permutation importance (`outputs/feature_importance_advanced.png`), and updates `outputs/csat_dropoff.png`.

5. **Executive Control Tower Dashboard** ([src/app.py](src/app.py))
   - Interactive Streamlit + Plotly app with a sidebar Customer State/Zone filter, 5 executive KPI cards, and **4 operational tabs**:
     - **Operations & SLA Risk** (Zone breach rate `>=100` orders, order status funnel, HistGBM drivers)
     - **Cohort Retention & CSAT** (On-Time vs. Late CSAT, first-order cohort repeat rate, CSAT delay curve)
     - **Unit Economics & Sellers** (Top 12 category freight-to-price drag, Top 15 high-risk sellers `>=50` orders)
     - **Live SLA Risk Simulator** (Pre-dispatch breach probability, risk tier, and mitigation guidance powered by `outputs/sla_histgbm_bundle.joblib`)

6. **Automated Verification** ([tests/test_pipeline.py](tests/test_pipeline.py))
   - `pytest` unit and integration suite validating Haversine geometry, temporal features, Bayesian seller smoothing & unseen-seller priors, DuckDB integrity & SQL query execution, and live `HistGradientBoosting` inference.

---

## Project Structure

```text
marketplace-sla-retention-analytics/
├── data/
│   ├── raw/                          # 9 Olist Brazilian E-Commerce CSV files
│   └── processed/                    # orders_master.csv & marketplace.duckdb
├── outputs/
│   ├── sla_histgbm_bundle.joblib     # Persisted HistGBM model & seller priors (ROC-AUC 0.8132)
│   ├── project_end_to_end_graph.png  # Layered end-to-end architecture & knowledge graph
│   ├── project_end_to_end_graph.svg  # Vector version of the end-to-end graph
│   ├── project_knowledge_graph.html  # Interactive Graphify vis.js knowledge graph
│   ├── project_knowledge_graph.json  # Machine-readable GraphRAG knowledge graph
│   ├── GRAPH_REPORT.md               # Graphify audit report (communities, god nodes)
│   ├── feature_importance.png        # Baseline Random Forest feature importance
│   ├── feature_importance_advanced.png # HistGBM permutation importance
│   └── csat_dropoff.png              # CSAT collapse across 6 delivery delay buckets
├── sql/
│   └── 01_business_queries.sql       # 4 DuckDB executive analytical queries
├── src/
│   ├── sla_features.py               # Shared Haversine, temporal & Bayesian seller feature module
│   ├── 01_prepare_data.py            # ETL, KPI engineering & DuckDB export
│   ├── 02_sla_model.py               # Baseline Random Forest SLA predictor
│   ├── 03_sla_model_advanced.py      # Leakage-free HistGBM + bundle persistence
│   ├── 04_run_sql_insights.py        # CLI runner for DuckDB analytical queries
│   └── app.py                        # 4-tab Streamlit Control Tower + Live Risk Simulator
├── tests/
│   └── test_pipeline.py              # Unit & integration pytest suite
├── requirements.txt
└── README.md
```

---

## Diagnostic Charts

| HistGBM Permutation Drivers (`ROC-AUC: 0.8132`) | CSAT Collapse by Delivery Window |
| :---: | :---: |
| ![HistGBM Feature Importance](outputs/feature_importance_advanced.png) | ![CSAT Drop-off Curve](outputs/csat_dropoff.png) |

---

## Setup & Usage

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run ETL (generates orders_master.csv & marketplace.duckdb)
python src/01_prepare_data.py

# 4. Run DuckDB executive SQL queries
python src/04_run_sql_insights.py

# 5. Train models & export charts + model bundle
python src/02_sla_model.py
python src/03_sla_model_advanced.py

# 6. Run automated test suite
pytest -v

# 7. Launch the Streamlit Control Tower & Live Risk Simulator
streamlit run src/app.py
```

Interactive knowledge graph: open [outputs/project_knowledge_graph.html](outputs/project_knowledge_graph.html) in any browser (no server required).
