# Graph Report - marketplace-sla-retention-analytics  (2026-12-18)

## Corpus Check
- Corpus is ~45,706 words - fits in a single context window. You may not need a graph.

## Summary
- 95 nodes · 194 edges · 7 communities (6 shown, 1 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 13 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- ETL Pipeline & Baseline RF
- Advanced HistGBM & Shared Features
- DuckDB SQL, Tests & Docs
- Streamlit Control Tower & Simulator
- SQL Business Analytics & Tabs
- Order Aggregations & CSAT Curve

## God Nodes (most connected - your core abstractions)
1. `train_and_export()` - 14 edges
2. `main()` - 12 edges
3. `add_temporal_features()` - 8 edges
4. `fit_seller_encodings()` - 8 edges
5. `haversine_km()` - 7 edges
6. `Baseline Model: RandomForestClassifier (7 Features, ROC-AUC 0.6808)` - 7 edges
7. `Advanced Model: HistGradientBoostingClassifier (15 Features, ROC-AUC 0.8132)` - 7 edges
8. `run_all_queries()` - 6 edges
9. `predict_sla_risk()` - 6 edges
10. `apply_seller_encodings()` - 6 edges

## Surprising Connections (you probably didn't know these)
- `train_and_export()` --shares_data_with--> `Chart: CSAT Collapse by Delivery Delay (outputs/csat_dropoff.png)`  [EXTRACTED]
  src/03_sla_model_advanced.py → outputs/csat_dropoff.png
- `Chart: CSAT Collapse by Delivery Delay (outputs/csat_dropoff.png)` --references--> `Dashboard Tab 2: Cohort Retention & CSAT (On-Time vs Late Repeat Rate & CSAT)`  [EXTRACTED]
  outputs/csat_dropoff.png → src/app.py
- `SQL Q1: SLA Breach Impact (CSAT 4.29->2.57, R$1.35M GMV at Risk)` --semantically_similar_to--> `Dashboard Tab 2: Cohort Retention & CSAT (On-Time vs Late Repeat Rate & CSAT)`  [INFERRED] [semantically similar]
  sql/01_business_queries.sql → src/app.py
- `SQL Q2: Cohort Repeat Rate (3.04% First-Order On-Time vs 2.51% Late)` --semantically_similar_to--> `Dashboard Tab 2: Cohort Retention & CSAT (On-Time vs Late Repeat Rate & CSAT)`  [INFERRED] [semantically similar]
  sql/01_business_queries.sql → src/app.py
- `SQL Q3: Worst 15 High-Volume Sellers (>=100 Orders by Breach %)` --semantically_similar_to--> `Dashboard Tab 3: Unit Economics & Top 15 High-Risk Sellers (>=50 Orders)`  [INFERRED] [semantically similar]
  sql/01_business_queries.sql → src/app.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **ETL Pipeline: 9 Raw Olist CSVs -> Shared Features -> orders_master** — src_01_prepare_data, src_sla_features_haversine_km, src_01_prepare_data_order_grain_aggregations, src_01_prepare_data_orders_master_csv, src_01_prepare_data_marketplace_duckdb [EXTRACTED 1.00]
- **End-to-End ML Loop: sla_features -> HistGBM (0.8132) -> Joblib Bundle -> Tab 4 Simulator** — src_sla_features, src_03_sla_model_advanced_histgbm, src_03_sla_model_advanced_bundle, src_app_predict_sla_risk, src_app_tab4_risk_simulator [EXTRACTED 1.00]
- **Verification & BI Layer: DuckDB SQL + Pytest Suite + Control Tower** — sql_01_business_queries_sql, src_04_run_sql_insights, tests_test_pipeline, src_app_main [INFERRED 0.95]

## Communities (7 total, 1 thin omitted)

### Community 0 - "ETL Pipeline & Baseline RF"
Cohesion: 0.18
Nodes (14): Chart: Baseline Random Forest Drivers (outputs/feature_importance.png), RF Importance Ranking (dispatch_delay_hrs >0.51, distance_km ~0.16), Geo Deduplication (Median Lat/Lng per Zip Prefix), Operational KPIs: dispatch_delay_hrs, transit_days, actual_delivery_days, Economics & Geo KPIs: order_gmv, freight_to_price_ratio, distance_km, is_same_state, Target KPIs: sla_breached & sla_delay_days (8.11% Delivered Breach), Processed Master CSV: data/processed/orders_master.csv (99,441 Rows), Raw CSV: olist_customers_dataset.csv (customer_unique_id, Zip, State) (+6 more)

### Community 1 - "Advanced HistGBM & Shared Features"
Cohesion: 0.17
Nodes (9): Chart: Advanced HistGBM Permutation Importance (outputs/feature_importance_advanced.png), HistGBM Permutation Drivers (est_sla_days 0.116, purchase_month 0.084, dispatch_delay_hrs 0.083), Advanced Model: HistGradientBoostingClassifier (15 Features, ROC-AUC 0.8132), train_and_export(), Dashboard Tab 1: Operations & SLA Risk (Zone Breach % & Order Status Funnel), add_temporal_features(), apply_seller_encodings(), fit_seller_encodings() (+1 more)

### Community 2 - "DuckDB SQL, Tests & Docs"
Cohesion: 0.18
Nodes (8): README.md (Architecture, Verified Metrics & Usage Guide), requirements.txt (Pinned Python & Test Dependencies), DuckDB Store: data/processed/marketplace.duckdb (Table: orders_master), load_queries(), run_all_queries(), test_bayesian_seller_encoding_and_unseen_fallback(), test_haversine_km_accuracy(), test_orders_master_integrity_and_duckdb_queries()

### Community 3 - "Streamlit Control Tower & Simulator"
Cohesion: 0.24
Nodes (7): Persisted Model Bundle: outputs/sla_histgbm_bundle.joblib (286 KB), load_data(), load_model_bundle(), main(), predict_sla_risk(), Dashboard Tab 4: Live Pre-Dispatch SLA Risk Simulator, test_saved_histgbm_bundle_and_predict_helper()

### Community 4 - "SQL Business Analytics & Tabs"
Cohesion: 0.23
Nodes (10): SQL Q1: SLA Breach Impact (CSAT 4.29->2.57, R$1.35M GMV at Risk), SQL Q2: Cohort Repeat Rate (3.04% First-Order On-Time vs 2.51% Late), SQL Q3: Worst 15 High-Volume Sellers (>=100 Orders by Breach %), SQL Q4: Freight-to-GMV Drag & SLA by Top 12 Categories, Raw CSV: product_category_name_translation.csv (PT->EN Mapping), Raw CSV: olist_products_dataset.csv (Category & Weight g), Control Tower KPI Row (96,478 Delivered Orders, GMV, Breach %, CSAT, Dispatch Delay), Sidebar Filter: Customer State / Zone Multiselect (+2 more)

### Community 6 - "Order Aggregations & CSAT Curve"
Cohesion: 0.32
Nodes (7): Chart: CSAT Collapse by Delivery Delay (outputs/csat_dropoff.png), Early >5d Window (~4.31 Avg CSAT), Late >10d Window (~1.68 Avg CSAT Collapse), Order-Grain Aggregations (items_agg, payments_agg, reviews_agg), Raw CSV: olist_order_payments_dataset.csv (Payment Value & Type), Raw CSV: olist_order_reviews_dataset.csv (Review Score 1-5), CSAT Delay Bucketing (6 Windows: Early >5d to Late >10d)

## Knowledge Gaps
- **2 isolated node(s):** `Raw CSV: olist_order_payments_dataset.csv (Payment Value & Type)`, `requirements.txt (Pinned Python & Test Dependencies)`
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 15 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **1 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Advanced Model: HistGradientBoostingClassifier (15 Features, ROC-AUC 0.8132)` connect `Advanced HistGBM & Shared Features` to `Streamlit Control Tower & Simulator`?**
  _High betweenness centrality (0.026) - this node is a cross-community bridge._
- **What connects `Raw CSV: olist_order_payments_dataset.csv (Payment Value & Type)`, `requirements.txt (Pinned Python & Test Dependencies)` to the rest of the system?**
  _2 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Why does `Processed Master CSV: data/processed/orders_master.csv (99,441 Rows)` connect `ETL Pipeline & Baseline RF` to `Advanced HistGBM & Shared Features`, `Streamlit Control Tower & Simulator`, `ML & Visualization Libraries`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._