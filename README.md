# Marketplace SLA, Retention & Unit Economics Control Tower

> **From raw 9-table marketplace logs to a leakage-free SLA risk engine (`ROC-AUC 0.8132`), DuckDB executive analytics, and a live pre-dispatch Control Tower.**

![End-to-End Project Architecture & Knowledge Graph](outputs/project_end_to_end_graph.png)

---

## Why This Project Is Different From Typical Olist / E-Commerce Analyses

Most public analyses of the **Olist Brazilian E-Commerce dataset (`99,441` orders)** stop at descriptive bar charts inside a single notebook. This project is engineered as an **end-to-end production analytics and decision-support system** built around four methodological differentiators:

| Dimension | Typical Olist Notebooks | This Project |
| --- | --- | --- |
| **Retention Cohort Identity** | Often groups by `customer_id`, which Olist generates fresh per order (yielding `0%` repeat buyers). | Partitions by **`customer_unique_id`** (`ROW_NUMBER()` over purchase timestamp) to reveal the true **`3.04% -> 2.51%`** (`-17.4%` relative) repeat-purchase penalty when a customer's *first* order is late. |
| **ML Feature Leakage Prevention** | Often leaks post-delivery columns (`transit_days`, `actual_delivery_days`) or encodes seller averages across the whole dataset before splitting. | Excludes all post-handoff outcomes, splits **75/25 stratified first**, and computes **Bayesian-smoothed (`m=15`) seller historical priors** strictly inside `train_df`—lifting test `ROC-AUC` from **`0.6808`** (Random Forest) to **`0.8132`** (HistGradientBoosting). |
| **Operational Serving Loop** | Static PNG charts only; models never leave the training script. | Shares feature logic in [`src/sla_features.py`](src/sla_features.py), persists the trained model bundle (`286 KB` `.joblib`), and serves a **4-tab Streamlit Control Tower** with a **Live Pre-Dispatch SLA Risk Simulator**. |
| **Engineering Rigor & Auditability** | Ad-hoc notebook cells with no database layer or tests. | Dual-persists to **DuckDB** (`marketplace.duckdb`), separates executive SQL ([`sql/01_business_queries.sql`](sql/01_business_queries.sql)) + CLI runner, enforces invariants via **`pytest` (`5/5` passing)**, and documents every lineage link with **`/graphify`**. |

---

## Executive Findings (Verified Against `marketplace.duckdb`)

Across **`99,441` total orders** (`96,478` delivered, `R$15.42M` delivered GMV, `4.16/5` overall CSAT, `43.6 hrs` median dispatch delay):

### 1. SLA Breaches Cut CSAT by `-1.72` Stars & Expose `R$1.35M` GMV
| Segment | Delivered Orders | Share | Avg CSAT | Avg Dispatch Delay | Avg Distance | Total GMV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **On Time** | `88,644` | `91.89%` | **`4.29 / 5`** | `61.8 hrs` | `588.5 km` | `R$14,066,769.87` |
| **SLA Breached** | `7,826` | `8.11%` | **`2.57 / 5`** | `127.7 hrs` (`>2x`) | `738.8 km` | **`R$1,351,624.96`** |

### 2. The `+2 Day` CSAT Cliff (Non-Linear Satisfaction Collapse)
Customers tolerate minor delays (`0–2 days` late averages `3.92`), then review scores collapse sharply once an order crosses `+2 days` past the promised window:

| Delivery Window (`sla_delay_days`) | Orders | Avg Review Score (1–5) |
| --- | ---: | ---: |
| `Early >5d` | `79,765` | **`4.31`** |
| `Early 0–5d` | `8,879` | **`4.15`** |
| `Late 0–2d` | `2,117` | **`3.92`** |
| `Late 2–5d` | `1,498` | **`2.81`** *(-1.11 cliff)* |
| `Late 5–10d` | `1,912` | **`1.89`** |
| `Late >10d` | `2,299` | **`1.70`** |

### 3. First-Order Late Deliveries Permanently Damage Repeat Retention
| First-Order Cohort (`customer_unique_id`) | Customers | Repeat Buyers | Repeat Rate |
| --- | ---: | ---: | ---: |
| **First Order On Time** | `85,754` | `2,610` | **`3.04%`** |
| **First Order Late** | `7,604` | `191` | **`2.51%`** *(-17.4% relative loss)* |

### 4. Geographic & Seller Concentration of SLA Risk
- **Regional Inequality (states `>= 100` orders):** Northeast states suffer nearly **3x** the `8.11%` national breach rate — **`AL` (`23.93%`)**, **`MA` (`19.67%`)**, **`PI` (`15.97%`)**, **`CE` (`15.32%`)**, **`SE` (`15.22%`)** — compared with **`PR` (`5.00%`)**, **`AM` (`4.14%`)**, and **`RO` (`2.88%`)**.
- **High-Volume Seller Outliers (`>= 100` orders):** Top-breach sellers reach **`23.20%`** (`388` orders, `106.0 hrs` avg dispatch) and **`22.22%`** (`108` orders, `2.39` avg CSAT), demonstrating that seller-side dispatch latency is an actionable lever.
- **Category Freight-to-GMV Drag:** Among top-12 volume categories, `furniture_decor` carries **`23.55%`** freight-to-price drag (`8.56%` SLA breach) and `housewares` **`23.17%`**, versus `watches_gifts` at **`8.45%`**.

---

## Model Evolution: Baseline Random Forest → Leakage-Free HistGBM

| Aspect | Baseline ([`src/02_sla_model.py`](src/02_sla_model.py)) | Advanced ([`src/03_sla_model_advanced.py`](src/03_sla_model_advanced.py)) |
| --- | --- | --- |
| **Algorithm** | `RandomForestClassifier` (`n_estimators=150, max_depth=10, class_weight="balanced"`) | `HistGradientBoostingClassifier` (`max_iter=250, lr=0.06, max_depth=6, class_weight="balanced"`) |
| **Feature Count** | `7` static/geo/operational features | **`15`** features (+ `est_sla_days`, `purchase_month/dow/hour`, `is_weekend`, Bayesian seller priors) |
| **Seller History** | None | **Leakage-free Bayesian smoothing (`m=15`)** fitted strictly on `train_df` |
| **Top Risk Drivers** | `dispatch_delay_hrs` (`>0.51`), `distance_km` (`~0.16`) | Permutation importance: `est_sla_days` (`~0.116`), `purchase_month` (`~0.084`), `dispatch_delay_hrs` (`~0.083`), `seller_hist_breach_rate` (`~0.040`) |
| **Test ROC-AUC** | `0.6808` | **`0.8132`** (`+0.1324` lift; `68%` recall on breached orders) |

| HistGBM Permutation Drivers (`ROC-AUC: 0.8132`) | CSAT Collapse by Delivery Window |
| :---: | :---: |
| ![HistGBM Feature Importance](outputs/feature_importance_advanced.png) | ![CSAT Drop-off Curve](outputs/csat_dropoff.png) |

---

## What I Built (End-to-End Architecture)

1. **Shared Feature & Geometry Layer ([`src/sla_features.py`](src/sla_features.py))**
   - Single source of truth for `haversine_km()`, `add_temporal_features()`, `fit_seller_encodings()`, `apply_seller_encodings()`, and `SLA_MODEL_FEATURES`, preventing training-serving skew.
2. **ETL & KPI Warehouse Builder ([`src/01_prepare_data.py`](src/01_prepare_data.py))**
   - Left-joins `9` raw Olist CSVs (`orders`, `order_items`, `order_payments`, `order_reviews`, `customers`, `sellers`, `products`, `product_category_name_translation`, `geolocation`) at order grain, deduplicates zip lat/lng by median, filters corrupt negative durations, and writes `data/processed/orders_master.csv` + `data/processed/marketplace.duckdb`.
3. **Executive SQL Analytics & CLI Runner ([`sql/01_business_queries.sql`](sql/01_business_queries.sql), [`src/04_run_sql_insights.py`](src/04_run_sql_insights.py))**
   - Four analytical DuckDB queries covering revenue at risk, `customer_unique_id` repeat retention, worst high-volume sellers, and category freight drag.
4. **Model Training & Artifact Persistence ([`src/02_sla_model.py`](src/02_sla_model.py), [`src/03_sla_model_advanced.py`](src/03_sla_model_advanced.py))**
   - Generates diagnostic charts and persists [`outputs/sla_histgbm_bundle.joblib`](outputs/sla_histgbm_bundle.joblib) (`286 KB`) with trained model, feature list, and seller lookup priors.
5. **4-Tab Streamlit Control Tower + Live Risk Simulator ([`src/app.py`](src/app.py))**
   - Sidebar zone filter + 5 KPI cards + 4 interactive tabs: **Operations & SLA Risk**, **Cohort Retention & CSAT**, **Unit Economics & Sellers**, and **Live SLA Risk Simulator** (real-time pre-dispatch breach scoring & mitigation guidance).
6. **Automated Verification & Knowledge Graph ([`tests/test_pipeline.py`](tests/test_pipeline.py), `outputs/`)**
   - `pytest` unit/integration suite (`5/5` passing) + interactive `/graphify` knowledge graph ([`outputs/project_knowledge_graph.html`](outputs/project_knowledge_graph.html), `95` nodes, `194` edges, `7` communities).

---

## Repository Structure

```text
marketplace-sla-retention-analytics/
├── data/
│   ├── raw/                            # 9 Olist Brazilian E-Commerce CSV files (gitignored)
│   └── processed/                      # orders_master.csv & marketplace.duckdb (gitignored)
├── outputs/
│   ├── sla_histgbm_bundle.joblib       # Persisted HistGBM model & seller priors (ROC-AUC 0.8132)
│   ├── project_end_to_end_graph.png    # 6-stage layered architecture & knowledge graph
│   ├── project_end_to_end_graph.svg    # Vector SVG version of the end-to-end graph
│   ├── project_knowledge_graph.html    # Interactive Graphify vis.js knowledge graph
│   ├── project_knowledge_graph.json    # GraphRAG-ready knowledge graph JSON
│   ├── GRAPH_REPORT.md                 # Graphify audit report (god nodes & communities)
│   ├── feature_importance.png          # Baseline Random Forest feature importance
│   ├── feature_importance_advanced.png # HistGBM permutation importance
│   └── csat_dropoff.png                # CSAT collapse across 6 delivery delay windows
├── sql/
│   └── 01_business_queries.sql         # 4 DuckDB executive analytical queries
├── src/
│   ├── sla_features.py                 # Shared Haversine, temporal & Bayesian seller feature module
│   ├── 01_prepare_data.py              # ETL, KPI engineering & DuckDB export
│   ├── 02_sla_model.py                 # Baseline Random Forest SLA predictor
│   ├── 03_sla_model_advanced.py        # Leakage-free HistGBM + bundle persistence
│   ├── 04_run_sql_insights.py          # CLI runner for DuckDB analytical queries
│   └── app.py                          # 4-tab Streamlit Control Tower + Live Risk Simulator
├── tests/
│   └── test_pipeline.py                # Unit & integration pytest suite (5/5 passing)
├── requirements.txt                    # Pinned Python & test dependencies
└── README.md
```

---

## Quickstart

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download Olist CSVs into data/raw/ and run ETL
python src/01_prepare_data.py

# 4. Run DuckDB executive SQL queries
python src/04_run_sql_insights.py

# 5. Train models, generate charts & persist HistGBM bundle
python src/02_sla_model.py
python src/03_sla_model_advanced.py

# 6. Run automated verification suite
pytest -v

# 7. Launch the Streamlit Control Tower & Live Risk Simulator
streamlit run src/app.py
```

To explore the interactive project graph offline, open [`outputs/project_knowledge_graph.html`](outputs/project_knowledge_graph.html) in any browser.
