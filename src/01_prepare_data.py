import duckdb
import numpy as np
import pandas as pd
from pathlib import Path

from sla_features import haversine_km

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load raw CSVs
orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv")
items = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
payments = pd.read_csv(RAW_DIR / "olist_order_payments_dataset.csv")
reviews = pd.read_csv(RAW_DIR / "olist_order_reviews_dataset.csv")
customers = pd.read_csv(RAW_DIR / "olist_customers_dataset.csv")
sellers = pd.read_csv(RAW_DIR / "olist_sellers_dataset.csv")
products = pd.read_csv(RAW_DIR / "olist_products_dataset.csv")
cat_trans = pd.read_csv(RAW_DIR / "product_category_name_translation.csv")
geo = pd.read_csv(RAW_DIR / "olist_geolocation_dataset.csv")

# 2. Parse timestamps
date_cols = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]
for col in date_cols:
    orders[col] = pd.to_datetime(orders[col], errors="coerce")

# 3. Deduplicate geolocation by zip prefix (median lat/lng)
geo_clean = (
    geo.groupby("geolocation_zip_code_prefix", as_index=False)[
        ["geolocation_lat", "geolocation_lng"]
    ]
    .median()
)

# 4. Aggregate items, payments, and reviews to order grain
items_agg = (
    items.groupby("order_id", as_index=False)
    .agg(
        item_count=("order_item_id", "count"),
        primary_seller_id=("seller_id", "first"),
        primary_product_id=("product_id", "first"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
    )
)
payments_agg = (
    payments.groupby("order_id", as_index=False)
    .agg(
        total_payment=("payment_value", "sum"),
        payment_type=("payment_type", "first"),
    )
)
reviews_agg = (
    reviews.groupby("order_id", as_index=False)
    .agg(review_score=("review_score", "mean"))
)

# Map English category name
products = products.merge(cat_trans, on="product_category_name", how="left")
products["category_en"] = products["product_category_name_english"].fillna("unknown")

# 5. Build master analytical table
df = (
    orders.merge(customers, on="customer_id", how="left")
    .merge(items_agg, on="order_id", how="left")
    .merge(payments_agg, on="order_id", how="left")
    .merge(reviews_agg, on="order_id", how="left")
    .merge(sellers, left_on="primary_seller_id", right_on="seller_id", how="left")
    .merge(
        products[["product_id", "category_en", "product_weight_g"]],
        left_on="primary_product_id",
        right_on="product_id",
        how="left",
    )
    .merge(
        geo_clean.rename(
            columns={
                "geolocation_zip_code_prefix": "customer_zip_code_prefix",
                "geolocation_lat": "cust_lat",
                "geolocation_lng": "cust_lng",
            }
        ),
        on="customer_zip_code_prefix",
        how="left",
    )
    .merge(
        geo_clean.rename(
            columns={
                "geolocation_zip_code_prefix": "seller_zip_code_prefix",
                "geolocation_lat": "seller_lat",
                "geolocation_lng": "seller_lng",
            }
        ),
        on="seller_zip_code_prefix",
        how="left",
    )
)

# 6. Engineer operational KPIs
df["order_gmv"] = df["total_price"].fillna(0) + df["total_freight"].fillna(0)
df["freight_to_price_ratio"] = np.where(
    df["total_price"] > 0, df["total_freight"] / df["total_price"], np.nan
)
df["distance_km"] = haversine_km(
    df["seller_lat"], df["seller_lng"], df["cust_lat"], df["cust_lng"]
)
df["dispatch_delay_hrs"] = (
    df["order_delivered_carrier_date"] - df["order_approved_at"]
).dt.total_seconds() / 3600.0
df["transit_days"] = (
    df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]
).dt.total_seconds() / 86400.0
df["actual_delivery_days"] = (
    df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
).dt.total_seconds() / 86400.0
df["sla_delay_days"] = (
    df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
).dt.total_seconds() / 86400.0
df["sla_breached"] = np.where(
    df["order_delivered_customer_date"].notna()
    & (df["order_delivered_customer_date"] > df["order_estimated_delivery_date"]),
    1,
    0,
)
df["is_same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

# Drop corrupt negative delivery durations
valid_mask = df["actual_delivery_days"].isna() | (df["actual_delivery_days"] >= 0)
df = df[valid_mask].copy()

# Save processed CSV & DuckDB database
df.to_csv(OUT_DIR / "orders_master.csv", index=False)

con = duckdb.connect(str(OUT_DIR / "marketplace.duckdb"))
con.execute("DROP TABLE IF EXISTS orders_master")
con.execute("CREATE TABLE orders_master AS SELECT * FROM df")
con.close()

print(f"Saved {len(df):,} rows to data/processed/orders_master.csv & marketplace.duckdb")
print("Order status breakdown:")
print(df["order_status"].value_counts().head(5))
print(f"Delivered SLA Breach Rate: {df[df['order_status']=='delivered']['sla_breached'].mean()*100:.2f}%")