-- 1. SLA Breach Impact on CSAT & Revenue at Risk
SELECT
    CASE WHEN sla_breached = 1 THEN 'SLA Breached' ELSE 'On Time' END AS sla_status,
    COUNT(*) AS total_orders,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS order_share_pct,
    ROUND(AVG(review_score), 2) AS avg_csat,
    ROUND(AVG(dispatch_delay_hrs), 1) AS avg_dispatch_hrs,
    ROUND(AVG(distance_km), 1) AS avg_distance_km,
    ROUND(SUM(order_gmv), 2) AS total_gmv
FROM orders_master
WHERE order_status = 'delivered'
  AND order_delivered_customer_date IS NOT NULL
GROUP BY 1;

-- 2. Cohort Repeat Rate: First Order On-Time vs. Late (uses customer_unique_id!)
WITH customer_first AS (
    SELECT
        customer_unique_id,
        order_purchase_timestamp AS first_order_ts,
        sla_breached AS first_order_late,
        ROW_NUMBER() OVER (PARTITION BY customer_unique_id ORDER BY order_purchase_timestamp) AS rn
    FROM orders_master
    WHERE order_status = 'delivered'
),
repeat_counts AS (
    SELECT
        customer_unique_id,
        COUNT(DISTINCT order_id) AS total_delivered_orders
    FROM orders_master
    WHERE order_status = 'delivered'
    GROUP BY 1
)
SELECT
    CASE WHEN f.first_order_late = 1 THEN 'First Order Late' ELSE 'First Order On Time' END AS cohort_group,
    COUNT(*) AS customers,
    SUM(CASE WHEN r.total_delivered_orders > 1 THEN 1 ELSE 0 END) AS repeat_customers,
    ROUND(100.0 * SUM(CASE WHEN r.total_delivered_orders > 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct
FROM customer_first f
JOIN repeat_counts r ON f.customer_unique_id = r.customer_unique_id
WHERE f.rn = 1
GROUP BY 1;

-- 3. Worst 15 High-Volume Sellers (Providers) by SLA Breach Rate
SELECT
    primary_seller_id AS seller_id,
    seller_state,
    COUNT(*) AS orders,
    ROUND(100.0 * AVG(sla_breached), 2) AS sla_breach_pct,
    ROUND(AVG(dispatch_delay_hrs), 1) AS avg_dispatch_hrs,
    ROUND(AVG(review_score), 2) AS avg_csat,
    ROUND(SUM(order_gmv), 2) AS gmv_handled
FROM orders_master
WHERE order_status = 'delivered' AND primary_seller_id IS NOT NULL
GROUP BY 1, 2
HAVING COUNT(*) >= 100
ORDER BY sla_breach_pct DESC
LIMIT 15;

-- 4. Freight-to-GMV Drag & SLA Performance by Top 12 Categories
SELECT
    category_en,
    COUNT(*) AS orders,
    ROUND(100.0 * AVG(sla_breached), 2) AS sla_breach_pct,
    ROUND(AVG(total_price), 2) AS avg_order_value,
    ROUND(AVG(total_freight), 2) AS avg_freight_cost,
    ROUND(100.0 * SUM(total_freight) / NULLIF(SUM(total_price), 0), 2) AS freight_pct_of_price,
    ROUND(AVG(review_score), 2) AS avg_csat
FROM orders_master
WHERE order_status = 'delivered' AND category_en IS NOT NULL
GROUP BY 1
ORDER BY orders DESC
LIMIT 12;