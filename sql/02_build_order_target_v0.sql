
CREATE SCHEMA IF NOT EXISTS features;

DROP TABLE IF EXISTS features.order_target_v0 CASCADE;

CREATE TABLE features.order_target_v0 AS
SELECT
    order_id,
    customer_id,

    order_purchase_timestamp,
    order_approved_at,
    order_estimated_delivery_date,
    order_delivered_customer_date,

    DATE(order_delivered_customer_date) AS actual_delivery_date,
    DATE(order_estimated_delivery_date) AS estimated_delivery_date,

    (
        DATE(order_delivered_customer_date)
        - DATE(order_estimated_delivery_date)
    )::INTEGER AS delivery_delay_days,

    CASE
        WHEN DATE(order_delivered_customer_date) > DATE(order_estimated_delivery_date)
        THEN 1
        ELSE 0
    END::INTEGER AS is_late,

    'v0'::TEXT AS dataset_version,
    NOW() AS created_at

FROM staging.orders

WHERE order_status = 'delivered'
  AND order_purchase_timestamp IS NOT NULL
  AND order_delivered_customer_date IS NOT NULL
  AND order_estimated_delivery_date IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_order_target_v0_order_id
    ON features.order_target_v0(order_id);

CREATE INDEX IF NOT EXISTS idx_order_target_v0_customer_id
    ON features.order_target_v0(customer_id);

CREATE INDEX IF NOT EXISTS idx_order_target_v0_purchase_ts
    ON features.order_target_v0(order_purchase_timestamp);
