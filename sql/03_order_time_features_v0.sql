
DROP TABLE IF EXISTS features.order_time_features_v0 CASCADE;

CREATE TABLE features.order_time_features_v0 AS
SELECT
    order_id,

    EXTRACT(HOUR FROM order_purchase_timestamp)::INTEGER AS purchase_hour,
    EXTRACT(DOW FROM order_purchase_timestamp)::INTEGER AS purchase_day_of_week,
    EXTRACT(MONTH FROM order_purchase_timestamp)::INTEGER AS purchase_month,

    CASE
        WHEN EXTRACT(DOW FROM order_purchase_timestamp) IN (0, 6)
        THEN 1
        ELSE 0
    END::INTEGER AS is_weekend,

    CASE
        WHEN order_approved_at IS NOT NULL
        THEN ROUND(
            EXTRACT(EPOCH FROM (order_approved_at - order_purchase_timestamp)) / 3600.0,
            3
        )
        ELSE NULL
    END AS approval_delay_hours,

    (
        DATE(order_estimated_delivery_date)
        - DATE(order_purchase_timestamp)
    )::INTEGER AS estimated_delivery_days

FROM features.order_target_v0;

CREATE INDEX IF NOT EXISTS idx_order_time_features_v0_order_id
    ON features.order_time_features_v0(order_id);
