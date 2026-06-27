
CREATE SCHEMA IF NOT EXISTS features;

DROP TABLE IF EXISTS features.order_late_features_v0 CASCADE;

SET max_parallel_workers_per_gather = 0;
SET work_mem = '4MB';

CREATE TABLE features.order_late_features_v0 AS
SELECT
    -- Entity key
    t.order_id,

    -- Target
    t.is_late,

    -- Kept only for time-based dataset splitting, not model input
    t.order_purchase_timestamp,

    -- Order time features
    ot.purchase_hour,
    ot.purchase_day_of_week,
    ot.purchase_month,
    ot.is_weekend,
    ot.approval_delay_hours,
    ot.estimated_delivery_days,

    -- Location features
    cf.customer_state,
    sl.main_seller_state,

    CASE
        WHEN cf.customer_state IS NOT NULL
         AND sl.main_seller_state IS NOT NULL
         AND cf.customer_state = sl.main_seller_state
        THEN 1
        ELSE 0
    END::INTEGER AS same_state,

    -- Item and shipment features
    it.item_count,
    it.unique_product_count,
    sl.seller_count,
    sl.has_multiple_sellers,

    it.total_price,
    it.total_freight,
    it.freight_ratio,

    -- Reduced payment features
    pf.payment_count,
    pf.max_payment_installments,

    -- Product features
    pr.main_product_category,
    pr.total_weight_g,
    pr.total_volume_cm3,

    -- Dataset metadata
    'v0'::TEXT AS dataset_version,
    NOW() AS created_at

FROM features.order_target_v0 t

LEFT JOIN features.order_time_features_v0 ot
    ON t.order_id = ot.order_id

LEFT JOIN features.customer_features_v0 cf
    ON t.order_id = cf.order_id

LEFT JOIN features.item_features_v0 it
    ON t.order_id = it.order_id

LEFT JOIN features.payment_features_v0 pf
    ON t.order_id = pf.order_id

LEFT JOIN features.product_features_v0 pr
    ON t.order_id = pr.order_id

LEFT JOIN features.seller_location_features_v0 sl
    ON t.order_id = sl.order_id;
