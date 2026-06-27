
DROP TABLE IF EXISTS features.item_features_v0 CASCADE;

CREATE TABLE features.item_features_v0 AS
SELECT
    t.order_id,

    COUNT(oi.order_item_id)::INTEGER AS item_count,
    COUNT(DISTINCT oi.product_id)::INTEGER AS unique_product_count,
    COUNT(DISTINCT oi.seller_id)::INTEGER AS seller_count,

    SUM(oi.price) AS total_price,
    AVG(oi.price) AS avg_item_price,
    MAX(oi.price) AS max_item_price,

    SUM(oi.freight_value) AS total_freight,
    AVG(oi.freight_value) AS avg_freight_value,
    MAX(oi.freight_value) AS max_freight_value,

    CASE
        WHEN SUM(oi.price) > 0
        THEN ROUND(SUM(oi.freight_value) / SUM(oi.price), 6)
        ELSE NULL
    END AS freight_ratio

FROM features.order_target_v0 t
LEFT JOIN staging.order_items oi
    ON t.order_id = oi.order_id

GROUP BY t.order_id;

CREATE INDEX IF NOT EXISTS idx_item_features_v0_order_id
    ON features.item_features_v0(order_id);
