
DROP TABLE IF EXISTS features.customer_features_v0 CASCADE;

CREATE TABLE features.customer_features_v0 AS
SELECT
    t.order_id,

    c.customer_state

FROM features.order_target_v0 t
LEFT JOIN staging.customers c
    ON t.customer_id = c.customer_id;

CREATE INDEX IF NOT EXISTS idx_customer_features_v0_order_id
    ON features.customer_features_v0(order_id);
