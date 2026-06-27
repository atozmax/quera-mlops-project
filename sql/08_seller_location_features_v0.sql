
DROP TABLE IF EXISTS features.seller_location_features_v0 CASCADE;

CREATE TABLE features.seller_location_features_v0 AS
WITH order_seller AS (
    SELECT
        t.order_id,
        c.customer_state,
        s.seller_state,
        oi.seller_id,

        CASE
            WHEN c.customer_state IS NOT NULL
             AND s.seller_state IS NOT NULL
             AND c.customer_state = s.seller_state
            THEN 1
            ELSE 0
        END AS same_state_flag

    FROM features.order_target_v0 t
    LEFT JOIN staging.customers c
        ON t.customer_id = c.customer_id
    LEFT JOIN staging.order_items oi
        ON t.order_id = oi.order_id
    LEFT JOIN staging.sellers s
        ON oi.seller_id = s.seller_id
),

seller_agg AS (
    SELECT
        order_id,

        COUNT(DISTINCT seller_id)::INTEGER AS seller_count,

        CASE
            WHEN COUNT(DISTINCT seller_id) > 1
            THEN 1
            ELSE 0
        END::INTEGER AS has_multiple_sellers,

        MAX(same_state_flag)::INTEGER AS same_state_any,
        MIN(same_state_flag)::INTEGER AS same_state_all,
        AVG(same_state_flag::NUMERIC) AS same_state_ratio

    FROM order_seller
    GROUP BY order_id
),

seller_state_rank AS (
    SELECT
        order_id,
        seller_state,
        COUNT(*) AS state_count,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY COUNT(*) DESC, seller_state ASC
        ) AS rn
    FROM order_seller
    WHERE seller_state IS NOT NULL
    GROUP BY order_id, seller_state
)

SELECT
    a.order_id,

    COALESCE(r.seller_state, 'unknown') AS main_seller_state,

    a.seller_count,
    a.has_multiple_sellers,

    a.same_state_any,
    a.same_state_all,
    a.same_state_ratio

FROM seller_agg a
LEFT JOIN seller_state_rank r
    ON a.order_id = r.order_id
   AND r.rn = 1;

CREATE INDEX IF NOT EXISTS idx_seller_location_features_v0_order_id
    ON features.seller_location_features_v0(order_id);
