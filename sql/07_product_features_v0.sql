
DROP TABLE IF EXISTS features.product_features_v0 CASCADE;

CREATE TABLE features.product_features_v0 AS
WITH item_product AS (
    SELECT
        t.order_id,
        oi.product_id,

        COALESCE(
            tr.product_category_name_english,
            p.product_category_name,
            'unknown'
        ) AS product_category,

        p.product_weight_g,
        p.product_volume_cm3,
        p.product_photos_qty,
        p.product_description_length

    FROM features.order_target_v0 t
    LEFT JOIN staging.order_items oi
        ON t.order_id = oi.order_id
    LEFT JOIN staging.products p
        ON oi.product_id = p.product_id
    LEFT JOIN staging.product_category_translation tr
        ON p.product_category_name = tr.product_category_name
),

product_agg AS (
    SELECT
        order_id,

        SUM(product_weight_g) AS total_weight_g,
        AVG(product_weight_g) AS avg_weight_g,
        MAX(product_weight_g) AS max_weight_g,

        SUM(product_volume_cm3) AS total_volume_cm3,
        AVG(product_volume_cm3) AS avg_volume_cm3,
        MAX(product_volume_cm3) AS max_volume_cm3,

        AVG(product_photos_qty) AS avg_product_photos_qty,
        AVG(product_description_length) AS avg_product_description_length

    FROM item_product
    GROUP BY order_id
),

category_rank AS (
    SELECT
        order_id,
        product_category,
        COUNT(*) AS category_count,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY COUNT(*) DESC, product_category ASC
        ) AS rn
    FROM item_product
    WHERE product_category IS NOT NULL
    GROUP BY order_id, product_category
)

SELECT
    a.order_id,

    COALESCE(r.product_category, 'unknown') AS main_product_category,

    a.total_weight_g,
    a.avg_weight_g,
    a.max_weight_g,

    a.total_volume_cm3,
    a.avg_volume_cm3,
    a.max_volume_cm3,

    a.avg_product_photos_qty,
    a.avg_product_description_length

FROM product_agg a
LEFT JOIN category_rank r
    ON a.order_id = r.order_id
   AND r.rn = 1;

CREATE INDEX IF NOT EXISTS idx_product_features_v0_order_id
    ON features.product_features_v0(order_id);
