
DROP TABLE IF EXISTS features.payment_features_v0 CASCADE;

CREATE TABLE features.payment_features_v0 AS
WITH payment_base AS (
    SELECT
        t.order_id,
        p.payment_type,
        p.payment_installments,
        p.payment_value
    FROM features.order_target_v0 t
    LEFT JOIN staging.order_payments p
        ON t.order_id = p.order_id
),

payment_agg AS (
    SELECT
        order_id,

        COUNT(payment_type)::INTEGER AS payment_count,
        SUM(payment_value) AS total_payment_value,
        MAX(payment_installments)::INTEGER AS max_payment_installments,

        MAX(CASE WHEN payment_type = 'credit_card' THEN 1 ELSE 0 END)::INTEGER AS has_credit_card,
        MAX(CASE WHEN payment_type = 'boleto' THEN 1 ELSE 0 END)::INTEGER AS has_boleto,
        MAX(CASE WHEN payment_type = 'voucher' THEN 1 ELSE 0 END)::INTEGER AS has_voucher,
        MAX(CASE WHEN payment_type = 'debit_card' THEN 1 ELSE 0 END)::INTEGER AS has_debit_card

    FROM payment_base
    GROUP BY order_id
),

payment_type_rank AS (
    SELECT
        order_id,
        payment_type,
        COUNT(*) AS type_count,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY COUNT(*) DESC, payment_type ASC
        ) AS rn
    FROM payment_base
    WHERE payment_type IS NOT NULL
    GROUP BY order_id, payment_type
)

SELECT
    a.order_id,
    a.payment_count,
    a.total_payment_value,
    a.max_payment_installments,
    COALESCE(r.payment_type, 'unknown') AS main_payment_type,
    a.has_credit_card,
    a.has_boleto,
    a.has_voucher,
    a.has_debit_card

FROM payment_agg a
LEFT JOIN payment_type_rank r
    ON a.order_id = r.order_id
   AND r.rn = 1;

CREATE INDEX IF NOT EXISTS idx_payment_features_v0_order_id
    ON features.payment_features_v0(order_id);
