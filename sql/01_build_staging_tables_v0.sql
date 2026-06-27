
CREATE SCHEMA IF NOT EXISTS staging;

-- -----------------------------
-- Drop old staging tables
-- -----------------------------
DROP TABLE IF EXISTS staging.orders CASCADE;
DROP TABLE IF EXISTS staging.customers CASCADE;
DROP TABLE IF EXISTS staging.sellers CASCADE;
DROP TABLE IF EXISTS staging.order_items CASCADE;
DROP TABLE IF EXISTS staging.order_payments CASCADE;
DROP TABLE IF EXISTS staging.products CASCADE;
DROP TABLE IF EXISTS staging.product_category_translation CASCADE;

-- -----------------------------
-- Orders
-- -----------------------------
CREATE TABLE staging.orders AS
SELECT
    order_id::TEXT AS order_id,
    customer_id::TEXT AS customer_id,
    NULLIF(trim(order_status), '')::TEXT AS order_status,

    staging.to_timestamp_or_null(order_purchase_timestamp) AS order_purchase_timestamp,
    staging.to_timestamp_or_null(order_approved_at) AS order_approved_at,
    staging.to_timestamp_or_null(order_delivered_carrier_date) AS order_delivered_carrier_date,
    staging.to_timestamp_or_null(order_delivered_customer_date) AS order_delivered_customer_date,
    staging.to_timestamp_or_null(order_estimated_delivery_date) AS order_estimated_delivery_date

FROM raw.olist_orders_dataset;

-- -----------------------------
-- Customers
-- -----------------------------
CREATE TABLE staging.customers AS
SELECT
    customer_id::TEXT AS customer_id,
    customer_unique_id::TEXT AS customer_unique_id,

    LPAD(NULLIF(trim(customer_zip_code_prefix), ''), 5, '0') AS customer_zip_code_prefix,
    lower(NULLIF(trim(customer_city), '')) AS customer_city,
    upper(NULLIF(trim(customer_state), '')) AS customer_state

FROM raw.olist_customers_dataset;

-- -----------------------------
-- Sellers
-- -----------------------------
CREATE TABLE staging.sellers AS
SELECT
    seller_id::TEXT AS seller_id,

    LPAD(NULLIF(trim(seller_zip_code_prefix), ''), 5, '0') AS seller_zip_code_prefix,
    lower(NULLIF(trim(seller_city), '')) AS seller_city,
    upper(NULLIF(trim(seller_state), '')) AS seller_state

FROM raw.olist_sellers_dataset;

-- -----------------------------
-- Order items
-- -----------------------------
CREATE TABLE staging.order_items AS
SELECT
    order_id::TEXT AS order_id,
    staging.to_int_or_null(order_item_id) AS order_item_id,
    product_id::TEXT AS product_id,
    seller_id::TEXT AS seller_id,
    staging.to_timestamp_or_null(shipping_limit_date) AS shipping_limit_date,
    staging.to_numeric_or_null(price) AS price,
    staging.to_numeric_or_null(freight_value) AS freight_value

FROM raw.olist_order_items_dataset;

-- -----------------------------
-- Order payments
-- -----------------------------
CREATE TABLE staging.order_payments AS
SELECT
    order_id::TEXT AS order_id,
    staging.to_int_or_null(payment_sequential) AS payment_sequential,

    CASE
        WHEN payment_type IS NULL OR trim(payment_type) = '' THEN 'unknown'
        WHEN lower(trim(payment_type)) = 'not_defined' THEN 'other'
        ELSE lower(trim(payment_type))
    END AS payment_type,

    staging.to_int_or_null(payment_installments) AS payment_installments,
    staging.to_numeric_or_null(payment_value) AS payment_value

FROM raw.olist_order_payments_dataset;

-- -----------------------------
-- Products
-- -----------------------------
CREATE TABLE staging.products AS
SELECT
    product_id::TEXT AS product_id,

    COALESCE(NULLIF(trim(product_category_name), ''), 'unknown') AS product_category_name,

    staging.to_int_or_null(product_name_lenght) AS product_name_length,
    staging.to_int_or_null(product_description_lenght) AS product_description_length,
    staging.to_int_or_null(product_photos_qty) AS product_photos_qty,

    staging.to_numeric_or_null(product_weight_g) AS product_weight_g,
    staging.to_numeric_or_null(product_length_cm) AS product_length_cm,
    staging.to_numeric_or_null(product_height_cm) AS product_height_cm,
    staging.to_numeric_or_null(product_width_cm) AS product_width_cm,

    (
        staging.to_numeric_or_null(product_length_cm)
        * staging.to_numeric_or_null(product_height_cm)
        * staging.to_numeric_or_null(product_width_cm)
    ) AS product_volume_cm3

FROM raw.olist_products_dataset;

-- -----------------------------
-- Product category translation
-- -----------------------------
CREATE TABLE staging.product_category_translation AS
SELECT
    product_category_name::TEXT AS product_category_name,
    product_category_name_english::TEXT AS product_category_name_english

FROM raw.product_category_name_translation;

-- -----------------------------
-- Indexes
-- -----------------------------
CREATE INDEX IF NOT EXISTS idx_staging_orders_order_id
    ON staging.orders(order_id);

CREATE INDEX IF NOT EXISTS idx_staging_orders_customer_id
    ON staging.orders(customer_id);

CREATE INDEX IF NOT EXISTS idx_staging_customers_customer_id
    ON staging.customers(customer_id);

CREATE INDEX IF NOT EXISTS idx_staging_order_items_order_id
    ON staging.order_items(order_id);

CREATE INDEX IF NOT EXISTS idx_staging_order_items_product_id
    ON staging.order_items(product_id);

CREATE INDEX IF NOT EXISTS idx_staging_order_items_seller_id
    ON staging.order_items(seller_id);

CREATE INDEX IF NOT EXISTS idx_staging_order_payments_order_id
    ON staging.order_payments(order_id);

CREATE INDEX IF NOT EXISTS idx_staging_products_product_id
    ON staging.products(product_id);

CREATE INDEX IF NOT EXISTS idx_staging_sellers_seller_id
    ON staging.sellers(seller_id);
