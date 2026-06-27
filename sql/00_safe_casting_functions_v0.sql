
CREATE SCHEMA IF NOT EXISTS staging;

CREATE OR REPLACE FUNCTION staging.to_numeric_or_null(value TEXT)
RETURNS NUMERIC AS $$
    SELECT
        CASE
            WHEN value IS NULL THEN NULL
            WHEN trim(value) = '' THEN NULL
            WHEN lower(trim(value)) = 'nan' THEN NULL
            WHEN trim(value) ~ '^-?[0-9]+(\.[0-9]+)?$' THEN trim(value)::NUMERIC
            ELSE NULL
        END;
$$ LANGUAGE SQL IMMUTABLE;

CREATE OR REPLACE FUNCTION staging.to_int_or_null(value TEXT)
RETURNS INTEGER AS $$
    SELECT
        CASE
            WHEN value IS NULL THEN NULL
            WHEN trim(value) = '' THEN NULL
            WHEN lower(trim(value)) = 'nan' THEN NULL
            WHEN trim(value) ~ '^-?[0-9]+$' THEN trim(value)::INTEGER
            ELSE NULL
        END;
$$ LANGUAGE SQL IMMUTABLE;

CREATE OR REPLACE FUNCTION staging.to_timestamp_or_null(value TEXT)
RETURNS TIMESTAMP AS $$
    SELECT
        CASE
            WHEN value IS NULL THEN NULL
            WHEN trim(value) = '' THEN NULL
            WHEN lower(trim(value)) = 'nan' THEN NULL
            WHEN trim(value) ~ '^\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?$'
                THEN trim(value)::TIMESTAMP
            ELSE NULL
        END;
$$ LANGUAGE SQL IMMUTABLE;
