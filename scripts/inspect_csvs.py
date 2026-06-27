from pathlib import Path
import pandas as pd


DATA_DIR = Path("olist_data")
OUTPUT_PATH = Path("reports/data_inspection.md")


def read_csv_safely(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def detect_possible_datetime_columns(df: pd.DataFrame):
    keywords = ["date", "time", "timestamp", "approved", "delivered", "estimated", "purchase"]
    return [
        col for col in df.columns
        if any(k in col.lower() for k in keywords)
    ]


def detect_possible_id_columns(df: pd.DataFrame):
    return [
        col for col in df.columns
        if col.lower().endswith("_id") or col.lower() == "id"
    ]


def inspect_file(path: Path) -> str:
    df = read_csv_safely(path)

    lines = []
    lines.append(f"# {path.name}\n")

    lines.append("## Shape")
    lines.append(f"- Rows: {df.shape[0]}")
    lines.append(f"- Columns: {df.shape[1]}\n")

    lines.append("## Columns")
    for col in df.columns:
        lines.append(f"- {col}")
    lines.append("")

    lines.append("## Head")
    lines.append(df.head(5).to_markdown(index=False))
    lines.append("")

    lines.append("## Inferred dtypes")
    dtype_table = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[col].dtype) for col in df.columns]
    })
    lines.append(dtype_table.to_markdown(index=False))
    lines.append("")

    lines.append("## Missing values")
    missing = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percent": (df.isna().mean().values * 100).round(2)
    }).sort_values("missing_count", ascending=False)
    lines.append(missing.to_markdown(index=False))
    lines.append("")

    lines.append("## Duplicate rows")
    lines.append(f"- Full duplicate rows: {df.duplicated().sum()}\n")

    id_cols = detect_possible_id_columns(df)
    if id_cols:
        lines.append("## Possible ID columns")
        id_summary = []
        for col in id_cols:
            id_summary.append({
                "column": col,
                "unique_count": df[col].nunique(dropna=True),
                "missing_count": df[col].isna().sum(),
                "duplicate_count": df[col].duplicated().sum()
            })
        lines.append(pd.DataFrame(id_summary).to_markdown(index=False))
        lines.append("")

    datetime_cols = detect_possible_datetime_columns(df)
    if datetime_cols:
        lines.append("## Possible datetime columns")
        dt_summary = []
        for col in datetime_cols:
            parsed = pd.to_datetime(df[col], errors="coerce")
            dt_summary.append({
                "column": col,
                "parseable_count": parsed.notna().sum(),
                "missing_or_unparseable": parsed.isna().sum(),
                "min": parsed.min(),
                "max": parsed.max()
            })
        lines.append(pd.DataFrame(dt_summary).to_markdown(index=False))
        lines.append("")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if numeric_cols:
        lines.append("## Numeric summary")
        lines.append(df[numeric_cols].describe().T.round(3).to_markdown())
        lines.append("")

    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    if categorical_cols:
        lines.append("## Categorical sample summary")
        cat_summary = []
        for col in categorical_cols:
            cat_summary.append({
                "column": col,
                "unique_count": df[col].nunique(dropna=True),
                "top_values": df[col].value_counts(dropna=True).head(5).to_dict()
            })
        lines.append(pd.DataFrame(cat_summary).to_markdown(index=False))
        lines.append("")

    lines.append("\n---\n")
    return "\n".join(lines)


def main():
    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {DATA_DIR}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    report_parts = []
    report_parts.append("# Olist Data Inspection Report\n")
    report_parts.append(f"Data directory: `{DATA_DIR}`\n")
    report_parts.append(f"Number of CSV files: {len(csv_files)}\n")

    for path in csv_files:
        print(f"Inspecting {path.name}...")
        report_parts.append(inspect_file(path))

    OUTPUT_PATH.write_text("\n".join(report_parts), encoding="utf-8")
    print(f"\nSaved report to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()