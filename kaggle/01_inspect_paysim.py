"""Inspect PaySim dataset schema, null/empty rates, duplicates, and leakage signals."""

import json
import sys
from pathlib import Path
import pandas as pd


def find_csv_path(explicit_path: str | None = None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"CSV not found at {path}")
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = sorted(kaggle_input.rglob("*.csv"))
        if matches:
            return matches[0]
    raise FileNotFoundError("No CSV found in /kaggle/input. Pass the CSV path as an argument.")


def inspect_paysim(csv_path: Path, output_json: Path) -> dict:
    df = pd.read_csv(csv_path)
    total_rows = int(len(df))

    schema = []
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        empty_count = 0
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            empty_count = int(df[col].dropna().astype(str).str.strip().eq("").sum())
        schema.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "null_rate": round(null_count / total_rows, 6) if total_rows else 0.0,
            "empty_rate": round(empty_count / total_rows, 6) if total_rows else 0.0,
        })

    sample_row = {k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[0].to_dict().items()}
    exact_duplicates = int(df.duplicated().sum())

    fraud_by_type = (
        df.groupby("type")["isFraud"]
        .agg(total="count", fraud="sum", fraud_rate="mean")
        .reset_index()
        .to_dict(orient="records")
    )
    for row in fraud_by_type:
        row["total"] = int(row["total"])
        row["fraud"] = int(row["fraud"])
        row["fraud_rate"] = round(float(row["fraud_rate"]), 6)

    leakage_audit = {}
    required_cols = {"oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "amount", "isFraud"}
    if required_cols.issubset(df.columns):
        for label, group in [("non_fraud", df[df["isFraud"] == 0]), ("fraud", df[df["isFraud"] == 1])]:
            n = len(group)
            if n == 0:
                continue
            orig_zero_after = float((group["newbalanceOrig"] == 0).mean())
            dest_unchanged = float(((group["oldbalanceDest"] == group["newbalanceDest"]) & (group["amount"] > 0)).mean())
            exact_drain = float(((group["oldbalanceOrg"] == group["amount"]) & (group["newbalanceOrig"] == 0)).mean())
            leakage_audit[label] = {
                "count": int(n),
                "newbalanceOrig_is_zero_rate": round(orig_zero_after, 4),
                "dest_balance_unchanged_when_amount_gt_0_rate": round(dest_unchanged, 4),
                "exact_drain_to_zero_rate": round(exact_drain, 4),
            }

    summary = {
        "csv_path": str(csv_path),
        "rows": total_rows,
        "columns": int(df.shape[1]),
        "exact_duplicate_rows": exact_duplicates,
        "step_min": int(df["step"].min()),
        "step_max": int(df["step"].max()),
        "step_is_monotonic_increasing": bool(df["step"].is_monotonic_increasing),
        "overall_fraud_count": int(df["isFraud"].sum()),
        "overall_fraud_rate": round(float(df["isFraud"].mean()), 6),
        "flagged_fraud_count": int(df["isFlaggedFraud"].sum()) if "isFlaggedFraud" in df.columns else None,
        "schema": schema,
        "sample_row": sample_row,
        "fraud_by_type": fraud_by_type,
        "leakage_audit": leakage_audit,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    csv_arg = sys.argv[1] if len(sys.argv) > 1 else None
    out_arg = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working/schema_audit.json"
    inspect_paysim(find_csv_path(csv_arg), Path(out_arg))
