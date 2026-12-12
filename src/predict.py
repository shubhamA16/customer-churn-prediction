"""Score customer rows with the saved churn prediction pipeline."""
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "full_prediction_pipeline.pkl"
REPORT_PATH = ROOT / "reports" / "optimization_summary.json"

NUMERIC_FEATURES = [
    "tenure_months", "sim_age_months", "autopay_enabled",
    "days_since_last_recharge", "expected_recharge_cycle_days",
    "recharge_count_30d", "recharge_count_90d",
    "total_recharge_amount_30d_inr", "total_recharge_amount_90d_inr",
    "average_recharge_amount_90d_inr", "recharge_amount_change_pct_90d",
    "data_usage_30d_gb", "data_usage_90d_gb", "outgoing_minutes_30d",
    "incoming_minutes_30d", "sms_count_30d", "night_data_usage_pct",
    "roaming_days_90d", "complaints_90d", "network_issues_90d",
    "service_experience_rating_1_5",
]
CATEGORICAL_FEATURES = [
    "operator_segment", "telecom_circle", "gender", "age_group",
    "urbanicity", "device_type", "network_type", "plan_type",
    "preferred_recharge_channel", "payment_method", "vas_subscriptions",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with all 32 model input columns")
    parser.add_argument("--output", default="churn_predictions.csv")
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    missing = [col for col in FEATURES if col not in frame.columns]
    if missing:
        raise SystemExit("Input CSV is missing required columns: " + ", ".join(missing))

    model = joblib.load(MODEL_PATH)
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    threshold = float(report["decision_threshold"])
    probabilities = model.predict_proba(frame[FEATURES])[:, 1]

    result = frame.copy()
    result["churn_probability"] = probabilities
    result["churn_risk"] = np.where(probabilities >= threshold, "Higher risk", "Lower risk")
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result):,} rows. Results saved to {args.output}")

if __name__ == "__main__":
    main()
