"""Rebuild the final tuned XGBoost pipeline from the supplied dataset."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "prepaid_customer_churn_25000.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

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
TARGET = "churn_next_60d"

def main():
    df = pd.read_csv(DATA)
    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])
    df = df.sort_values("snapshot_date", kind="mergesort").reset_index(drop=True)
    X, y = df[FEATURES], df[TARGET].astype(int)

    n = len(df)
    n_train = int(n * 0.63936)  # 15,984 for the packaged 25,000-row dataset
    n_val = 4009 if n == 25000 else int(n * 0.16036)
    train_end = n_train
    val_end = n_train + n_val
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])

    params = {
        "n_estimators": 250, "max_depth": 2, "learning_rate": 0.04,
        "subsample": 0.85, "colsample_bytree": 0.85,
        "min_child_weight": 5, "reg_lambda": 3, "scale_pos_weight": 1,
        "objective": "binary:logistic", "eval_metric": "logloss",
        "random_state": 42, "n_jobs": -1,
    }
    # The validation set is retained for a reproducible validation-only threshold choice.
    validation_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(**params)),
    ])
    validation_pipeline.fit(X_train, y_train)
    val_prob = validation_pipeline.predict_proba(X_val)[:, 1]
    thresholds = np.arange(0.10, 0.501, 0.01)
    val_f1 = [f1_score(y_val, val_prob >= t, zero_division=0) for t in thresholds]
    selected_threshold = float(thresholds[int(np.argmax(val_f1))])

    # Refit once on train + validation; evaluate once on the held-out chronological test.
    final_pipeline = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATURES),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), CATEGORICAL_FEATURES),
        ])),
        ("model", XGBClassifier(**params)),
    ])
    X_trainval = pd.concat([X_train, X_val], axis=0)
    y_trainval = pd.concat([y_train, y_val], axis=0)
    final_pipeline.fit(X_trainval, y_trainval)
    test_prob = final_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= selected_threshold).astype(int)

    metrics = {
        "Accuracy": float(accuracy_score(y_test, test_pred)),
        "Precision": float(precision_score(y_test, test_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, test_pred, zero_division=0)),
        "F1": float(f1_score(y_test, test_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_test, test_prob)),
        "PR_AUC": float(average_precision_score(y_test, test_prob)),
    }
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1]).ravel().tolist()

    joblib.dump(final_pipeline, MODEL_DIR / "full_prediction_pipeline.pkl")
    joblib.dump(final_pipeline.named_steps["preprocessor"], MODEL_DIR / "preprocessor.pkl")
    joblib.dump(final_pipeline.named_steps["model"], MODEL_DIR / "churn_model.pkl")

    feature_names = final_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = final_pipeline.named_steps["model"].feature_importances_
    pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=False
    ).to_csv(REPORT_DIR / "feature_importance.csv", index=False)

    summary = {
        "selected_model": "XGBoost",
        "decision_threshold": selected_threshold,
        "selected_parameters": params,
        "validation_best_f1": float(max(val_f1)),
        "test_metrics": metrics,
        "confusion_matrix_labels": ["TN", "FP", "FN", "TP"],
        "confusion_matrix": cm,
        "split": {
            "train": int(len(X_train)), "validation": int(len(X_val)),
            "test": int(len(X_test)),
            "train_end_date": str(df.iloc[train_end-1]["snapshot_date"].date()),
            "validation_end_date": str(df.iloc[val_end-1]["snapshot_date"].date()),
            "test_start_date": str(df.iloc[val_end]["snapshot_date"].date()),
            "test_end_date": str(df.iloc[-1]["snapshot_date"].date()),
        },
        "note": "Threshold selected using validation data. Final test set evaluated once after refitting on train+validation."
    }
    (REPORT_DIR / "optimization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
