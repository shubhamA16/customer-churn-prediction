from pathlib import Path
import json
import ast
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "prepaid_customer_churn_25000.csv"
MODEL = ROOT / "models" / "full_prediction_pipeline.pkl"
APP = ROOT / "app.py"
REPORT = ROOT / "reports" / "optimization_summary.json"

def load_components():
    return pd.read_csv(DATA), joblib.load(MODEL), json.loads(REPORT.read_text(encoding="utf-8"))

def app_features():
    source = APP.read_text(encoding="utf-8")
    ast.parse(source)
    start = source.index("NUMERIC_FEATURES =")
    end = source.index("FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES")
    scope = {}
    exec(compile(source[start:end], "<app_schema>", "exec"), scope)
    return scope["NUMERIC_FEATURES"] + scope["CATEGORICAL_FEATURES"], source

def test_app_syntax_and_three_pages():
    features, source = app_features()
    assert all(page in source for page in ['"Customer Overview"', '"Churn Prediction"', '"Model Insights"'])
    assert len(features) == 32

def test_feature_schema_matches_pipeline():
    _, model, _ = load_components()
    features, _ = app_features()
    transformers = model.named_steps["preprocessor"].transformers_
    model_features = []
    for _, _, cols in transformers:
        model_features.extend(list(cols))
    assert features == model_features

def test_single_and_batch_predictions():
    df, model, report = load_components()
    features, _ = app_features()
    probabilities = model.predict_proba(df[features].head(50))[:, 1]
    assert len(probabilities) == 50
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    threshold = report["decision_threshold"]
    labels = (probabilities >= threshold).astype(int)
    assert set(np.unique(labels)).issubset({0, 1})

def test_missing_optional_category_is_handled():
    df, model, _ = load_components()
    features, _ = app_features()
    sample = df[features].head(1).copy()
    sample["vas_subscriptions"] = np.nan
    probability = model.predict_proba(sample)[0, 1]
    assert np.isfinite(probability)

def test_metrics_and_report_exist():
    _, _, report = load_components()
    metrics = report["test_metrics"]
    for key in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]:
        assert key in metrics
        assert np.isfinite(metrics[key])

if __name__ == "__main__":
    tests = [
        test_app_syntax_and_three_pages,
        test_feature_schema_matches_pipeline,
        test_single_and_batch_predictions,
        test_missing_optional_category_is_handled,
        test_metrics_and_report_exist,
    ]
    for test in tests:
        test()
        print("PASS:", test.__name__)
    print(f"\n{len(tests)} tests passed.")
