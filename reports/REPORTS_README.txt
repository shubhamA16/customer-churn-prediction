REPORTS GUIDE

- model_comparison.csv: candidate model comparison from validation-threshold selection and held-out test evaluation.
- optimization_comparison.csv: initial vs tuned XGBoost comparison.
- optimization_summary.json: authoritative final tuned model metrics, selected threshold, parameters, split sizes, and confusion matrix.
- evaluation_summary.json: earlier, pre-optimization evaluation snapshot; use optimization_summary.json for final project results.
- feature_importance.csv: final tuned model feature importance.
- xgboost_tuning_validation.csv: hyperparameter candidate validation results.
- app_test_results.json: automated app/model integration test summary.

The final model test metrics are also documented in PROJECT_REPORT.md and README.md.
