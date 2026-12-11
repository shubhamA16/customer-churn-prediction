# Project Report: Indian Prepaid Telecom Customer Churn Prediction

## 1. Introduction

Customer churn refers to customers discontinuing a service or becoming inactive. In the prepaid telecom setting used in this project, a customer is considered churned when no successful recharge is recorded during a defined future period. Predicting churn can help a business prioritize customer-retention communication.

This project builds a binary classification workflow and a Streamlit interface.

## 2. Problem statement and objective

**Problem:** Given a prepaid customer's profile, recharge behavior, usage, and service-experience indicators at a snapshot date, estimate whether the customer will have no successful recharge in the next 60 days.

**Objective:** Build and evaluate a classification model, then provide a simple interface for entering customer details and viewing a risk estimate.

## 3. Dataset

The project uses:
- 25,000 customer snapshot records with 39 columns.
- 164,660 recharge transaction records with 8 columns.
- Snapshot dates spanning 1 January 2024 to 30 June 2026.


### Target definition

`churn_next_60d = 1` means the customer had no successful recharge in the 60-day period after the snapshot. `churn_next_60d = 0` means at least one successful recharge occurred in that period.

Target distribution:
- Retained / class 0: 20,603 (82.41%)
- Churn / class 1: 4,397 (17.59%)

The label was checked against the future successful-recharge transactions in the transaction file; no mismatches were found in that verification.

## 4. Exploratory data analysis

Key findings from this dataset:
- No duplicate rows were found.
- No duplicate customer ID + snapshot date pairs were found.
- `vas_subscriptions` contained missing values; the fitted categorical preprocessing pipeline handles missing categorical values using most-frequent imputation.
- `state` was excluded from model inputs because it duplicated `telecom_circle` one-to-one.
- Churn rate increased across higher days-since-last-recharge groups:
  - 0–12 days: 11.4%
  - 13–20 days: 11.2%
  - 21–31 days: 13.8%
  - 32–46 days: 20.3%
  - 47–110 days: 32.2%
- Customers with more than one complaint in the observed 90-day period had a higher churn rate (31.3%) than customers with zero or one complaint (16.9%).

These are descriptive relationships in generated data, not causal findings.

## 5. Data preparation

The model uses 32 input features. Identifiers, snapshot/outcome dates, target, and redundant state field are not model inputs. A chronological split was used to reduce future-to-past leakage:

| Split | Records |
|---|---:|
| Train | 15,984 |
| Validation | 4,009 |
| Test | 5,007 |

The test period begins 28 December 2025. Numerical columns are median-imputed and standardized. Categorical columns are most-frequent-imputed and one-hot encoded with unknown categories ignored.

## 6. Model development

The evaluated candidates were Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost. Decision thresholds were selected on validation data to account for class imbalance and the precision/recall trade-off.

XGBoost was selected for the final tuned pipeline. The chosen hyperparameters were:
- `n_estimators = 250`
- `max_depth = 2`
- `learning_rate = 0.04`
- `subsample = 0.85`
- `colsample_bytree = 0.85`
- `min_child_weight = 5`
- `reg_lambda = 3`
- `scale_pos_weight = 1`

The selected decision threshold is 0.24. The final pipeline was refitted on train + validation and evaluated on the held-out test set.

## 7. Final evaluation

| Metric | Test result |
|---|---:|
| Accuracy | 0.7691 |
| Precision | 0.3611 |
| Recall | 0.4619 |
| F1-score | 0.4053 |
| ROC-AUC | 0.7224 |
| PR-AUC | 0.3762 |

Confusion matrix:
- True negatives: 3,457
- False positives: 697
- False negatives: 459
- True positives: 394

The tuned model showed a modest improvement in F1-score and PR-AUC over the initial XGBoost version, while recall decreased slightly. Therefore, tuning did not improve every metric.

The most influential features include days since last recharge, recharge amount change, service experience rating, complaints, and network issues. Feature importance reflects model usage and does not prove causality.

## 8. Streamlit application

The Streamlit application has three main sections:
1. Dashboard: dataset KPIs and selected churn patterns.
2. Predict Churn: a form for customer details, returning probability and higher/lower risk.
3. Model Performance: test metrics, feature importance, and a concise explanation of the prediction pipeline.

The application loads the saved full pipeline to ensure preprocessing is consistent with model training.

## 9. Testing

Five automated integration checks passed:
1. Python syntax and three-section navigation.
2. App input feature schema matches the fitted pipeline (32 features).
3. Single/batch prediction probabilities are valid.
4. Missing `vas_subscriptions` values are handled by the pipeline.
5. Evaluation report contains all expected metrics.

Browser launch testing remains pending because Streamlit was not installed in the environment used to prepare this package.

## 10. Limitations and future scope

- Model performance on other customer populations requires separate validation.
- Real-world validation on authorized operator data is required before business use.
- Future work could include time-aware retraining, calibration, cost-sensitive threshold selection, drift monitoring, and privacy-safe integration with approved operator systems.

## 11. Conclusion

The project demonstrates an end-to-end churn prediction workflow: EDA, preprocessing, model comparison, tuning, held-out evaluation, and a Streamlit interface. It provides a usable application with documented evaluation results.
