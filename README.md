# Indian Prepaid Telecom Customer Churn Prediction

A machine-learning project that estimates whether an Indian prepaid telecom customer may stop making successful recharges during the 60 days after a customer snapshot.

## Project overview

- **Problem:** Identify prepaid customers who may become inactive, so retention teams could prioritize follow-up.
- **Target:** `churn_next_60d`
  - `1` = no successful recharge during the 60-day outcome window.
  - `0` = at least one successful recharge during the 60-day outcome window.
- **Dataset:** 25,000 customer snapshots and 164,660 recharge transactions.
- **Final model:** Tuned XGBoost classifier.
- **Interface:** Streamlit web application with three sections: Customer Overview, Churn Prediction, and Model Insights.


## Project structure

```text
Indian_Telecom_Churn_Prediction/
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── APP_GUIDE.txt
├── dataset/
│   ├── prepaid_customer_churn_25000.csv
│   ├── recharge_transactions.csv
│   ├── data_dictionary.csv
│   └── DATASET_README.txt
├── models/
│   ├── churn_model.pkl
│   ├── preprocessor.pkl
│   └── full_prediction_pipeline.pkl
├── notebooks/
│   └── EDA_and_Model_Training.ipynb
├── reports/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── optimization_comparison.csv
│   ├── xgboost_tuning_validation.csv
│   ├── evaluation_summary.json
│   ├── optimization_summary.json
│   └── app_test_results.json
├── src/
│   ├── predict.py
│   └── train_model.py
└── tests/
    └── test_app.py
```

## Run the web application locally

Use Python 3.12, the version used to test this release. Open a terminal in this project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local address, usually `http://localhost:8501`. Open it in your browser. Keep the terminal running while you use the app.

## Application sections

1. **Customer Overview** — customer count, churn rate, target distribution, and recharge-delay pattern.
2. **Churn Prediction** — enter customer characteristics and receive a churn probability and risk category.
3. **Model Insights** — held-out test metrics, feature importance, and a short explanation of the prediction flow.

The app uses `models/full_prediction_pipeline.pkl`, so the same saved preprocessing and model steps are applied during prediction.

## Final model results

The final tuned model was evaluated on a chronological held-out test set of 5,007 records. The threshold (0.24) and hyperparameters were selected using validation data.

| Metric | Test result |
|---|---:|
| Accuracy | 76.91% |
| Precision | 36.11% |
| Recall | 46.19% |
| F1-score | 40.53% |
| ROC-AUC | 0.7224 |
| PR-AUC | 0.3762 |

Confusion matrix (actual rows × predicted columns):

| | Predicted retained | Predicted churn |
|---|---:|---:|
| Actual retained | 3,457 | 697 |
| Actual churn | 459 | 394 |

Interpretation: the model identifies some customers who later meet the dataset's churn definition, but precision is modest. A predicted high-risk customer should be treated as a lead for further review, not as a guaranteed churner.

## Run automated checks

From the project root:

```bash
python tests/test_app.py
```

The checks validate app syntax/navigation, model feature schema, prediction outputs, missing-category handling, and report metrics. The included test report notes that browser-level testing was not completed in the build environment because Streamlit was unavailable there.

## Re-train the final model

The training script recreates the chronological split and final tuned pipeline using the supplied customer CSV:

```bash
python src/train_model.py
```

It saves the fitted pipeline and evaluation artifacts in `models/` and `reports/`.

## Predict from Python

```bash
python src/predict.py --input sample_customers.csv --output scored_customers.csv
```

The input CSV must contain all 32 model input columns. See `dataset/data_dictionary.csv` for field descriptions.

## Limitations and responsible use

- The model may not generalize to actual telecom customers.
- Precision/recall reflect a selected threshold and a particular test period.
- Do not upload real personal or customer information to an unapproved deployment.

## Technology stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib, Streamlit, Matplotlib, and Seaborn.
