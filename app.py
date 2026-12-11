from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "dataset" / "prepaid_customer_churn_25000.csv"
MODEL_PATH = ROOT / "models" / "full_prediction_pipeline.pkl"
REPORT_PATH = ROOT / "reports" / "optimization_summary.json"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"

st.set_page_config(page_title="Telecom Customer Intelligence", page_icon="📶", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp { background: #f3f6fb; color: #172b4d; }
.block-container { max-width: 1200px; padding-top: 2.5rem; padding-bottom: 3rem; }
[data-testid="stSidebar"] { background: #10243a; }
[data-testid="stSidebar"] * { color: #f3f7ff !important; }
h1,h2,h3 { color: #10243a; letter-spacing: -.025em; }
h1 { font-size: clamp(2rem, 4vw, 3.2rem) !important; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #dce5ef; border-radius: 16px; padding: 22px; box-shadow: 0 4px 20px #10243a06; }
[data-testid="stMetricValue"] { color: #126d78; }
[data-testid="stForm"] { background: white; border: 1px solid #dce5ef; padding: 24px; border-radius: 20px; }
[data-testid="stNumberInput"] input { font-variant-numeric: tabular-nums; }
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button { border-radius: 10px; min-height: 46px; font-weight: 600; }
.brand-tag { color: #177b83; font-size: .9rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }
.subtle { color: #52657d; font-size: 1.1rem; max-width: 760px; line-height: 1.7; }
.hero { background: #10243a; border-radius: 20px; padding: 30px; margin: 16px 0 28px; }
.hero h2 { color: white; margin: 0; }
.hero p { color: #cee1ef; font-size: 1rem; margin-bottom: 0; }
@media (max-width: 640px) { .block-container { padding: 1rem; } [data-testid="stForm"] { padding: 16px; } .hero { padding: 22px; } }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def get_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def get_report():
    with open(REPORT_PATH, encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def get_importance():
    return pd.read_csv(IMPORTANCE_PATH)

try:
    model = get_model()
    data = get_data()
    report = get_report()
    importance = get_importance()
except Exception as exc:
    st.error(f"Project files could not be loaded: {exc}")
    st.stop()

threshold = float(report["decision_threshold"])
metrics = report["test_metrics"]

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

st.sidebar.markdown("<div style='font-size:1.35rem;font-weight:800;line-height:1.25'>TELECOM<br>INSIGHTS</div><div style='font-size:.78rem;opacity:.8;margin-top:6px'>CUSTOMER ANALYTICS</div>", unsafe_allow_html=True)
st.sidebar.markdown("---")
page = st.sidebar.radio("WORKSPACE", ["Churn Prediction", "Customer Overview", "Model Insights"])
st.sidebar.markdown("---")
st.sidebar.caption("Customer intelligence workspace")

st.markdown("<div class='brand-tag'>Customer intelligence platform</div>", unsafe_allow_html=True)
st.title("Understand churn. Improve retention.")
st.markdown("<div class='subtle'>Understand customer behaviour, assess churn risk and explore model insights.</div>", unsafe_allow_html=True)
st.divider()

if page == "Customer Overview":
    st.header("Customer Overview")
    st.caption("Explore the 25,000 customer records included with this project.")
    st.write("A consolidated view of customer activity and retention patterns.")

    total = len(data)
    churned = int(data["churn_next_60d"].sum())
    retained = total - churned
    rate = 100 * data["churn_next_60d"].mean()

    c1, c2, c3 = st.columns(3)
    c1.metric("Total customers", f"{total:,}")
    c2.metric("Churn rate", f"{rate:.2f}%")
    c3.metric("Customers who churned", f"{churned:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Customer distribution")
        chart = pd.Series({"Retained": retained, "Churned": churned})
        st.bar_chart(chart, color="#16828b")
    with right:
        st.subheader("Churn by recharge delay")
        temp = data.copy()
        temp["Recharge delay"] = pd.cut(
            temp["days_since_last_recharge"],
            bins=[-1, 12, 20, 31, 46, 200],
            labels=["0–12 days", "13–20 days", "21–31 days", "32–46 days", "47+ days"]
        )
        churn_by_delay = temp.groupby("Recharge delay", observed=False)["churn_next_60d"].mean() * 100
        st.bar_chart(churn_by_delay, color="#16828b")

    st.subheader("What the data suggests")
    st.write(
        "Customers with longer gaps since their last recharge tend to show higher churn rates. "
        "Explore recharge patterns alongside the customer churn rate."
    )

elif page == "Churn Prediction":
    st.markdown('<div class="hero"><h2>Know who may leave next.</h2><p>Explore a customer’s recharge habits and service experience to estimate their risk of churn over the next 60 days.</p></div>', unsafe_allow_html=True)
    st.caption("Start with the example values below, then enter the customer’s actual information.")

    def options_for(col):
        values = sorted(data[col].dropna().astype(str).unique().tolist())
        if col == "vas_subscriptions":
            values = ["Not recorded"] + values
        return values

    with st.form("prediction_form"):
        st.subheader("Customer information")
        a, b, c = st.columns(3)
        with a:
            operator = st.selectbox("Operator segment", options_for("operator_segment"))
            circle = st.selectbox("Telecom circle", options_for("telecom_circle"))
            gender = st.selectbox("Gender", options_for("gender"))
            age = st.selectbox("Age group", options_for("age_group"))
        with b:
            area = st.selectbox("Area type", options_for("urbanicity"))
            device = st.selectbox("Device type", options_for("device_type"))
            network = st.selectbox("Network type", options_for("network_type"))
            plan = st.selectbox("Plan type", options_for("plan_type"))
        with c:
            channel = st.selectbox("Recharge channel", options_for("preferred_recharge_channel"))
            payment = st.selectbox("Payment method", options_for("payment_method"))
            vas = st.selectbox("VAS subscription", options_for("vas_subscriptions"))
            autopay = st.selectbox("Auto-pay", [0, 1], format_func=lambda x: "Yes" if x else "No")

        st.subheader("Recharge and usage details")
        st.caption("Amounts are in Indian rupees. A negative recharge change means spending decreased.")
        labels = {
            "tenure_months": "Customer tenure (months)",
            "sim_age_months": "SIM age (months)",
            "days_since_last_recharge": "Days since last recharge",
            "expected_recharge_cycle_days": "Expected recharge cycle (days)",
            "recharge_count_30d": "Recharge count in last 30 days",
            "recharge_count_90d": "Recharge count in last 90 days",
            "total_recharge_amount_30d_inr": "Recharge amount in last 30 days (₹)",
            "total_recharge_amount_90d_inr": "Recharge amount in last 90 days (₹)",
            "average_recharge_amount_90d_inr": "Average recharge amount (₹)",
            "recharge_amount_change_pct_90d": "Recharge amount change (%)",
            "data_usage_30d_gb": "Data usage in last 30 days (GB)",
            "data_usage_90d_gb": "Data usage in last 90 days (GB)",
            "outgoing_minutes_30d": "Outgoing minutes in last 30 days",
            "incoming_minutes_30d": "Incoming minutes in last 30 days",
            "sms_count_30d": "SMS count in last 30 days",
            "night_data_usage_pct": "Night data usage (%)",
            "roaming_days_90d": "Roaming days in last 90 days",
            "complaints_90d": "Complaints in last 90 days",
            "network_issues_90d": "Network issues in last 90 days",
            "service_experience_rating_1_5": "Service rating (1 to 5)",
        }
        numeric_values = {}
        cols = st.columns(3)
        for i, feature in enumerate([x for x in NUMERIC_FEATURES if x != "autopay_enabled"]):
            median = float(pd.to_numeric(data[feature], errors="coerce").median())
            low = -100.0 if feature == "recharge_amount_change_pct_90d" else (1.0 if feature in {"service_experience_rating_1_5", "expected_recharge_cycle_days"} else 0.0)
            high = {"service_experience_rating_1_5": 5.0, "night_data_usage_pct": 100.0, "roaming_days_90d": 90.0}.get(feature)
            step = 1.0 if feature in {
                "tenure_months", "sim_age_months", "days_since_last_recharge",
                "expected_recharge_cycle_days", "recharge_count_30d", "recharge_count_90d",
                "outgoing_minutes_30d", "incoming_minutes_30d", "sms_count_30d",
                "roaming_days_90d", "complaints_90d", "network_issues_90d"
            } else 0.1
            with cols[i % 3]:
                numeric_values[feature] = st.number_input(
                    labels[feature], min_value=low, max_value=high,
                    value=max(low, median), step=step
                )

        submitted = st.form_submit_button("Predict churn", type="primary", use_container_width=True)

    if submitted:
        errors = []
        for recent, total, label in [
            ("recharge_count_30d", "recharge_count_90d", "Recharge count"),
            ("total_recharge_amount_30d_inr", "total_recharge_amount_90d_inr", "Recharge amount"),
            ("data_usage_30d_gb", "data_usage_90d_gb", "Data usage"),
        ]:
            if numeric_values[recent] > numeric_values[total]:
                errors.append(f"{label} over 90 days must be at least the 30-day value.")
        if errors:
            st.session_state.pop("prediction", None)
            for error in errors:
                st.error(error)
            st.stop()
        customer = {
            "operator_segment": operator, "telecom_circle": circle,
            "gender": gender, "age_group": age, "urbanicity": area,
            "device_type": device, "network_type": network, "plan_type": plan,
            "preferred_recharge_channel": channel, "payment_method": payment,
            "vas_subscriptions": np.nan if vas == "Not recorded" else vas,
            "autopay_enabled": int(autopay),
        }
        customer.update(numeric_values)
        sample = pd.DataFrame([customer], columns=FEATURES)
        try:
            probability = float(model.predict_proba(sample)[0, 1])
            if not np.isfinite(probability):
                raise ValueError("Invalid prediction")
            st.session_state["prediction"] = (probability, customer)
        except Exception:
            st.session_state.pop("prediction", None)
            st.error("We could not calculate this prediction. Review the inputs and try again.")

    if "prediction" in st.session_state:
        probability, customer = st.session_state["prediction"]
        st.divider()
        st.subheader("Your prediction")
        st.caption("Based on the last submitted customer details. Submit again after changing the form.")
        a, b = st.columns(2)
        a.metric("Estimated churn probability", f"{probability:.1%}")
        b.metric("Risk assessment", "Higher risk" if probability >= threshold else "Lower risk")
        st.progress(probability)
        if probability >= threshold:
            st.warning("Consider a customer check-in to understand recharge needs and service concerns.")
        else:
            st.success("Continue monitoring recharge activity and customer experience.")
        st.caption(f"Risk category uses a {threshold:.0%} threshold.")
        result = pd.DataFrame([{**customer, "churn_probability": probability,
                                "risk_category": "Higher risk" if probability >= threshold else "Lower risk"}])
        st.download_button("Download prediction", result.to_csv(index=False).encode("utf-8"),
                           file_name="customer_churn_prediction.csv", mime="text/csv")

elif page == "Model Insights":
    st.header("Model Insights")
    st.write("Review how the predictive model performs and which customer signals influence its estimates.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
    c2.metric("Precision", f"{metrics['Precision']:.1%}")
    c3.metric("Recall", f"{metrics['Recall']:.1%}")
    c4.metric("F1-score", f"{metrics['F1']:.1%}")

    c5, c6 = st.columns(2)
    c5.metric("ROC-AUC", f"{metrics['ROC_AUC']:.3f}")
    c6.metric("PR-AUC", f"{metrics['PR_AUC']:.3f}")

    st.subheader("Most influential model features")
    top = importance.head(10).copy()
    top["feature"] = top["feature"].str.replace(r"^(num__|cat__)", "", regex=True)
    st.bar_chart(top.set_index("feature")["importance"])

    st.subheader("How the prediction works")
    st.markdown(
        "1. Customer information is entered in the prediction form.\n"
        "2. The saved preprocessing pipeline prepares the data in the same way as training.\n"
        "3. The XGBoost model estimates churn probability.\n"
        "4. The probability is compared with the validation-selected threshold to show the risk category."
    )
    with st.expander("Evaluation notes"):
        st.caption(f"The decision threshold ({threshold:.2f}) was selected using validation data. Evaluation uses a separate chronological test set.")

st.markdown("---")
st.caption("Telecom Insights · Built by Shubham Agrawal")
