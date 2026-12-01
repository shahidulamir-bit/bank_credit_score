
import streamlit as st
import pandas as pd
from xgboost import XGBClassifier
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bank Credit Risk Analyzer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.header-box {
    background: linear-gradient(120deg, #102a43, #176b87);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}

.header-box h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 8px;
}

.header-box p {
    color: #d9eaf2;
    font-size: 16px;
}

.section-title {
    color: #176b87;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 15px;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    background-color: #e8f4f8;
    border-left: 6px solid #176b87;
    margin-top: 20px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #176b87;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #102a43;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "bank_credit_model.json"

@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    return model

try:
    if not MODEL_PATH.exists():
        st.error("Model file not found: bank_credit_model.json")
        st.stop()

    model = load_model()
    feature_names = model.feature_names_in_.tolist()

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ==========================================
# FEATURE CONFIGURATION
# ==========================================

categorical_features = {
    "Month",
    "Occupation",
    "Credit_Mix",
    "Payment_of_Min_Amount",
    "Payment_Behaviour",
}

integer_features = categorical_features | {
    "Age",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Num_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Num_Credit_Inquiries",
}

# Group features dynamically.
personal_features = [
    "Age",
    "Occupation",
    "Month",
]

banking_features = [
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Num_of_Loan",
    "Credit_Mix",
]

payment_features = [
    "Payment_of_Min_Amount",
    "Payment_Behaviour",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Num_Credit_Inquiries",
]

# Keep only features available in the model.
groups = {
    "Personal Information": personal_features,
    "Banking Information": banking_features,
    "Payment History": payment_features,
}

# Put any remaining model features in an additional section.
used_features = set(
    feature
    for features in groups.values()
    for feature in features
)

remaining_features = [
    feature for feature in feature_names
    if feature not in used_features
]

if remaining_features:
    groups["Additional Financial Information"] = remaining_features


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="header-box">
    <h1>🏦 Bank Credit Risk Analyzer</h1>
    <p>
        Intelligent Credit Risk Prediction System
        | Powered by Machine Learning and XGBoost
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🏦 Credit Analyzer")

    st.write("Machine Learning Based Credit Risk Assessment")

    st.divider()

    st.subheader("Model Information")

    st.success("XGBoost Model Loaded")

    st.metric("Total Model Features", len(feature_names))

    st.metric("Model Algorithm", "XGBoost")

    st.divider()

    st.caption("Bank Credit Risk Prediction System")
    st.caption("Developed with Python and Streamlit")


# ==========================================
# INTRODUCTION
# ==========================================

st.subheader("Customer Credit Assessment")

st.write(
    "Enter the customer's financial and banking information "
    "below to analyze their credit risk."
)

st.info(
    "Important: Categorical inputs must use exactly the same "
    "numeric encoding used when training the model."
)


# ==========================================
# INPUT FORM
# ==========================================

with st.form("credit_prediction_form"):

    feature_values = {}

    for section, features in groups.items():

        available_features = [
            feature for feature in features
            if feature in feature_names
        ]

        if not available_features:
            continue

        st.markdown(
            f'<div class="section-title">{section}</div>',
            unsafe_allow_html=True
        )

        columns = st.columns(2)

        for index, feature in enumerate(available_features):

            with columns[index % 2]:

                is_integer = feature in integer_features

                label = (
                    f"{feature} (encoded value)"
                    if feature in categorical_features
                    else feature.replace("_", " ")
                )

                feature_values[feature] = st.number_input(
                    label,
                    value=0,
                    step=1 if is_integer else 1,
                    format="%d" if is_integer else "%.2f",
                    key=f"input_{feature}",
                    help=(
                        "Enter the numeric category code "
                        "used during model training."
                        if feature in categorical_features
                        else f"Enter {feature.replace('_', ' ').lower()}."
                    )
                )

        st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Credit Risk",
        use_container_width=True
    )


# ==========================================
# PREDICTION
# ==========================================

if submitted:

    try:

        # Maintain exact training feature order.
        input_data = pd.DataFrame(
            [[feature_values[name] for name in feature_names]],
            columns=feature_names
        )

        if input_data.isnull().any().any():
            st.error("Please complete all input fields.")
            st.stop()

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("📊 Credit Risk Assessment Result")

        st.markdown(
            f"""
            <div class="result-card">
                <h3>Prediction Completed Successfully</h3>
                <h1>{prediction}</h1>
                <p>Predicted Credit Score Category</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Show prediction probabilities if supported.
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_data)[0]

            probability_df = pd.DataFrame({
                "Credit Score Category": model.classes_.astype(str),
                "Probability (%)": probabilities * 100
            })

            st.subheader("Prediction Confidence")

            st.bar_chart(
                probability_df.set_index(
                    "Credit Score Category"
                )
            )

            st.dataframe(
                probability_df.style.format({
                    "Probability (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

        with st.expander("View Customer Input Details"):

            st.dataframe(
                input_data,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "© 2026 Bank Credit Risk Analyzer | "
    "Powered by Python, Streamlit and XGBoost"
)
