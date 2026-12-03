
import streamlit as st
import pandas as pd
from xgboost import XGBClassifier

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bank Credit Risk Analyzer",
    page_icon="🏦",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model("bank_credit_model.json")
    return model

model = load_model()

# ==========================================
# CATEGORY ENCODING
# Assumption: alphabetical LabelEncoder mapping
# ==========================================

month_mapping = {
    "April": 0,
    "August": 1,
    "February": 2,
    "January": 3,
    "July": 4,
    "June": 5,
    "March": 6,
    "May": 7
}

credit_mix_mapping = {
    "Bad": 0,
    "Good": 1,
    "Standard": 2,
    "_": 3
}

payment_mapping = {
    "NM": 0,
    "No": 1,
    "Yes": 2
}

occupation_mapping = {
    "Accountant": 0,
    "Architect": 1,
    "Developer": 2,
    "Doctor": 3,
    "Engineer": 4,
    "Entrepreneur": 5,
    "Journalist": 6,
    "Lawyer": 7,
    "Manager": 8,
    "Mechanic": 9,
    "Media_Manager": 10,
    "Musician": 11,
    "Scientist": 12,
    "Teacher": 13,
    "Writer": 14,
    "_______": 15
}

payment_behaviour_mapping = {
    "!@9#%8": 0,
    "High_spent_Large_value_payments": 1,
    "High_spent_Medium_value_payments": 2,
    "High_spent_Small_value_payments": 3,
    "Low_spent_Large_value_payments": 4,
    "Low_spent_Medium_value_payments": 5,
    "Low_spent_Small_value_payments": 6
}

# ==========================================
# HEADER
# ==========================================

st.title("🏦 Bank Credit Risk Analyzer")

st.markdown(
    "### Intelligent Credit Score Classification System"
)

st.write(
    "Enter the customer's financial information "
    "to predict their credit score."
)

st.divider()

# ==========================================
# USER INPUT FORM
# ==========================================

with st.form("credit_prediction_form"):

    st.subheader("Customer Financial Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        month = st.selectbox(
            "Month",
            list(month_mapping.keys()),
            index=None,
            placeholder="Select month"
        )

        age = st.number_input(
            "Age",
            min_value=0,
            value=None,
            step=1
        )

        occupation = st.selectbox(
            "Occupation",
            list(occupation_mapping.keys()),
            index=None,
            placeholder="Select occupation"
        )

        annual_income = st.number_input(
            "Annual Income",
            min_value=0.0,
            value=None,
            step=1000.0
        )

        monthly_salary = st.number_input(
            "Monthly Inhand Salary",
            min_value=0.0,
            value=None,
            step=100.0
        )

        bank_accounts = st.number_input(
            "Number of Bank Accounts",
            min_value=0,
            value=None,
            step=1
        )

        credit_card = st.number_input(
            "Number of Credit Cards",
            min_value=0,
            value=None,
            step=1
        )

    with col2:
        payment = st.selectbox(
            "Payment of Minimum Amount",
            list(payment_mapping.keys()),
            index=None,
            placeholder="Select payment status"
        )

        credit_mix = st.selectbox(
            "Credit Mix",
            ["Bad", "Good", "Standard"],
            index=None,
            placeholder="Select credit mix"
        )

        outstanding_debt = st.number_input(
            "Outstanding Debt",
            min_value=0.0,
            value=None,
            step=100.0
        )

        interest_rate = st.number_input(
            "Interest Rate",
            min_value=0.0,
            value=None,
            step=1.0
        )

        delay = st.number_input(
            "Delay from Due Date",
            min_value=0,
            value=None,
            step=1
        )

        num_loans = st.number_input(
            "Number of Loans",
            min_value=0,
            value=None,
            step=1
        )

        delayed_payments = st.number_input(
            "Number of Delayed Payments",
            min_value=0,
            value=None,
            step=1
        )

    with col3:
        changed_limit = st.number_input(
            "Changed Credit Limit",
            min_value=0.0,
            value=None,
            step=0.1
        )

        credit_inquiries = st.number_input(
            "Number of Credit Inquiries",
            min_value=0,
            value=None,
            step=1
        )

        utilization_ratio = st.number_input(
            "Credit Utilization Ratio",
            min_value=0.0,
            value=None,
            step=1.0
        )

        total_emi = st.number_input(
            "Total EMI per Month",
            min_value=0.0,
            value=None,
            step=10.0
        )

        invested_monthly = st.number_input(
            "Amount Invested Monthly",
            min_value=0.0,
            value=None,
            step=10.0
        )

        payment_behaviour = st.selectbox(
            "Payment Behaviour",
            list(payment_behaviour_mapping.keys()),
            index=None,
            placeholder="Select payment behaviour"
        )

        monthly_balance = st.number_input(
            "Monthly Balance",
            value=None,
            step=10.0
        )

    st.divider()

    submit = st.form_submit_button(
        "🔍 Predict Credit Score",
        use_container_width=True
    )

# ==========================================
# PREDICTION
# ==========================================

if submit:
    required_values = {
        "Month": month,
        "Age": age,
        "Occupation": occupation,
        "Annual Income": annual_income,
        "Monthly Inhand Salary": monthly_salary,
        "Number of Bank Accounts": bank_accounts,
        "Number of Credit Cards": credit_card,
        "Interest Rate": interest_rate,
        "Number of Loans": num_loans,
        "Delay from Due Date": delay,
        "Number of Delayed Payments": delayed_payments,
        "Changed Credit Limit": changed_limit,
        "Number of Credit Inquiries": credit_inquiries,
        "Credit Mix": credit_mix,
        "Outstanding Debt": outstanding_debt,
        "Credit Utilization Ratio": utilization_ratio,
        "Payment of Minimum Amount": payment,
        "Total EMI per Month": total_emi,
        "Amount Invested Monthly": invested_monthly,
        "Payment Behaviour": payment_behaviour,
        "Monthly Balance": monthly_balance
    }

    missing_fields = [
        label for label, value in required_values.items()
        if value is None
    ]

    if missing_fields:
        st.warning(
            "Please complete all fields: " + ", ".join(missing_fields)
        )
    else:
        input_data = {
            "Month": month_mapping[month],
            "Age": age,
            "Occupation": occupation_mapping[occupation],
            "Annual_Income": annual_income,
            "Monthly_Inhand_Salary": monthly_salary,
            "Num_Bank_Accounts": bank_accounts,
            "Num_Credit_Card": credit_card,
            "Interest_Rate": interest_rate,
            "Num_of_Loan": num_loans,
            "Delay_from_due_date": delay,
            "Num_of_Delayed_Payment": delayed_payments,
            "Changed_Credit_Limit": changed_limit,
            "Num_Credit_Inquiries": credit_inquiries,
            "Credit_Mix": credit_mix_mapping[credit_mix],
            "Outstanding_Debt": outstanding_debt,
            "Credit_Utilization_Ratio": utilization_ratio,
            "Payment_of_Min_Amount": payment_mapping[payment],
            "Total_EMI_per_month": total_emi,
            "Amount_invested_monthly": invested_monthly,
            "Payment_Behaviour": payment_behaviour_mapping[payment_behaviour],
            "Monthly_Balance": monthly_balance
        }

        # Keep the exact model feature order
        feature_order = [
            "Month",
            "Age",
            "Occupation",
            "Annual_Income",
            "Monthly_Inhand_Salary",
            "Num_Bank_Accounts",
            "Num_Credit_Card",
            "Interest_Rate",
            "Num_of_Loan",
            "Delay_from_due_date",
            "Num_of_Delayed_Payment",
            "Changed_Credit_Limit",
            "Num_Credit_Inquiries",
            "Credit_Mix",
            "Outstanding_Debt",
            "Credit_Utilization_Ratio",
            "Payment_of_Min_Amount",
            "Total_EMI_per_month",
            "Amount_invested_monthly",
            "Payment_Behaviour",
            "Monthly_Balance"
        ]

        input_df = pd.DataFrame(
            [input_data],
            columns=feature_order
        )

        try:
            prediction = int(model.predict(input_df)[0])

            # Assumes target labels were encoded alphabetically
            class_mapping = {
                0: "Good",
                1: "Poor",
                2: "Standard"
            }

            result = class_mapping[prediction]

            st.divider()
            st.subheader("Credit Score Prediction")

            if result == "Good":
                st.success("✅ Good Credit Score")

            elif result == "Standard":
                st.warning("⚠️ Standard Credit Score")

            else:
                st.error("❌ Poor Credit Score")

            probabilities = model.predict_proba(input_df)[0]

            st.subheader("Prediction Confidence")

            probability_df = pd.DataFrame({
                "Credit Category": ["Good", "Poor", "Standard"],
                "Probability": probabilities
            })

            st.bar_chart(
                probability_df.set_index("Credit Category")
            )

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")
