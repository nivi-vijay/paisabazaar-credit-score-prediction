
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Application configuration
# --------------------------------

st.set_page_config(
    page_title="Credit Score Prediction",
    page_icon="💳",
    layout="wide"
)


# --------------------------------
# 2. Load trained model and preprocessor
# --------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("credit_score_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor


model, preprocessor = load_model()


# --------------------------------
# 3. Application heading
# --------------------------------

st.title("💳 Credit Score Prediction System")

st.write(
    "Enter the customer's financial details below "
    "to predict their credit score category."
)

st.info(
    "This application predicts one of three categories: "
    "Good, Standard or Poor."
)


# --------------------------------
# 4. Customer input form
# --------------------------------

st.subheader("Customer Financial Details")

with st.form("credit_score_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Personal and Financial Details")

        month = st.number_input(
            "Month", min_value=1, max_value=8, value=1, step=1
        )

        age = st.number_input(
            "Age", min_value=0, value=25
        )

        occupation = st.text_input(
            "Occupation", "Engineer"
        )

        annual_income = st.number_input(
            "Annual Income", min_value=0.0
        )

        monthly_salary = st.number_input(
            "Monthly Inhand Salary", min_value=0.0
        )

        bank_accounts = st.number_input(
            "Number of Bank Accounts", min_value=0
        )

        credit_cards = st.number_input(
            "Number of Credit Cards", min_value=0
        )

        interest_rate = st.number_input(
            "Interest Rate", min_value=0.0
        )

        num_loans = st.number_input(
            "Number of Loans", min_value=0
        )

        loan_type = st.text_input(
            "Type of Loan", "Not Specified"
        )

        delay = st.number_input(
            "Delay from Due Date", min_value=0
        )

    with col2:
        st.markdown("#### Credit and Payment Details")

        delayed_payments = st.number_input(
            "Number of Delayed Payments", min_value=0
        )

        credit_limit = st.number_input(
            "Changed Credit Limit", value=0.0
        )

        inquiries = st.number_input(
            "Number of Credit Inquiries", min_value=0
        )

        credit_mix = st.text_input(
            "Credit Mix", "Standard"
        )

        debt = st.number_input(
            "Outstanding Debt", min_value=0.0
        )

        utilization = st.number_input(
            "Credit Utilization Ratio", min_value=0.0
        )

        history = st.number_input(
            "Credit History Age (in months)",
            min_value=0.0,
            value=183.0
        )

        min_payment = st.text_input(
            "Payment of Minimum Amount", "Yes"
        )

        emi = st.number_input(
            "Total EMI per Month", min_value=0.0
        )

        investment = st.number_input(
            "Amount Invested Monthly", min_value=0.0
        )

        payment_behaviour = st.text_input(
            "Payment Behaviour",
            "High_spent_Small_value_payments"
        )

        balance = st.number_input(
            "Monthly Balance", min_value=0.0
        )

    submitted = st.form_submit_button(
        "Predict Credit Score",
        use_container_width=True
    )


# --------------------------------
# 5. Process inputs and predict
# --------------------------------

if submitted:

    input_data = {
        "Month": month,
        "Age": age,
        "Occupation": occupation,
        "Annual_Income": annual_income,
        "Monthly_Inhand_Salary": monthly_salary,
        "Num_Bank_Accounts": bank_accounts,
        "Num_Credit_Card": credit_cards,
        "Interest_Rate": interest_rate,
        "Num_of_Loan": num_loans,
        "Type_of_Loan": loan_type,
        "Delay_from_due_date": delay,
        "Num_of_Delayed_Payment": delayed_payments,
        "Changed_Credit_Limit": credit_limit,
        "Num_Credit_Inquiries": inquiries,
        "Credit_Mix": credit_mix,
        "Outstanding_Debt": debt,
        "Credit_Utilization_Ratio": utilization,
        "Credit_History_Age": history,
        "Payment_of_Min_Amount": min_payment,
        "Total_EMI_per_month": emi,
        "Amount_invested_monthly": investment,
        "Payment_Behaviour": payment_behaviour,
        "Monthly_Balance": balance
    }

    input_df = pd.DataFrame([input_data])

    try:
        processed_input = preprocessor.transform(input_df)

        prediction = model.predict(processed_input)

        score = prediction[0]

        st.subheader("Prediction Result")

        if score == "Good":
            st.success(f"Predicted Credit Score: {score} 🎉")

        elif score == "Standard":
            st.info(f"Predicted Credit Score: {score}")

        elif score == "Poor":
            st.warning(f"Predicted Credit Score: {score}")

        else:
            st.success(f"Predicted Credit Score: {score}")

    except Exception as e:
        st.error(f"Prediction error: {e}")


# --------------------------------
# 6. Footer
# --------------------------------

st.divider()

st.caption(
    "Credit Score Prediction System | "
    "Developed using Python, Scikit-learn and Streamlit"
)
