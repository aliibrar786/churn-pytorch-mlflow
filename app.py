"""Streamlit interface for the saved neural network and fitted preprocessor."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import torch

from data import PREPROCESSOR_FILE as PREPROCESSOR_PATH
from model import ChurnNet

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pt"


@st.cache_resource
def load_artifacts():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = ChurnNet(checkpoint["input_dim"], **checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return joblib.load(PREPROCESSOR_PATH), model


def predict_customer(customer, preprocessor, model):
    frame = pd.DataFrame([customer], columns=preprocessor.feature_names_in_)
    transformed = preprocessor.transform(frame)
    features = torch.tensor(transformed, dtype=torch.float32)
    with torch.no_grad():
        return float(torch.sigmoid(model(features)).item())


def main():
    st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")
    st.title("Customer Churn Prediction")
    st.caption("PyTorch neural network • saved preprocessing • Optuna tuning")
    st.write("Enter a customer's details to estimate their probability of leaving the service.")
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        st.warning("Train the model first: python tune.py --trials 20 --epochs 30")
        return
    preprocessor, model = load_artifacts()
    with st.form("customer"):
        a, b = st.columns(2)
        with a:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", 0, 72, 12)
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        with b:
            options = ["No", "Yes", "No internet service"]
            security = st.selectbox("Online security", options)
            backup = st.selectbox("Online backup", options)
            protection = st.selectbox("Device protection", options)
            support = st.selectbox("Tech support", options)
            tv = st.selectbox("Streaming TV", options)
            movies = st.selectbox("Streaming movies", options)
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                                     "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly = st.number_input("Monthly charges", min_value=0.0, value=55.0, step=1.0)
            total = st.number_input("Total charges", min_value=0.0, value=660.0, step=1.0)
        submitted = st.form_submit_button("Predict churn", type="primary")
    if submitted:
        if phone == "No":
            multiple = "No phone service"
        elif multiple == "No phone service":
            multiple = "No"
        if internet == "No":
            security = backup = protection = support = tv = movies = "No internet service"
        else:
            security, backup, protection, support, tv, movies = [
                "No" if value == "No internet service" else value
                for value in [security, backup, protection, support, tv, movies]
            ]
        customer = {"gender": gender, "SeniorCitizen": int(senior == "Yes"),
                    "Partner": partner, "Dependents": dependents, "tenure": tenure,
                    "PhoneService": phone, "MultipleLines": multiple,
                    "InternetService": internet, "OnlineSecurity": security,
                    "OnlineBackup": backup, "DeviceProtection": protection,
                    "TechSupport": support, "StreamingTV": tv, "StreamingMovies": movies,
                    "Contract": contract, "PaperlessBilling": paperless,
                    "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total}
        probability = predict_customer(customer, preprocessor, model)
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.progress(probability)
        if probability >= 0.5:
            st.warning("Prediction: customer may churn.")
        else:
            st.success("Prediction: customer likely stays.")
        st.caption("This is a model estimate, not a certainty. Classification threshold: 0.50.")
        result = pd.DataFrame([{
            **customer,
            "Churn Probability": round(probability, 4),
            "Prediction": "Churn" if probability >= 0.5 else "Stay"
        }])

        st.download_button(
            label="Download Prediction Report",
            data=result.to_csv(index=False),
            file_name="churn_prediction_report.csv",
            mime="text/csv"
        )

if __name__ == "__main__":
    main()
