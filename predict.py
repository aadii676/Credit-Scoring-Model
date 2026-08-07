"""
predict.py
Loads the saved model + preprocessing objects and predicts the credit
score category (Poor / Standard / Good) for one or more new applicants.

Run with:
    python predict.py
"""
import pandas as pd
import joblib

MODELS_DIR = "models"


def load_artifacts():
    model = joblib.load(f"{MODELS_DIR}/best_credit_score_model.joblib")
    scaler = joblib.load(f"{MODELS_DIR}/scaler.joblib")
    feature_encoders = joblib.load(f"{MODELS_DIR}/feature_encoders.joblib")
    target_encoder = joblib.load(f"{MODELS_DIR}/target_encoder.joblib")
    feature_columns = joblib.load(f"{MODELS_DIR}/feature_columns.joblib")
    return model, scaler, feature_encoders, target_encoder, feature_columns


def predict_applicant(applicant_dict, model, scaler, feature_encoders,
                       target_encoder, feature_columns):
    """applicant_dict must contain all raw feature columns (see README for
    the full list). Categorical columns should use the same text values
    seen during training (e.g. Credit_Mix: 'Good'/'Standard'/'Bad')."""
    row = pd.DataFrame([applicant_dict])[feature_columns]

    for col, encoder in feature_encoders.items():
        row[col] = encoder.transform(row[col].astype(str))

    row_scaled = scaler.transform(row)
    pred = model.predict(row_scaled)[0]
    proba = model.predict_proba(row_scaled)[0]

    label = target_encoder.inverse_transform([pred])[0]
    proba_by_class = dict(zip(target_encoder.classes_, proba.round(3)))
    return label, proba_by_class


if __name__ == "__main__":
    model, scaler, feature_encoders, target_encoder, feature_columns = load_artifacts()

    example_applicant = {
        "Age": 34,
        "Occupation": "Engineer",
        "Annual_Income": 62000,
        "Monthly_Inhand_Salary": 4200,
        "Num_Bank_Accounts": 3,
        "Num_Credit_Card": 4,
        "Interest_Rate": 12,
        "Num_of_Loan": 2,
        "Delay_from_due_date": 8,
        "Num_of_Delayed_Payment": 5,
        "Changed_Credit_Limit": 6.5,
        "Num_Credit_Inquiries": 3,
        "Credit_Mix": "Standard",
        "Outstanding_Debt": 950.0,
        "Credit_Utilization_Ratio": 29.5,
        "Credit_History_Age_Months": 96,
        "Payment_of_Min_Amount": "No",
        "Total_EMI_per_month": 120.0,
        "Amount_invested_monthly": 200.0,
        "Payment_Behaviour": "High_spent_Medium_value_payments",
        "Monthly_Balance": 3100.0,
    }

    label, proba_by_class = predict_applicant(
        example_applicant, model, scaler, feature_encoders,
        target_encoder, feature_columns)

    print(f"Predicted credit score: {label}")
    print(f"Class probabilities: {proba_by_class}")
