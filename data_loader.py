"""
data_loader.py
Loads the credit scoring dataset. Handles three cases:
  1. The real Kaggle 'Credit Score Classification' train.csv, with its
     known messiness (stray underscores in numbers, placeholder junk in
     categorical columns, Credit_History_Age as "X Years and Y Months").
  2. A cleaner CSV that already matches the simple schema.
  3. No file at all -> falls back to a schema-matched synthetic dataset.
"""
import os
import re
import numpy as np
import pandas as pd

RANDOM_STATE = 42

# Columns that are identifiers / free text, not predictive features.
DROP_COLS = ["ID", "Customer_ID", "Month", "Name", "SSN", "Type_of_Loan"]

CATEGORICAL_COLS = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
TARGET_COL = "Credit_Score"

# Columns known to arrive as text with stray characters in the raw Kaggle file
DIRTY_NUMERIC_COLS = [
    "Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
    "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance",
    "Changed_Credit_Limit",
]

# Values used as "missing" placeholders in the raw Kaggle file
PLACEHOLDER_VALUES = {"_______", "!@9#%8", "#F%$D@*&8", "_", "", "nan", "NaN", "Unknown"}


def _clean_numeric_series(s: pd.Series) -> pd.Series:
    """Strips stray non-numeric junk (e.g. trailing/leading underscores)
    from a text column and converts it to numeric, coercing anything
    unparseable to NaN."""
    s = s.astype(str).str.strip()
    s = s.str.replace(r"[^0-9\.\-]", "", regex=True)  # keep digits, dot, minus
    s = s.replace("", np.nan)
    return pd.to_numeric(s, errors="coerce")


def _parse_credit_history_age(s: pd.Series) -> pd.Series:
    """Converts strings like '22 Years and 1 Months' into total months.
    Already-numeric values are passed through unchanged."""
    def parse_one(val):
        if pd.isna(val):
            return np.nan
        if isinstance(val, (int, float)):
            return val
        match = re.search(r"(\d+)\s*Years?.*?(\d+)\s*Months?", str(val))
        if match:
            years, months = int(match.group(1)), int(match.group(2))
            return years * 12 + months
        # already just a number as text
        try:
            return float(val)
        except ValueError:
            return np.nan
    return s.apply(parse_one)


def clean_raw_kaggle_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans the real Kaggle train.csv into a model-ready dataframe.
    Safe to call on already-clean data too (it's a no-op where columns
    don't need it)."""
    df = df.copy()

    # Drop identifier / free-text columns that aren't predictive
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Replace known placeholder junk with NaN across all object columns
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        df[col] = df[col].apply(
            lambda v: np.nan if isinstance(v, str) and v.strip() in PLACEHOLDER_VALUES else v)

    # Fix numeric columns stored as messy text
    for col in DIRTY_NUMERIC_COLS:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = _clean_numeric_series(df[col])

    # Credit_History_Age: "X Years and Y Months" -> total months
    if "Credit_History_Age" in df.columns:
        df["Credit_History_Age_Months"] = _parse_credit_history_age(df["Credit_History_Age"])
        df = df.drop(columns=["Credit_History_Age"])

    # Clip implausible outliers that the messiness leaves behind
    if "Age" in df.columns:
        df.loc[(df["Age"] < 14) | (df["Age"] > 100), "Age"] = np.nan
    if "Num_Bank_Accounts" in df.columns:
        df.loc[df["Num_Bank_Accounts"] < 0, "Num_Bank_Accounts"] = np.nan
    if "Num_of_Loan" in df.columns:
        df.loc[(df["Num_of_Loan"] < 0) | (df["Num_of_Loan"] > 20), "Num_of_Loan"] = np.nan
    if "Num_of_Delayed_Payment" in df.columns:
        df.loc[(df["Num_of_Delayed_Payment"] < 0) | (df["Num_of_Delayed_Payment"] > 50), "Num_of_Delayed_Payment"] = np.nan

    # Drop rows with no target label at all
    if TARGET_COL in df.columns:
        df = df.dropna(subset=[TARGET_COL])

    # Fill remaining missing values: numeric -> median, categorical -> mode
    for col in df.columns:
        if col == TARGET_COL:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            mode = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    return df.reset_index(drop=True)


def generate_synthetic_credit_data(n=2000, seed=RANDOM_STATE):
    """Creates a synthetic dataset with the same schema and realistic
    statistical relationships as the Kaggle 'Credit Score Classification'
    dataset. Used only as a fallback when no real CSV is available."""
    rng = np.random.default_rng(seed)

    score = rng.choice(["Poor", "Standard", "Good"], size=n, p=[0.29, 0.53, 0.18])
    score_num = pd.Series(score).map({"Poor": 0, "Standard": 1, "Good": 2}).values

    age = rng.integers(18, 70, n)
    occupation = rng.choice(
        ["Engineer", "Teacher", "Doctor", "Entrepreneur", "Lawyer",
         "Accountant", "Scientist", "Manager", "Writer", "Other"], n)

    annual_income = (rng.normal(50000, 20000, n) + score_num * 15000).clip(10000, 250000).round(2)
    monthly_inhand_salary = (annual_income / 12 * rng.uniform(0.7, 0.9, n)).round(2)

    num_bank_accounts = (rng.poisson(4, n) - score_num).clip(1, 11)
    num_credit_card = (rng.poisson(4, n) - score_num).clip(0, 11)
    interest_rate = (rng.integers(2, 35, n) - score_num * 4).clip(1, 34)
    num_of_loan = (rng.poisson(3, n) - score_num).clip(0, 9)
    delay_from_due_date = (rng.integers(0, 40, n) - score_num * 8).clip(0, 60)
    num_of_delayed_payment = (rng.poisson(8, n) - score_num * 3).clip(0, 28)
    changed_credit_limit = (rng.normal(10, 6, n) - score_num).round(2)
    num_credit_inquiries = (rng.poisson(5, n) - score_num).clip(0, 20)

    credit_mix = np.where(
        score_num == 2, rng.choice(["Good", "Standard", "Bad"], n, p=[0.7, 0.25, 0.05]),
        np.where(score_num == 1, rng.choice(["Good", "Standard", "Bad"], n, p=[0.2, 0.6, 0.2]),
                 rng.choice(["Good", "Standard", "Bad"], n, p=[0.05, 0.25, 0.7])))

    outstanding_debt = (rng.normal(1500, 1000, n) - score_num * 300).clip(0, 6000).round(2)
    credit_utilization_ratio = (rng.normal(32, 6, n) - score_num * 2).clip(10, 50).round(2)
    credit_history_age_months = (rng.integers(1, 400, n) + score_num * 40).clip(1, 420)

    payment_of_min_amount = np.where(
        score_num == 0, rng.choice(["Yes", "No", "NM"], n, p=[0.6, 0.3, 0.1]),
        np.where(score_num == 1, rng.choice(["Yes", "No", "NM"], n, p=[0.4, 0.5, 0.1]),
                 rng.choice(["Yes", "No", "NM"], n, p=[0.15, 0.75, 0.1])))

    total_emi_per_month = (rng.exponential(150, n) - score_num * 10).clip(0, 2000).round(2)
    amount_invested_monthly = (rng.exponential(120, n) + score_num * 40).clip(0, 3000).round(2)
    payment_behaviour = rng.choice(
        ["Low_spent_Small_value_payments", "High_spent_Medium_value_payments",
         "Low_spent_Medium_value_payments", "High_spent_Large_value_payments",
         "High_spent_Small_value_payments", "Low_spent_Large_value_payments"], n)
    monthly_balance = (monthly_inhand_salary - total_emi_per_month - amount_invested_monthly * 0.3).round(2)

    df = pd.DataFrame({
        "Age": age,
        "Occupation": occupation,
        "Annual_Income": annual_income,
        "Monthly_Inhand_Salary": monthly_inhand_salary,
        "Num_Bank_Accounts": num_bank_accounts,
        "Num_Credit_Card": num_credit_card,
        "Interest_Rate": interest_rate,
        "Num_of_Loan": num_of_loan,
        "Delay_from_due_date": delay_from_due_date,
        "Num_of_Delayed_Payment": num_of_delayed_payment,
        "Changed_Credit_Limit": changed_credit_limit,
        "Num_Credit_Inquiries": num_credit_inquiries,
        "Credit_Mix": credit_mix,
        "Outstanding_Debt": outstanding_debt,
        "Credit_Utilization_Ratio": credit_utilization_ratio,
        "Credit_History_Age_Months": credit_history_age_months,
        "Payment_of_Min_Amount": payment_of_min_amount,
        "Total_EMI_per_month": total_emi_per_month,
        "Amount_invested_monthly": amount_invested_monthly,
        "Payment_Behaviour": payment_behaviour,
        "Monthly_Balance": monthly_balance,
        "Credit_Score": score
    })
    return df


def load_data(data_path="data/credit_score_data.csv"):
    """Loads and cleans the real dataset if present, otherwise generates
    synthetic data. Returns (dataframe, using_synthetic: bool)."""
    if os.path.exists(data_path):
        raw = pd.read_csv(data_path, low_memory=False, encoding="utf-8-sig")
        # Strip stray whitespace / BOM characters from column names so
        # exact-name matching (DROP_COLS, TARGET_COL, etc.) works reliably.
        raw.columns = [str(c).strip().lstrip("\ufeff") for c in raw.columns]
        if TARGET_COL not in raw.columns:
            raise ValueError(
                f"'{data_path}' has no '{TARGET_COL}' column. "
                "If this came from Kaggle, make sure you used train.csv, not test.csv "
                "(test.csv has no labels)."
            )
        df = clean_raw_kaggle_data(raw)
        # Safety net: drop any leftover non-numeric columns the cleaning
        # step didn't explicitly handle (e.g. an unexpected ID-like column),
        # rather than letting them silently crash the scaler later.
        feature_cols = [c for c in df.columns if c != TARGET_COL]
        for col in feature_cols:
            if col not in CATEGORICAL_COLS and not pd.api.types.is_numeric_dtype(df[col]):
                print(f"NOTE: dropping unexpected non-numeric column '{col}' "
                      "(not in the expected schema).")
                df = df.drop(columns=[col])
        print(f"Loaded and cleaned real dataset from '{data_path}' -> shape {df.shape}")
        return df, False
    else:
        df = generate_synthetic_credit_data()
        print(f"'{data_path}' not found -> generated a synthetic demo dataset -> shape {df.shape}")
        return df, True

