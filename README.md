# 💳 Credit Scoring Model

## 📌 Project Overview
Predicts an individual's **creditworthiness** — Poor, Standard, or Good —
from past financial data using classification algorithms.

## 🎯 Objective
Given a person's income, debts, payment history, and other financial
attributes, classify their credit score category.

---
## 📂 Dataset
Built around the schema of Kaggle's **"Credit Score Classification"**
dataset (income, debts, payment history, credit history, etc.).

This script looks for `data/credit_score_data.csv`:
- **If you have the real file:** download it from Kaggle, save it as
  `data/credit_score_data.csv`, and re-run.
- **If it's missing:** the script auto-generates a schema-matched
  synthetic dataset (2,000 rows) so the whole pipeline still runs
  end-to-end. Swap in the real file before drawing real conclusions.

Key columns: `Age, Occupation, Annual_Income, Monthly_Inhand_Salary,
Num_Bank_Accounts, Num_Credit_Card, Interest_Rate, Num_of_Loan,
Delay_from_due_date, Num_of_Delayed_Payment, Changed_Credit_Limit,
Num_Credit_Inquiries, Credit_Mix, Outstanding_Debt,
Credit_Utilization_Ratio, Credit_History_Age_Months,
Payment_of_Min_Amount, Total_EMI_per_month, Amount_invested_monthly,
Payment_Behaviour, Monthly_Balance, Credit_Score (target)`.

---
## 🛠 Technologies Used
- Python 3
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- joblib

---
## 🤖 Machine Learning Algorithms
- **Logistic Regression**
- **Decision Tree**
- **Random Forest**

Categorical columns are label-encoded, numeric features are standardized,
and the target (`Credit_Score`) is a 3-class label.

---
## 📊 Evaluation Metrics
Each model is evaluated with macro-averaged **Precision, Recall, F1-score**,
one-vs-rest **ROC-AUC**, plus a confusion matrix for the best model.

---
## 🏆 Best Model (on synthetic demo data)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 85.0% | 86.3% | 81.7% | 83.6% | 0.945 |
| Decision Tree | 79.3% | 78.1% | 77.8% | 78.0% | 0.859 |
| Logistic Regression | 78.0% | 76.9% | 76.3% | 76.6% | 0.913 |

Random Forest performs best across every metric. These numbers are from
the synthetic demo dataset — results on the real Kaggle data will differ.

---
## 📁 Project Structure
```
Credit-Scoring-Model/
├── data/
│   └── credit_score_data.csv   # put the real Kaggle dataset here
├── models/                     # saved model + encoders (after running)
├── images/                     # saved charts (after running)
├── data_loader.py               # loads real data or generates synthetic fallback
├── credit_scoring.py            # main script: EDA, training, evaluation, saving
├── predict.py                   # loads saved model, scores a new applicant
├── requirements.txt
├── .vscode/
└── README.md
```

---
## ⚙️ Installation

```bash
cd Credit-Scoring-Model
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---
## ▶️ Run the Project

**Train and evaluate all models:**
```bash
python credit_scoring.py
```

**Predict a new applicant's credit score** (after training, uses the saved model):
```bash
python predict.py
```

---
## 📈 Output
Running `credit_scoring.py` produces:
- Console output: dataset summary, missing values, per-model classification reports, comparison table
- `images/class_distribution.png` — target class balance
- `images/correlation_heatmap.png` — feature correlations
- `images/model_comparison.png` — metrics across all 3 models
- `images/confusion_matrix.png` — confusion matrix for the best model
- `images/feature_importance.png` — Random Forest feature importance
- `models/` — saved model, scaler, encoders, and feature column order

---
## 💡 Features
- Automatic fallback to synthetic data if the real CSV is missing, so the
  project always runs.
- Full EDA and 3-model comparison on identical metrics.
- Feature importance ranking.
- Saved, reusable model + preprocessing objects.
- `predict.py` script ready to score new applicants without retraining.

---
## 🚀 Future Improvements
- Hyperparameter tuning with `GridSearchCV`.
- Try XGBoost or Gradient Boosting for comparison.
- Handle class imbalance explicitly (`class_weight="balanced"`, SMOTE).
- Add SHAP values for per-prediction explainability.
- Wrap `predict.py` in a small Flask/FastAPI endpoint or CLI tool.

---
## 📜 Requirements
```
numpy
pandas
matplotlib
seaborn
scikit-learn
joblib
```

---
## 👨‍💻 Author
Built as a machine learning practice project on creditworthiness
prediction from structured financial data.

---
## 📄 License
This project is developed for educational and internship purposes only.
The dataset schema is based on the Kaggle "Credit Score Classification" dataset.
