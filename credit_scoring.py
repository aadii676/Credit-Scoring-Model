"""
credit_scoring.py
Task 1: Credit Scoring Model
Predicts an individual's creditworthiness (Poor / Standard / Good) from
past financial data using classification algorithms.

Run with:
    python credit_scoring.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)

from data_loader import load_data, CATEGORICAL_COLS, TARGET_COL

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
sns.set_style("whitegrid")

DATA_PATH = "data/credit_score_data.csv"
MODELS_DIR = "models"
IMAGES_DIR = "images"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)


def main():
    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df, using_synthetic = load_data(DATA_PATH)
    if using_synthetic:
        print("NOTE: training on synthetic demo data. Place the real Kaggle")
        print("'Credit Score Classification' CSV at data/credit_score_data.csv")
        print("and re-run for genuine results.\n")

    print(df.head())
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nTarget class distribution:")
    print(df[TARGET_COL].value_counts())

    # ------------------------------------------------------------------
    # 2. EDA plots
    # ------------------------------------------------------------------
    plt.figure(figsize=(5, 4))
    sns.countplot(x=TARGET_COL, hue=TARGET_COL, data=df,
                  order=df[TARGET_COL].value_counts().index,
                  palette="Set2", legend=False)
    plt.title("Credit score class distribution")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/class_distribution.png")
    plt.close()

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    plt.figure(figsize=(12, 9))
    sns.heatmap(df[numeric_cols].corr(), cmap="coolwarm", center=0)
    plt.title("Feature correlation heatmap")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/correlation_heatmap.png")
    plt.close()

    # ------------------------------------------------------------------
    # 3. Preprocessing: encode categoricals, scale, split
    # ------------------------------------------------------------------
    df_encoded = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        encoders[col] = le

    target_encoder = LabelEncoder()
    df_encoded[TARGET_COL] = target_encoder.fit_transform(df_encoded[TARGET_COL])
    print("\nTarget classes:", list(target_encoder.classes_))

    X = df_encoded.drop(columns=[TARGET_COL])
    y = df_encoded[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # 4. Train models
    # ------------------------------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=8),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    }

    results = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        fitted_models[name] = model
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro")
        rec = recall_score(y_test, y_pred, average="macro")
        f1 = f1_score(y_test, y_pred, average="macro")
        auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

        results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                         "Recall": rec, "F1": f1, "ROC-AUC": auc})

        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    print("\nModel comparison:")
    print(results_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 5. Comparison chart
    # ------------------------------------------------------------------
    results_melt = results_df.melt(id_vars="Model",
                                    value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                    var_name="Metric", value_name="Score")
    plt.figure(figsize=(9, 5))
    sns.barplot(data=results_melt, x="Model", y="Score", hue="Metric")
    plt.ylim(0, 1)
    plt.title("Model comparison across metrics")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/model_comparison.png")
    plt.close()

    # ------------------------------------------------------------------
    # 6. Confusion matrix for best model
    # ------------------------------------------------------------------
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]

    cm = confusion_matrix(y_test, best_model.predict(X_test_scaled))
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_encoder.classes_,
                yticklabels=target_encoder.classes_)
    plt.title(f"Confusion Matrix - {best_name} (best model)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/confusion_matrix.png")
    plt.close()

    # ------------------------------------------------------------------
    # 7. Feature importance (Random Forest)
    # ------------------------------------------------------------------
    importances = pd.Series(fitted_models["Random Forest"].feature_importances_,
                             index=X.columns).sort_values(ascending=False)
    plt.figure(figsize=(8, 6))
    sns.barplot(x=importances.values, y=importances.index,
                hue=importances.index, palette="viridis", legend=False)
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(f"{IMAGES_DIR}/feature_importance.png")
    plt.close()

    # ------------------------------------------------------------------
    # 8. Save best model + scaler + encoders
    # ------------------------------------------------------------------
    joblib.dump(best_model, f"{MODELS_DIR}/best_credit_score_model.joblib")
    joblib.dump(scaler, f"{MODELS_DIR}/scaler.joblib")
    joblib.dump(encoders, f"{MODELS_DIR}/feature_encoders.joblib")
    joblib.dump(target_encoder, f"{MODELS_DIR}/target_encoder.joblib")
    joblib.dump(list(X.columns), f"{MODELS_DIR}/feature_columns.joblib")

    print(f"\nSaved best model ({best_name}) and preprocessing objects to '{MODELS_DIR}/'")
    print(f"Charts saved to '{IMAGES_DIR}/'")


if __name__ == "__main__":
    main()
