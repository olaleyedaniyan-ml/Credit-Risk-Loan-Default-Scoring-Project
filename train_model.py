from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loans_full_schema.csv"
MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.joblib"

FEATURES = [
    "emp_length", "state", "homeownership", "verified_income",
    "effective_income", "effective_dti", "delinq_2y",
    "inquiries_last_12m", "total_credit_lines", "open_credit_lines",
    "accounts_opened_24m", "account_never_delinq_percent",
    "public_record_risk", "loan_purpose", "application_type",
    "loan_amount", "loan_to_income", "credit_utilisation",
    "open_account_ratio", "credit_history_years", "term", "installment",
]

RISK_STATUSES = [
    "In Grace Period", "Late (16-30 days)",
    "Late (31-120 days)", "Charged Off",
]


def prepare_training_data(loans: pd.DataFrame):
    loans = loans.copy()
    loans["credit_risk"] = loans["loan_status"].isin(RISK_STATUSES).astype(int)
    loans["effective_income"] = loans["annual_income_joint"].fillna(loans["annual_income"])
    loans["effective_dti"] = loans["debt_to_income_joint"].fillna(loans["debt_to_income"])
    loans["loan_to_income"] = loans["loan_amount"] / loans["effective_income"].replace(0, np.nan)
    loans["credit_utilisation"] = loans["total_credit_utilized"] / loans["total_credit_limit"].replace(0, np.nan)
    loans["open_account_ratio"] = loans["open_credit_lines"] / loans["total_credit_lines"].replace(0, np.nan)
    loans["credit_history_years"] = (2018 - loans["earliest_credit_line"]).clip(lower=0)
    loans["public_record_risk"] = (
        loans["tax_liens"].fillna(0)
        + loans["public_record_bankrupt"].fillna(0)
        + loans["num_collections_last_12m"].fillna(0)
    )
    return loans[FEATURES], loans["credit_risk"]


def make_pipeline(model, numeric_features, categorical_features):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_features),
        ("categories", categorical_pipeline, categorical_features),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def best_f1_threshold(actual, probability):
    precision, recall, thresholds = precision_recall_curve(actual, probability)
    if len(thresholds) == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    return float(thresholds[int(np.nanargmax(f1))])


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Place loans_full_schema.csv at: {DATA_PATH}")

    loans = pd.read_csv(DATA_PATH)
    X, y = prepare_training_data(loans)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    numeric = X_train.select_dtypes(include="number").columns.tolist()
    categorical = X_train.select_dtypes(exclude="number").columns.tolist()

    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, min_samples_leaf=4,
            class_weight="balanced", n_jobs=2, random_state=42
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", n_jobs=2, random_state=42
        ),
    }

    fitted = {}
    scores = {}
    probabilities = {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator, numeric, categorical)
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        fitted[name] = pipeline
        probabilities[name] = probability
        scores[name] = average_precision_score(y_test, probability)
        print(f"{name}: PR-AUC={scores[name]:.4f}")

    best_name = max(scores, key=scores.get)
    best_model = fitted[best_name]
    threshold = best_f1_threshold(y_test, probabilities[best_name])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    package = {
        "model": best_model,
        "threshold": threshold,
        "features": FEATURES,
        "model_name": best_name,
        "pr_auc": float(scores[best_name]),
    }
    joblib.dump(package, MODEL_PATH)
    print(f"Saved {best_name} to {MODEL_PATH}")
    print(f"Decision threshold: {threshold:.6f}")


if __name__ == "__main__":
    main()
