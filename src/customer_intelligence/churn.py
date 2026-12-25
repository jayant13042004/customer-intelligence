"""Telco churn cleaning, validation, model comparison, and scoring."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
    precision_recall_curve, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def clean_telco(frame: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    required = FEATURES + (["Churn"] if require_target else [])
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing churn columns: {', '.join(missing)}")
    clean = frame.copy()
    blank_total = clean["TotalCharges"].fillna("").astype(str).str.strip().eq("")
    for column in NUMERIC:
        clean[column] = pd.to_numeric(clean[column], errors="coerce")
    fresh = clean["tenure"].eq(0) & blank_total
    clean.loc[fresh, "TotalCharges"] = 0.0
    bad_numeric = ~np.isfinite(clean[NUMERIC]).all(axis=1)
    if bad_numeric.any():
        raise ValueError(f"{int(bad_numeric.sum())} rows have invalid numeric features")
    if (clean["tenure"] < 0).any() or (clean[["MonthlyCharges", "TotalCharges"]] < 0).any().any():
        raise ValueError("Charges and tenure must be nonnegative")
    if not clean["SeniorCitizen"].isin([0, 1]).all() or (clean["tenure"] % 1 != 0).any():
        raise ValueError("Use 0 or 1 for SeniorCitizen and whole months for tenure")
    if clean[CATEGORICAL].replace(r"^\s*$", np.nan, regex=True).isna().any().any():
        raise ValueError("Categorical features contain missing values")
    if require_target and not clean["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Churn must contain only Yes or No")
    return clean


def pipeline_for(estimator: object) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="error", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def metrics(y_true: pd.Series | np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    labels = (probabilities >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "f1": float(f1_score(y_true, labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, labels).tolist(),
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    candidates = np.arange(10, 91, 5) / 100
    return float(max(candidates, key=lambda t: (f1_score(y_true, probabilities >= t), -abs(t - 0.5))))


def capacity_report(y: pd.Series, probabilities: np.ndarray) -> list[dict]:
    """Estimate yield at fixed contact budgets, breaking ties in input order."""
    ranked = y.to_numpy()[np.argsort(-probabilities, kind="stable")]
    rows = []
    for percent in (5, 10, 20, 30):
        contacts = max(1, round(len(ranked) * percent / 100))
        hits = int(ranked[:contacts].sum())
        rows.append(dict(budget_pct=percent, contacts=contacts, churners=hits,
                         precision=hits / contacts, recall=hits / int(y.sum()),
                         lift=hits / contacts / float(y.mean())))
    return rows


def risk_band(probabilities):
    return pd.cut(probabilities, bins=[0, 0.3, 0.6, np.inf], right=False,
                  labels=["Low", "Medium", "High"])


def opportunity_summary(probabilities: np.ndarray, monthly_charges: pd.Series, charge_cutoff: float) -> pd.DataFrame:
    """Descriptive outreach groups; charges are a monthly revenue proxy, not CLV."""
    sample = pd.DataFrame({"probability": probabilities, "monthly_charges": monthly_charges.to_numpy()})
    sample["risk_group"] = risk_band(sample["probability"])
    sample["charge_band"] = np.where(sample["monthly_charges"] >= charge_cutoff, "At or above median", "Below median")
    return sample.groupby(["risk_group", "charge_band"], observed=True).agg(
        customers=("probability", "size"),
        average_churn_probability=("probability", "mean"),
        monthly_charges_total=("monthly_charges", "sum"),
    ).reset_index()


def train(frame: pd.DataFrame, output: Path) -> dict:
    data = clean_telco(frame)
    if "customerID" in data and (data.customerID.isna().any() or data.customerID.duplicated().any()):
        raise ValueError("Training requires one row per customerID")
    if data["Churn"].nunique() != 2 or data["Churn"].value_counts().min() < 10:
        raise ValueError("Need at least 10 rows in each churn class")
    x, y = data[FEATURES], data["Churn"].eq("Yes").astype(int)
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=0.20, stratify=y, random_state=SEED)
    x_train, x_valid, y_train, y_valid = train_test_split(x_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED)
    candidates = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "xgboost": XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", n_jobs=2, random_state=SEED),
    }
    comparison = {}
    validation_scores = {}
    for name, estimator in candidates.items():
        model = pipeline_for(estimator).fit(x_train, y_train)
        p = model.predict_proba(x_valid)[:, 1]
        comparison[name] = metrics(y_valid, p, 0.5)
        validation_scores[name] = p
    winner = max(comparison, key=lambda name: comparison[name]["pr_auc"])
    threshold = choose_threshold(y_valid, validation_scores[winner])
    model = pipeline_for(candidates[winner]).fit(x_dev, y_dev)
    p_test = model.predict_proba(x_test)[:, 1]
    result = {
        "source": "IBM Telco Customer Churn fictional sample",
        "seed": SEED, "rows": len(data), "test_rows": len(x_test),
        "class_rate": float(y.mean()), "selected_model": winner,
        "selection_metric": "validation PR-AUC", "threshold": threshold,
        "validation_models": comparison,
        "capacity": capacity_report(y_test, p_test),
        "charge_median": float(x_dev.MonthlyCharges.median()),
        "brier": float(brier_score_loss(y_test, p_test)),
        "baseline_brier": float(brier_score_loss(y_test, np.full(len(y_test), y_dev.mean()))),
        "test": metrics(y_test, p_test, threshold),
        "test_thresholds": {str(t): metrics(y_test, p_test, t) for t in [0.3, 0.5, 0.7]},
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "churn_model.joblib")
    precision, recall, _ = precision_recall_curve(y_test, p_test)
    fpr, tpr, _ = roc_curve(y_test, p_test)
    pd.DataFrame({"recall": recall, "precision": precision}).to_csv(output / "precision_recall_curve.csv", index=False)
    pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr}).to_csv(output / "roc_curve.csv", index=False)
    x_train.sample(min(30, len(x_train)), random_state=SEED).to_csv(output / "shap_background.csv", index=False)
    distribution = data.groupby("Contract")["Churn"].agg(
        customers="size", churn_rate=lambda values: values.eq("Yes").mean()
    ).reset_index()
    distribution.to_csv(output / "churn_by_contract.csv", index=False)
    opportunity_summary(p_test, x_test["MonthlyCharges"], float(x_dev["MonthlyCharges"].median())).to_csv(output / "retention_opportunities.csv", index=False)
    (output / "churn_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def score(model: Pipeline, frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    clean = clean_telco(frame, require_target=False)
    if isinstance(model, Pipeline):
        encoder = model.named_steps["preprocess"].named_transformers_["categorical"]
        for name, allowed in zip(CATEGORICAL, encoder.categories_):
            if not clean[name].isin(allowed).all():
                raise ValueError(f"Invalid {name}. Choose from {', '.join(allowed)}")
    result = clean.copy()
    result["churn_probability"] = model.predict_proba(clean[FEATURES])[:, 1]
    result["risk_group"] = risk_band(result["churn_probability"])
    result["predicted_churn"] = np.where(result["churn_probability"] >= threshold, "Yes", "No")
    return result
