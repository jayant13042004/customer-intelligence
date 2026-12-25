import numpy as np
import pandas as pd
import pytest

from customer_intelligence.churn import CATEGORICAL, FEATURES, NUMERIC, clean_telco, choose_threshold, metrics, opportunity_summary, score
from customer_intelligence.churn import capacity_report


def example_rows():
    rows = pd.DataFrame({column: ["No", "Yes"] for column in CATEGORICAL})
    for column in NUMERIC:
        rows[column] = [0, 10]
    rows["MonthlyCharges"] = [20.0, 80.0]
    rows["SeniorCitizen"] = [0, 1]
    rows["TotalCharges"] = [" ", "800"]
    rows["Churn"] = ["No", "Yes"]
    return rows[FEATURES + ["Churn"]]


def test_new_customer_blank_total_charges_becomes_zero():
    cleaned = clean_telco(example_rows())
    assert cleaned["TotalCharges"].tolist() == [0.0, 800.0]


def test_non_new_customer_blank_total_charges_is_rejected():
    rows = example_rows()
    rows.loc[1, "TotalCharges"] = " "
    with pytest.raises(ValueError, match="invalid numeric"):
        clean_telco(rows)


def test_missing_scoring_column_is_reported():
    with pytest.raises(ValueError, match="MonthlyCharges"):
        clean_telco(example_rows().drop(columns="MonthlyCharges"), require_target=False)


def test_metrics_and_threshold_are_deterministic():
    y = pd.Series([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    threshold = choose_threshold(y, p)
    assert metrics(y, p, threshold)["f1"] == 1.0
    assert threshold == choose_threshold(y, p)


class FixedModel:
    def predict_proba(self, frame):
        return np.array([[0.8, 0.2], [0.1, 0.9]])


def test_batch_scoring_preserves_rows_and_adds_risk():
    rows = example_rows().drop(columns="Churn")
    scored = score(FixedModel(), rows, threshold=0.5)
    assert scored["predicted_churn"].tolist() == ["No", "Yes"]
    assert scored["risk_group"].astype(str).tolist() == ["Low", "High"]
    assert len(scored) == len(rows)


def test_opportunity_groups_use_only_provided_telco_values():
    summary = opportunity_summary(np.array([0.2, 0.8]), pd.Series([20.0, 80.0]), charge_cutoff=50.0)
    assert summary["customers"].sum() == 2
    assert summary["monthly_charges_total"].sum() == 100.0


def test_capacity_uses_rank_and_population_rate():
    y = pd.Series([0, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    result = capacity_report(y, np.array([.1, .8, .7, .4, .6, .2, .2, .2, .2, .2]))
    top_fifth = next(row for row in result if row["budget_pct"] == 20)
    assert top_fifth["contacts"] == 2
    assert top_fifth["recall"] == 0.5
    assert top_fifth["lift"] == 2.5


def test_invalid_total_is_not_a_new_customer_blank():
    rows = example_rows()
    rows.loc[0, "TotalCharges"] = "typo"
    with pytest.raises(ValueError, match="invalid numeric"):
        clean_telco(rows)
