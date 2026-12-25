import pandas as pd
import pytest

from customer_intelligence.retail import build_rfm, clean_transactions, monthly_cohorts


def purchases():
    return pd.DataFrame({
        "InvoiceNo": ["1", "2", "C3", "4", "5"],
        "InvoiceDate": ["2011-01-02", "2011-02-01", "2011-02-03", "2011-02-10", "2011-02-12"],
        "CustomerID": [101, 101, 101, 202, None],
        "Quantity": [2, 1, -1, 1, 1],
        "UnitPrice": [5.0, 10.0, 10.0, 7.0, 2.0],
    })


def test_cleaning_excludes_cancellations_and_unknown_customer():
    clean, log = clean_transactions(purchases())
    assert log["removed_rows"] == 2
    assert clean["revenue"].sum() == 27.0


def test_rfm_reference_and_invoice_frequency():
    clean, _ = clean_transactions(purchases())
    rfm, reference = build_rfm(clean)
    assert reference == pd.Timestamp("2011-02-11")
    customer = rfm.set_index("CustomerID").loc["101"]
    assert customer["frequency"] == 2
    assert customer["monetary"] == 20.0
    assert customer["recency"] == 10


def test_reference_must_follow_purchases():
    clean, _ = clean_transactions(purchases())
    with pytest.raises(ValueError, match="after"):
        build_rfm(clean, pd.Timestamp("2011-02-01"))


def test_afternoon_purchase_counts_as_previous_calendar_day():
    clean, _ = clean_transactions(purchases())
    clean.loc[clean.CustomerID == "202", "InvoiceDate"] = pd.Timestamp("2011-02-10 15:20")
    rfm, _ = build_rfm(clean)
    assert rfm.set_index("CustomerID").loc["202", "recency"] == 1


def test_month_without_any_repeat_orders_is_observed_zero():
    clean, _ = clean_transactions(purchases())
    cohort = monthly_cohorts(clean.drop(index=1))
    assert cohort.loc["2011-01", 1] == 0
    assert pd.isna(cohort.loc["2011-02", 1])


def test_cohort_retention_is_customer_based():
    clean, _ = clean_transactions(purchases())
    cohort = monthly_cohorts(clean)
    assert cohort.loc["2011-01", 0] == 1.0
    assert cohort.loc["2011-01", 1] == 1.0
    assert pd.isna(cohort.loc["2011-02", 1])
