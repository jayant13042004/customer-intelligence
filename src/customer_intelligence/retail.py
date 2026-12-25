"""UCI Online Retail cleaning, RFM segmentation, and purchase cohorts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

SEED = 42
REQUIRED = ["InvoiceNo", "InvoiceDate", "CustomerID", "Quantity", "UnitPrice"]
RFM = ["recency", "frequency", "monetary"]


def clean_transactions(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing = sorted(set(REQUIRED) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing retail columns: {', '.join(missing)}")
    data = frame.copy()
    for column in ("CustomerID", "InvoiceNo"):
        data[column] = data[column].astype("string").str.strip().replace("", pd.NA)
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")
    valid = (
        data["CustomerID"].notna() & data["InvoiceDate"].notna()
        & data["InvoiceNo"].notna() & ~data["InvoiceNo"].astype(str).str.upper().str.startswith("C")
        & data["Quantity"].gt(0) & data["UnitPrice"].gt(0)
        & np.isfinite(data["Quantity"]) & np.isfinite(data["UnitPrice"])
    )
    removed = int((~valid).sum())
    data = data.loc[valid].copy()
    if data.empty:
        raise ValueError("No valid purchases after cleaning")
    data["CustomerID"] = data["CustomerID"].astype(str).str.replace(r"\.0$", "", regex=True)
    data["revenue"] = data["Quantity"] * data["UnitPrice"]
    return data, {"input_rows": len(frame), "kept_rows": len(data), "removed_rows": removed,
                  "rule": "Known customer, valid date/invoice, positive quantity and price; cancel invoices excluded"}


def build_rfm(purchases: pd.DataFrame, reference_date: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.Timestamp]:
    last = purchases["InvoiceDate"].max()
    if not isinstance(last, pd.Timestamp):
        raise ValueError("At least one dated purchase is required")
    reference = pd.Timestamp(reference_date) if reference_date is not None else last.normalize() + pd.DateOffset(days=1)
    if not isinstance(reference, pd.Timestamp) or last >= reference:
        raise ValueError("Reference date must be after the last included purchase")
    grouped = purchases.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        frequency=("InvoiceNo", "nunique"),
        monetary=("revenue", "sum"),
    )
    grouped["recency"] = (reference.normalize() - grouped["last_purchase"].dt.normalize()).dt.days
    return grouped[RFM].reset_index(), reference


def transform_rfm(rfm: pd.DataFrame, caps: dict | None = None, scaler: StandardScaler | None = None):
    values = rfm[RFM].astype(float).copy()
    if caps is None:
        caps = {column: float(values[column].quantile(0.99)) for column in RFM}
    for column in RFM:
        values[column] = values[column].clip(upper=caps[column])
    values = np.log1p(values)
    if scaler is None:
        scaler = StandardScaler().fit(values)
    return scaler.transform(values), caps, scaler


def segment_profiles(rfm: pd.DataFrame) -> pd.DataFrame:
    profiles = rfm.groupby("segment_id").agg(
        customers=("CustomerID", "size"),
        median_recency=("recency", "median"),
        median_frequency=("frequency", "median"),
        median_monetary=("monetary", "median"),
    ).reset_index()
    overall = rfm[RFM].median()
    def label(row):
        if row["median_recency"] > overall["recency"] * 1.5:
            return "Longer since last purchase"
        if row["median_frequency"] > overall["frequency"] and row["median_monetary"] > overall["monetary"]:
            return "Frequent high spend"
        if row["median_recency"] < overall["recency"] and row["median_frequency"] <= overall["frequency"]:
            return "Recent low frequency"
        return "Developing"
    profiles["profile_label"] = profiles.apply(label, axis=1)
    profiles["display_name"] = profiles.apply(lambda row: f"Segment {int(row['segment_id'])}: {row['profile_label']}", axis=1)
    return profiles


def monthly_cohorts(purchases: pd.DataFrame) -> pd.DataFrame:
    activity = purchases[["CustomerID", "InvoiceDate"]].copy()
    activity["month"] = activity["InvoiceDate"].dt.to_period("M")
    activity["cohort"] = activity.groupby("CustomerID")["month"].transform("min")
    activity = activity.drop_duplicates(["CustomerID", "month"])
    activity["months_since_first"] = (activity["month"].dt.year - activity["cohort"].dt.year) * 12 + activity["month"].dt.month - activity["cohort"].dt.month
    counts = activity.groupby(["cohort", "months_since_first"])["CustomerID"].nunique().unstack(fill_value=0)
    last_observed_month = activity["month"].max()
    horizon = last_observed_month.ordinal - activity["month"].min().ordinal
    counts = counts.reindex(columns=range(horizon + 1), fill_value=0)
    retention = counts.div(counts[0], axis=0)
    for cohort in retention.index:
        for offset in retention.columns:
            if cohort + int(offset) > last_observed_month:
                retention.loc[cohort, offset] = np.nan
    retention.index = retention.index.astype(str)
    return retention


def train(frame: pd.DataFrame, output: Path) -> dict:
    purchases, cleaning = clean_transactions(frame)
    rfm, reference = build_rfm(purchases)
    if len(rfm) < 30:
        raise ValueError("Need at least 30 customers for segmentation")
    features, caps, scaler = transform_rfm(rfm)
    sample = np.random.default_rng(SEED).choice(len(rfm), size=min(len(rfm), 3000), replace=False)
    scores = {}
    for k in range(2, min(7, len(rfm))):
        candidate = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(features)
        scores[k] = float(silhouette_score(features[sample], candidate.labels_[sample]))
    selected_k = max(scores, key=lambda k: scores[k])
    model = KMeans(n_clusters=selected_k, n_init=20, random_state=SEED).fit(features)
    comparison = KMeans(n_clusters=selected_k, n_init=20, random_state=SEED + 1).fit(features)
    rfm["segment_id"] = model.labels_
    profiles = segment_profiles(rfm)
    cohorts = monthly_cohorts(purchases)
    result = {
        "source": "UCI Online Retail", "seed": SEED, "cleaning": cleaning,
        "customers": len(rfm), "reference_date": str(reference),
        "features": RFM, "outlier_rule": "cap each RFM feature at the 99th percentile, then log1p and standard scale",
        "silhouette_by_k": {str(k): v for k, v in scores.items()},
        "selected_k": selected_k, "cluster_stability_ari": float(adjusted_rand_score(model.labels_, comparison.labels_)),
        "selection_rule": "highest sampled silhouette among k=2..6; review profiles for interpretability",
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "caps": caps}, output / "retail_model.joblib")
    rfm.to_csv(output / "rfm_customers.csv", index=False)
    profiles.to_csv(output / "segment_profiles.csv", index=False)
    cohorts.to_csv(output / "cohort_retention.csv")
    (output / "retail_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
