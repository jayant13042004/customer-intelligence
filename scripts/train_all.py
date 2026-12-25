"""Recreate both model artifacts from separately sourced raw datasets."""

import argparse
import json
import shutil
import pandas as pd

from customer_intelligence import churn, retail
from customer_intelligence.paths import APP_ASSETS, ARTIFACTS, RAW


def publish_assets(names: list[str]) -> None:
    APP_ASSETS.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy2(ARTIFACTS / name, APP_ASSETS / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--module", choices=["churn", "retail", "all"], default="all")
    module = parser.parse_args().module
    if module in ("churn", "all"):
        telco = pd.read_csv(RAW / "Telco-Customer-Churn.csv")
        report = churn.train(telco, ARTIFACTS)
        publish_assets(["churn_model.joblib", "churn_metrics.json", "churn_by_contract.csv",
                        "shap_background.csv", "precision_recall_curve.csv", "roc_curve.csv",
                        "retention_opportunities.csv"])
        sample = telco.drop(columns=["Churn", "customerID"]).head(3)
        sample.to_csv(APP_ASSETS / "sample_churn_input.csv", index=False)
        print(json.dumps(report["test"], indent=2))
    if module in ("retail", "all"):
        report = retail.train(pd.read_excel(RAW / "Online Retail.xlsx"), ARTIFACTS)
        publish_assets(["retail_metrics.json", "segment_profiles.csv", "cohort_retention.csv"])
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
