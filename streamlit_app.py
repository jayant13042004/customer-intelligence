"""Customer intelligence portfolio app. Models are trained offline."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from customer_intelligence.churn import FEATURES, score  # noqa: E402
from customer_intelligence.explain import explain_customer
from customer_intelligence.paths import APP_ASSETS  # noqa: E402

st.set_page_config(page_icon=":material/insights:", layout="wide")


@st.cache_data
def read_json(name: str) -> dict:
    return json.loads((APP_ASSETS / name).read_text(encoding="utf-8"))


@st.cache_data
def read_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(APP_ASSETS / name)


@st.cache_resource
def churn_model():
    return joblib.load(APP_ASSETS / "churn_model.joblib")


def bar_chart(frame: pd.DataFrame, category: str, value: str, alt: str, *, percent: bool = False):
    st.echarts_chart({
        "tooltip": {"trigger": "axis", "valueFormatter": "percent" if percent else "compact"},
        "dataset": {"source": frame},
        "xAxis": {"type": "category"}, "yAxis": {"type": "value", "axisLabel": {"formatter": "percent" if percent else "compact"}},
        "series": [{"type": "bar", "encode": {"x": category, "y": value}}],
    }, alt=alt)


def ready(names: list[str]) -> bool:
    absent = [name for name in names if not (APP_ASSETS / name).exists()]
    if absent:
        st.warning("Training artifacts are missing. Run the data download and training commands in README.md to see measured results.", title="Run training first")
        st.caption("Missing: " + ", ".join(absent))
        return False
    return True


def overview():
    st.title("Customer intelligence")
    st.write("Two independent case studies: telco churn classification and retail transaction segmentation.")
    st.info("The datasets describe different populations. Results cannot be joined at the customer level.")
    if not ready(["churn_metrics.json", "retail_metrics.json", "churn_by_contract.csv"]):
        return
    churn = read_json("churn_metrics.json")
    retail = read_json("retail_metrics.json")
    with st.container(horizontal=True):
        st.metric("Telco customers", f"{churn['rows']:,}", border=True)
        st.metric("Held-out PR-AUC", f"{churn['test']['pr_auc']:.3f}", border=True)
        st.metric("Retail customers", f"{retail['customers']:,}", border=True)
        st.metric("Retail segments", retail["selected_k"], border=True)
    st.subheader("Churn by contract")
    distribution = read_csv("churn_by_contract.csv")
    bar_chart(distribution, "Contract", "churn_rate", "Observed churn differs by contract type in the fictional telco sample", percent=True)
    st.caption("Descriptive association only; contract type is not proven to cause churn.")


def churn_evaluation():
    st.title("Churn model and evaluation")
    if not ready(["churn_metrics.json", "churn_model.joblib"]):
        return
    report = read_json("churn_metrics.json")
    st.write(f"Selected model: **{report['selected_model']}** using {report['selection_metric']} on a validation set. The test set was held out until selection and threshold choice were finished.")
    with st.container(horizontal=True):
        for key in ["precision", "recall", "f1", "roc_auc", "pr_auc"]:
            st.metric(key.upper().replace("_", "-"), f"{report['test'][key]:.3f}", border=True)
    st.write(f"Decision threshold: **{report['threshold']:.2f}** (chosen for validation F1).")
    st.subheader("Model selection on validation data")
    models = pd.DataFrame.from_dict(report["validation_models"], orient="index").drop(columns="confusion_matrix")
    st.dataframe(models.sort_values("pr_auc", ascending=False).round(4), alt="Validation metrics at threshold 0.50, ranked by average precision")
    st.caption("PR-AUC uses average precision. The other classification metrics use a 0.50 cutoff. ROC-AUC and average precision summarize all thresholds.")
    st.subheader("How the contact list changes")
    scenarios = []
    for cutoff, values in report["test_thresholds"].items():
        (_, fp), (fn, tp) = values["confusion_matrix"]
        scenarios.append({"Cutoff": cutoff, "Flagged": tp + fp, "Churners found": tp, "False alarms": fp,
                          "Missed": fn, "Precision": values["precision"], "Recall": values["recall"]})
    st.dataframe(pd.DataFrame(scenarios).round(3), hide_index=True, alt="Held-out churn trade-offs across three illustrative thresholds")
    st.caption(f"Brier score {report['brier']:.3f} versus {report['baseline_brier']:.3f} for the development churn rate. Lower means less squared probability error.")
    if ready(["precision_recall_curve.csv", "roc_curve.csv"]):
        left, right = st.columns(2)
        with left:
            pr = read_csv("precision_recall_curve.csv")
            st.plotly_chart(px.line(pr, x="recall", y="precision", title="Held-out precision–recall curve"), alt="Precision falls as the churn model recalls more positive cases")
        with right:
            roc = read_csv("roc_curve.csv")
            st.plotly_chart(px.line(roc, x="false_positive_rate", y="true_positive_rate", title="Held-out ROC curve"), alt="True positive rate rises with false positive rate across churn thresholds")
    st.write("Confusion matrix: rows are actual No/Yes; columns are predicted No/Yes.")
    matrix = pd.DataFrame(report["test"]["confusion_matrix"], index=pd.Index(["Actual No", "Actual Yes"]),
                          columns=pd.Index(["Predicted No", "Predicted Yes"]))
    st.table(matrix, alt="Held-out confusion matrix for the selected churn model")
    st.caption("These scores describe a fictional IBM sample, not deployed customer performance. Thresholds shown on the test set are descriptive; they were not used to select the model.")


def churn_scoring():
    st.title("Batch churn scoring and explanations")
    st.write("Upload a CSV with the 19 predictor columns used by the IBM Telco model. CustomerID is optional. No target label is needed.")
    with st.expander("Required predictor columns"):
        st.code(", ".join(FEATURES))
    if (APP_ASSETS / "sample_churn_input.csv").exists():
        st.download_button("Download IBM sample input", (APP_ASSETS / "sample_churn_input.csv").read_bytes(), file_name="sample_churn_input.csv", mime="text/csv")
    if not ready(["churn_model.joblib", "churn_metrics.json", "shap_background.csv"]):
        return
    file = st.file_uploader("Customer CSV", type="csv", max_upload_size=5)
    if file is None:
        if not st.toggle("Try three fictional IBM customers", key="sample"):
            st.info("Upload a CSV or try the sample above.")
            return
        file = APP_ASSETS / "sample_churn_input.csv"
    try:
        frame = pd.read_csv(file, nrows=5001)
        if frame.empty:
            raise ValueError("The CSV has no rows")
        if len(frame) > 5000:
            raise ValueError("Upload at most 5,000 rows at a time")
        scored = score(churn_model(), frame, read_json("churn_metrics.json")["threshold"])
    except (ValueError, pd.errors.ParserError) as exc:
        st.error(str(exc), title="Could not score this file")
        return
    st.success(f"Scored {len(scored):,} rows")
    st.dataframe(scored[[column for column in ["customerID", "churn_probability", "risk_group", "predicted_churn"] if column in scored]].head(100), hide_index=True, alt="First 100 scored telco customers with churn probability and risk group")
    st.download_button("Download all scored rows", scored.to_csv(index=False).encode("utf-8"), file_name="churn_scores.csv", mime="text/csv")
    st.subheader("Explain one prediction")
    row_index = st.number_input("Row number (starting at 1)", min_value=1, max_value=len(scored), value=1)
    if st.button("Calculate SHAP values"):
        try:
            row = scored.iloc[[int(row_index) - 1]]
            with st.spinner("Explaining the score…"):
                base, contributions = explain_customer(churn_model(), row, read_csv("shap_background.csv"))
            st.write(f"Training sample average **{base:.1%}** · Selected customer **{row.churn_probability.iloc[0]:.1%}**")
            st.dataframe(contributions.round(3), hide_index=True, alt="Feature contributions in percentage points, largest magnitude first")
            st.caption("Positive contributions raise the score. Negative ones lower it. These estimates describe model behavior and cannot establish cause.")
        except Exception as exc:
            st.error(f"Explanation failed: {exc}", title="Could not explain this row")


def segments():
    st.title("RFM segmentation")
    if not ready(["retail_metrics.json", "segment_profiles.csv"]):
        return
    report = read_json("retail_metrics.json")
    st.write(f"Reference date: **{report['reference_date'][:10]}**. Recency is days since last purchase; frequency is distinct invoices; monetary value is observed gross spend after the documented exclusions.")
    st.write(f"K-Means chose **{report['selected_k']}** clusters by sampled silhouette. Stability ARI across two seeds: **{report['cluster_stability_ari']:.3f}**.")
    scores = pd.DataFrame([{"k": int(k), "silhouette": value} for k, value in report["silhouette_by_k"].items()])
    bar_chart(scores, "k", "silhouette", "Silhouette score by candidate cluster count")
    st.caption(report["outlier_rule"])
    st.subheader("Profiles and business-readable labels")
    profiles = read_csv("segment_profiles.csv")
    profiles = profiles.set_index("profile_label")[["customers", "median_recency", "median_frequency", "median_monetary"]]
    profiles.columns = ["Customers", "Days since purchase", "Invoices", "Gross spend (£)"]
    st.dataframe(profiles.round(2).rename_axis("Profile"), alt="Customer counts and median RFM values that support each segment label")
    st.caption("Names are descriptive rules derived from median profiles; they are not ground-truth customer types.")


def retention():
    st.title("Retention opportunities")
    st.write("Two independent views of retention. Retail cohorts measure repeat purchasing. Telco scoring can rank outreach candidates after you upload a file on the scoring page.")
    if ready(["cohort_retention.csv", "retail_metrics.json"]):
        cohort = read_csv("cohort_retention.csv").rename(columns={"cohort": "Cohort"})
        st.subheader("Retail purchase cohorts")
        st.dataframe(cohort, hide_index=True, alt="Monthly repeat-purchase share by first-purchase cohort and months since first purchase")
        st.caption("The source ends in December 2011; later cohort months are unobserved. This is repeat purchase, not subscription retention.")
    st.subheader("Telco prioritization framework")
    if ready(["churn_metrics.json"]):
        report = read_json("churn_metrics.json")
        capacity = pd.DataFrame(report["capacity"])
        example = capacity.query("budget_pct == 10").iloc[0]
        st.write(f"With a 10% contact budget, the top **{example.contacts:.0f}** scores include **{example.churners:.0f}** observed churners. "
                 f"That is **{example.lift:.2f}×** the churn rate in the test sample.")
        st.dataframe(capacity.round(3), hide_index=True, alt="Churners found at four contact budgets compared to random selection")
        st.caption(f"Lift compares the selected group's churn rate with the full test rate. The monthly charge median on development data was {report['charge_median']:.2f}.")
    if ready(["retention_opportunities.csv"]):
        opportunity = read_csv("retention_opportunities.csv")
        st.dataframe(opportunity, hide_index=True, alt="Held-out fictional telco customers grouped by predicted churn risk and monthly charge band")
        st.caption("Risk bands use probability cutoffs of 0.30 and 0.60. Charge bands use the development-set median monthly charge. These aggregates come from the held-out IBM sample and are descriptive, not a campaign ROI estimate.")
    st.markdown("1. Score customers using the churn page. 2. Consider predicted risk, monthly charges, outreach cost, and contact capacity. 3. Test any intervention with a randomized holdout before claiming lift.")
    st.warning("Monthly charges are a revenue proxy, not CLV. Prediction does not establish that an offer will prevent churn.")


def limitations():
    st.title("Data and model limitations")
    st.markdown("""
- **Telco:** IBM's sample is fictional and cross-sectional. The exact prediction time and future outcome window are not documented well enough for production claims. CustomerID is excluded from features. Preprocessing is fit on development data only.
- **Retail:** The UCI store includes wholesalers. Unknown customer IDs, cancellations, and nonpositive quantity or price are excluded. Returns are not netted against earlier orders; monetary value is therefore an observed positive-purchase measure.
- **Segmentation:** K-Means requires a chosen cluster count and creates descriptive groups, not objectively true customer classes. The silhouette and stability checks do not prove business value.
- **Across datasets:** No customer-level join or joint high-risk/high-value segment is valid.
- **CLV and retention:** No CLV estimate or causal campaign-effect claim is made. A future project would need a defined prediction horizon and an intervention experiment.
""")


pages = [
    st.Page(overview, title="Overview", icon=":material/space_dashboard:"),
    st.Page(churn_evaluation, title="Churn evaluation", icon=":material/analytics:"),
    st.Page(churn_scoring, title="Churn scoring", icon=":material/upload_file:"),
    st.Page(segments, title="RFM segments", icon=":material/groups:"),
    st.Page(retention, title="Retention opportunities", icon=":material/trending_up:"),
    st.Page(limitations, title="Limitations", icon=":material/info:"),
]
if __name__ == "__main__":
    st.navigation(pages).run()
