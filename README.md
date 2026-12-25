# Customer intelligence: churn and retail segments

A reproducible data science portfolio project with two independent case studies. The churn module classifies customers in IBM's fictional Telco sample. The segmentation module groups customers from a separate UK online retail transaction dataset. A Streamlit app presents measured results, batch scoring, explanations, cohorts, and limitations.

**If a retention team can contact 10% of customers, how much churn can it find?** In a held-out sample of 1,409 accounts, 108 of the 141 highest scores were actual churners. This gives **76.6% precision**, **28.9% recall** and **2.89× lift** over the sample churn rate. Whether any contact would prevent churn remains an experimental question.

| Retail profile | Customers | Median days since purchase | Median invoices | Median gross spend |
| --- | ---: | ---: | ---: | ---: |
| Longer since last purchase | 2,655 | 97 | 1 | £361.62 |
| Frequent high spend | 1,683 | 17 | 6 | £2,053.02 |

[Rebuild journal](PROGRESS.md) · [Modeling decisions](DECISIONS.md) · [Interview walkthrough](INTERVIEW.md) · [Scoring example](app_assets/sample_churn_input.csv)

**Repository** [jayant13042004/customer-intelligence](https://github.com/jayant13042004/customer-intelligence). The Streamlit Community Cloud deployment is pending.

## Why these modules stay separate

```mermaid
flowchart LR
    A[IBM Telco CSV] --> B[Clean and validate]
    B --> C[Train and evaluate churn models]
    C --> D[Saved churn model and metrics]
    E[UCI Online Retail XLSX] --> F[Clean transactions]
    F --> G[RFM, K-Means, cohorts]
    G --> H[Saved profiles and metrics]
    D --> I[Streamlit app]
    H --> I
```

The two datasets describe different customer populations. The app never joins them or claims a customer is both high churn risk and high retail value.

## Reproduce on Windows PowerShell

Use Python 3.12. The tracked `app_assets/` folder lets you run the demo and tests immediately after installing dependencies.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

For full training, run the following from the repository root. Append `--module churn` or `--module retail` to the training command to rebuild just one study. Restart Streamlit after replacing the files.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe scripts\train_all.py
```

If `python` points to another version, replace the first command with the path to a Python 3.12 executable. On macOS/Linux, use `python3.12 -m venv .venv`, `.venv/bin/python` in the later commands, and `export PYTHONPATH=src`.

The download script retrieves the [IBM Telco CSV](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) and the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail), then verifies their SHA-256 checksums. If automated download is blocked, place `Telco-Customer-Churn.csv` and `Online Retail.xlsx` in `data/raw/` manually. The raw files are excluded from Git. The training command writes detailed local artifacts to `artifacts/` and copies only deployment assets to `app_assets/`. The small downloadable scoring input is three rows from IBM's fictional sample, without ID or target.

The app and tests need no credentials or environment variables. The training scripts use `PYTHONPATH=src` and read `DATA_DIR` from the shell if set. The default is `data/raw/`. The included model uses joblib. Load only artifacts you trust.

The repository includes a GitHub Actions test workflow. Its result is pending publication, so local test results are the evidence reported here.

## What is implemented

### Churn

- Validates the 19 predictors, converts `TotalCharges` to numeric, and fills its blank value only for zero-tenure customers.
- Excludes customer ID and target from the feature pipeline. Numeric scaling and category encoding are fit within training pipelines.
- Splits 20% as a stratified held-out test set. The remaining data is split into train and validation sets. Compares dummy, logistic regression, random forest, and XGBoost on validation PR-AUC. Selects an F1 threshold on validation data; refits the selected model on all development data; evaluates once on test data.
- Supports batch CSV scoring, risk groups, and per-row SHAP contributions. SHAP explains predictions, not causes.

| Held-out metric | Measured value |
| --- | ---: |
| Test rows | 1,409 |
| Selected model | XGBoost |
| Validation-chosen threshold | 0.30 |
| Precision | 0.538 |
| Recall | 0.773 |
| F1 | 0.634 |
| ROC-AUC | 0.845 |
| PR-AUC (average precision) | 0.664 |
| Brier score | 0.135 vs 0.195 for the constant development rate |

Validation average precision was 0.265 for the prior, 0.643 for Logistic Regression, 0.630 for Random Forest and 0.647 for XGBoost. The narrow lead over Logistic Regression could vary across splits. This comparison does not establish a general advantage for boosting.

At this threshold, the test confusion matrix is TN 787, FP 248, FN 85, TP 289. Lowering the threshold favors recall and increases false positives; the app shows other illustrative thresholds. These numbers are specific to the IBM sample and the fixed split, not estimates of production performance.

### Retail segmentation

- Excludes rows with unknown customer IDs, cancellation invoices, invalid timestamps, and nonpositive quantities or prices. This yields 397,884 purchase rows from 541,909 source rows.
- Builds customer RFM using a **2011-12-10** reference date: days since last purchase, distinct invoice count, and observed positive-purchase revenue. Caps RFM at each feature's 99th percentile, applies `log1p`, and standardizes.
- Compares K-Means `k=2..6` using a seeded silhouette sample, then checks two-seed label agreement with adjusted Rand index (ARI). The best sampled silhouette is **0.435 at k=2**. ARI is **0.999**. This is initialization stability, not stability across new customer samples.
- Profiles 4,338 customers in original units. The two groups suggest different experiments. Test a second-order reminder for occasional buyers and a replenishment reminder for frequent buyers, with separate randomized controls.
- Computes monthly repeat-purchase cohorts. Unobserved future cohort months remain blank, not zero.

These groups are useful descriptions of this store's historical behavior; the silhouette score does not prove that targeting them creates value. The [UCI data dictionary](https://archive.ics.uci.edu/dataset/352/online+retail) specifies sterling. Derived profiles and cohorts use Daqing Chen’s [Online Retail (2015)](https://doi.org/10.24432/C5BW33), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## App and deployment

The app has overview, churn evaluation, churn scoring, RFM segments, retention opportunities, and limitations pages. The churn evaluation includes held-out ROC and precision–recall curves. The retention page groups fictional telco customers by predicted risk and monthly-charge band using a development-set cutoff. It is a descriptive outreach view, not a campaign ROI estimate. Training does not run in the UI. Uploaded scoring files stay in the current session; the app does not persist them.

For [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud), use repository `jayant13042004/customer-intelligence`, branch `main`, and entrypoint `streamlit_app.py`. `requirements.txt` supplies the dependencies. No database, paid API, or secret is needed. Select Python 3.12 under Advanced settings. Verify the six pages and run the sample explanation before sharing the URL. Community Cloud resource limits can change; keeping raw data and training outside the app reduces its footprint.

## Limitations and next experiments

- The telco sample is fictional and cross-sectional. Its outcome window and feature availability at decision time are not documented well enough for a production guarantee. A real deployment would need a time-based validation design, monitoring, and probability calibration assessment.
- The retail data includes wholesalers and has missing IDs. Excluded returns are not netted against original sales, so monetary values mean gross positive purchases under our cleaning rule.
- The final source month is partial. Cohort comparisons near the end need care.
- There is no defensible cross-dataset high-risk/high-value customer view. Monthly charges can be used only as a simple telco revenue proxy, not CLV.
- Outreach recommendations are hypotheses. Measure campaign lift with a randomized holdout before claiming a churn reduction.
- A future CLV study should define an observation window, a future spend horizon, and a time-based test before modeling.

## Interview walkthrough

1. **Problem:** Use two distinct datasets to show customer analytics skills without forcing an invalid join.
2. **Churn:** Explain why PR-AUC matters with a 26.5% positive class, how train/validation/test prevent selection leakage, and why threshold choice changes the false-positive/false-negative balance.
3. **Segmentation:** Define RFM and its reference date. Explain log transform, outlier caps, scaling, silhouette, ARI, and why the resulting two labels come from medians.
4. **Explanations:** SHAP attributes a prediction to model inputs relative to a background sample; it does not prove an intervention changes an outcome.
5. **Deployment:** Train offline, save versioned artifacts, and serve them through Streamlit. Discuss how you would add time-based validation and monitoring with real production data.

For a two-minute demo, open Retention opportunities and compare the 10% and 20% budgets. Open Churn evaluation to show the cost of a lower threshold. On Churn scoring enable the fictional sample and explain the first row. Finish with the retail profiles and the limits of a single year of transaction history.
