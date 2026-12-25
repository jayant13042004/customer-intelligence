# Rebuild journal

This records what was built, why each method was chosen, the commands run, measured results, and what to check when recreating the project.

## Phase 0 — Scope and sources

1. Read `customer_intelligence.md` fully and inspected the folder. It contained only the specification and was not a Git repository.
2. Proposed two independent modules and received approval. The user prioritized a data science portfolio for competitive fresher roles over frontend complexity.
3. Verified [IBM Telco](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d) and [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) as the sources. IBM calls the telco population fictional. UCI supplies transaction timestamps.
4. Deferred CLV and any combined high-risk/high-value customer claim. The datasets have no shared customer identity. CLV would need an observation period, future target window, and time-based evaluation.

## Phase 1 — Environment and data

1. Used Python 3.12 because the default shell Python was 3.14 and the ML stack is easier to reproduce on 3.12. Created `.venv` and installed pinned versions from `requirements.txt`. Raw data, the environment, and intermediate artifacts are ignored by Git.
2. The sandboxed shell initially could not resolve external hosts. With network access for this task, `scripts/download_data.py` downloaded the IBM CSV and UCI ZIP and extracted the workbook into `data/raw/`. The resulting SHA-256 digests were `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` and `43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d`; the download script now checks them.
3. Kept acquisition separate from training so a failed download cannot partially train a model. The script skips existing files and reports failures.

PowerShell commands:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts\download_data.py
```

If `python` is not Python 3.12, use a Python 3.12 executable for the first command. On the original machine it was `C:\Users\Jayant\AppData\Local\Programs\Python\Python312\python.exe`.

## Phase 2 — Churn

1. Audited the IBM schema. `Churn` is the target and `customerID` is excluded. Kept 19 predictors. Converted numeric columns explicitly. Blank `TotalCharges` becomes zero only when `tenure=0`; other invalid numeric values raise an error.
2. Used a stratified 80% development / 20% test split, then split development into train and validation. Preprocessing stays inside scikit-learn pipelines, so the test set cannot influence scaling or encoding.
3. Compared dummy, Logistic Regression, Random Forest, and XGBoost. Selected by validation PR-AUC because churn is the minority class (26.5%). Selected a threshold by validation F1, refit the winner on all development data, then evaluated once on test.
4. Added batch scoring, validated input columns, risk groups, and SHAP. SHAP explains original customer features using a small training background. A live app check showed the base value plus contributions reconstructs the predicted probability. SHAP attributes a model result; it is not causal evidence.
5. Generated held-out ROC and precision–recall curves and an aggregate outreach view grouped by predicted risk and monthly charges. The charge cutoff is the development-set median. This is a monthly revenue proxy, not CLV or campaign ROI.

Measured on 7,043 IBM rows (1,409 test rows): **XGBoost**, threshold **0.30**, precision **0.538**, recall **0.773**, F1 **0.634**, ROC-AUC **0.845**, PR-AUC **0.664**. Confusion matrix: TN **787**, FP **248**, FN **85**, TP **289**. A 10% contact budget selects 141 people including 108 observed churners. This is 76.6% precision, 28.9% recall and 2.89× lift. It does not measure outreach effectiveness.

## Phase 3 — Retail segmentation

1. Excluded missing customer IDs, cancellation invoices, invalid dates, and nonpositive quantity or price. Kept **397,884** of **541,909** rows. Returns are excluded rather than netted, so monetary value means positive-purchase revenue under this rule.
2. Set the RFM reference to the day after the last recorded purchase, **2011-12-10**. Recency is days since last purchase; frequency is distinct invoice count; monetary is observed positive-purchase revenue.
3. Capped each RFM feature at its 99th percentile, applied `log1p` to soften long tails, then standardized so monetary scale would not dominate Euclidean K-Means distance. Compared `k=2..6` by silhouette on a seeded sample; checked two-seed initialization agreement with adjusted Rand index.
4. Selected **k=2** by sampled silhouette (**0.435**); initialization ARI was **0.999**. The **4,338** customers form one group with medians **97 days / 1 invoice / £361.62** and another with **17 days / 6 invoices / £2,053.02**. “Longer since last purchase” and “Frequent high spend” describe these profiles. Two clusters are less granular but are supported better by the selection rule than forced extra labels.
5. Built monthly first-purchase cohorts. Future months beyond the dataset end remain missing; zero means an observed month with no repeat purchase. The final calendar month is partial.

## Phase 4 — App and artifacts

1. Built six Streamlit pages: overview, churn evaluation, batch scoring and explanations, RFM segments, retention opportunities, and limitations. The app loads saved assets instead of retraining or reading the full Excel file during page views.
2. `scripts/train_all.py` writes intermediate files to ignored `artifacts/`, then copies only the model, metrics, curves, profiles, cohorts, and a three-row IBM-derived sample input to `app_assets/`. This permits GitHub and Streamlit deployment without raw datasets or row-level retail customer records.
3. The retention page distinguishes repeat purchasing, churn risk, a revenue proxy, and causal campaign lift. A score alone cannot prove an offer works.

Run locally:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts\train_all.py
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

## Phase 5 — Verification and handoff

- The first nine unit tests passed. They cover telco numeric cleaning, required columns, deterministic threshold behavior, batch scoring, retail exclusions, RFM reference/frequency, and customer-based cohort retention.
- The app overview loaded through Streamlit's headless `AppTest`. A direct SHAP check returned a 45-feature explanation whose contributions reconstructed the predicted probability.
- The first attempt to contact a local server across shell sessions timed out. A second check started the server and sent agent API requests in the same process. All six pages loaded without exceptions. The sample scoring and SHAP explanation also worked.
- The full suite passed **22 tests** in a fresh Python 3.12 environment. Its 52 installed packages passed `uv pip check`. Both official dataset checksums were verified. `ty check` passed for the app, source and scripts. `git diff --cached --check` passed before the commit.
- The first local commit was `647ff1a`, followed by a verification note in `c3a63b1`. The public repository was created under the requested `jayant13042004` account and both commits were pushed to `main` at [github.com/jayant13042004/customer-intelligence](https://github.com/jayant13042004/customer-intelligence).
- Streamlit Community Cloud was already signed in as `jayant13042004`. The deployment form showed repository `jayant13042004/customer-intelligence`, branch `main`, and entrypoint `streamlit_app.py`. Automatic browser approval review rejected the next repository-option click because it said the element was unclear and the branch was unverified. No cloud app was created. Deployment and screenshots remain open.
