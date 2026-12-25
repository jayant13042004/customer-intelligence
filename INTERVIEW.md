# Interview walkthrough and rebuild notes

## One-minute explanation

I built a customer analytics project with two independent studies. IBM's fictional telco data supports a churn classifier. UCI's historical online retail transactions support customer RFM segments and purchase cohorts. I kept them separate because they have no shared customer identity. I trained the models offline and shipped a Streamlit app that reads compact, reproducible artifacts. The emphasis is on validation design, useful metrics and honest limits.

## Churn study

**What is the target?** The `Churn` Yes/No field in the IBM sample. It is a classification target. The exact prediction time and future outcome horizon are unclear in the source, so I would require a documented snapshot and time based test before using it for live decisions.

**What is leakage here?** A customer identifier, target label or information observed only after the decision time must not be used as a predictor. `customerID` and `Churn` are excluded. Numeric scaling and category encoding are fit within the training pipeline. The test set stays untouched while models and the threshold are selected. `TotalCharges` is retained with a caveat because its availability at the real decision time cannot be established from this sample.

**How did I compare models?** I used a stratified 60% train, 20% validation and 20% test split. The dummy prior, Logistic Regression, Random Forest and XGBoost were compared on validation average precision. XGBoost scored 0.647 and Logistic Regression 0.643. This lead is small. The test set was used once after model and threshold selection. XGBoost achieved 0.664 average precision and 0.845 ROC-AUC. The positive class rate is 26.5%, which makes plain accuracy a poor main metric. A dummy model has about 0.265 average precision.

**Why choose a threshold below 0.50?** The validation F1 rule selected 0.30. On test, it detected 289 of 374 churners with 248 false alarms. That gives 0.773 recall and 0.538 precision. At 0.50, precision rises to 0.662 and recall falls to 0.524. The preferred threshold depends on contact capacity and the costs of missed churn and unnecessary contact. These business costs are unavailable, so the threshold is a statistical example.

**What does the contact budget show?** Ranking by predicted probability, the first 141 of 1,409 test customers contain 108 actual churners. Precision is 76.6%, recall is 28.9% and lift over the sample churn rate is 2.89. A 10% budget misses 71.1% of churners. This is retrospective targeting evidence. It says nothing about whether an offer prevents churn.

**What does SHAP mean?** For one prediction, the app estimates how original features move the model score away from a 30-row training background. Contributions sum back to the prediction. The values describe this model. They do not identify causal drivers.

## Retail study

**What is RFM?** Recency is calendar days from the last purchase to December 10, 2011. Frequency is distinct positive-purchase invoices. Monetary value is gross positive purchase amount in sterling. Cancellations, missing customer IDs, invalid timestamps and nonpositive quantity or price were excluded. Returns were not reconciled with original sales.

**Why log and scale?** Frequency and spend have long tails. I capped each feature at its 99th percentile and used `log1p` to reduce the leverage of extreme shoppers. Standardization puts recency, frequency and spend on comparable scales before K-Means uses Euclidean distances. This choice may hide genuine very high value customers, so I report raw-unit profiles too.

**Why two clusters?** The largest sampled silhouette among k=2 to 6 is 0.435 at k=2. The two clusters have 2,655 and 1,683 customers. Their median recency is 97 and 17 days. Their median invoice count is 1 and 6. The adjusted Rand index across two random seeds is 0.999. That checks initialization agreement, not stability under new customer samples or business benefit. The descriptive names come from the profiles.

**What are cohorts?** Customers are grouped by first purchase month. Each later cell is the share who bought again in that month. Future months beyond the end of the data are blank. A zero means no repeat purchase during a month that was observed. The final calendar month is partial, so its rate is a lower observation opportunity.

## Deployment and production discussion

Training writes a scikit-learn pipeline, metrics, curves and aggregate retail profiles. The app loads these files and supports upload scoring. It does not retrain during a page visit. For a real deployment, I would require input schema contracts, a dated model registry, monitoring for feature drift and score quality, calibration checks, scheduled retraining and an experiment to measure intervention lift. A real time split is essential once dated telco snapshots are available.

The two datasets cannot produce a joint customer risk/value view. CLV is deferred because a future spend target and test horizon must be defined before claiming a value forecast. No production or campaign effect is claimed.

## Recreate the project

1. Obtain the two source files and record the exact source, license and checksum.
2. Audit column types, missing values, cancellations, identifiers and possible leakage.
3. Keep training, validation and test boundaries in code. Compare a dummy baseline and an interpretable model before more complex candidates.
4. Define the threshold selection rule using validation data. Report the held-out confusion matrix and a contact budget example.
5. Define the RFM reference date and cleaning rules before examining cluster labels. Log, cap and scale with stated reasons. Compare cluster counts and explain the selected profiles.
6. Export compact app assets, test both modules independently, and demonstrate the limits in the app.

The exact commands, dataset checksums and verification steps are in [PROGRESS.md](PROGRESS.md). The implemented architecture is in [README.md](README.md).
