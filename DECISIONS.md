# Decisions

## 2026-12-24 — Project shape

- Keep churn and retail segmentation as independent modules. Their populations differ; joining them would create false customer-level claims.
- Use a modular Python project and Streamlit. Training runs offline, and the app reads saved artifacts. This makes deployment smaller and keeps the data science work visible.
- Do not add a database or API until there is a concrete persistence or integration requirement.
- Defer CLV. A future-value target and observation window must be demonstrated before adding one.
- Use fixed random seeds, train-only preprocessing, and a held-out test set. Model selection and score threshold selection must not use the test set.
- Raw datasets and intermediate artifacts stay out of Git. The small, derived deployment assets are tracked so a clone can run the app without downloading the retail workbook.

## Interpretation rules

- IBM Telco is a fictional sample. Its scores do not establish real-world churn performance.
- UCI Online Retail has transaction history, not telco churn labels. No cross-dataset high-risk/high-value customer claim is possible.
- Retention opportunities are prioritization examples under explicit assumptions, not proven intervention effects.

## 2026-12-25 — Interpretation and publication

- Recency counts calendar days, so a purchase at any time on December 9 is one day before the December 10 reference date.
- Keep two retail clusters because the sampled silhouette supports that count. The first profile is called “Longer since last purchase” because an absolute “lapsed” label would require a business inactivity threshold.
- Show top-score contact budgets alongside recall. A 10% budget detects 28.9% of churners on the held-out sample. These numbers are retrospective prioritization evidence, not campaign lift.
- Publish through the user-selected GitHub account `jayant13042004` once repository access and the final publication step are available.
