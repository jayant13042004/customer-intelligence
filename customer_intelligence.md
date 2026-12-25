# Project DS-3 — Customer Intelligence: Churn, Segmentation & CLV

## Global implementation rules

These rules apply to every project.

### 1. Complexity and code quality
- Build this at a strong fresher / junior-engineer level: professional, understandable, maintainable and explainable.
- Do not over-engineer. Avoid unnecessary microservices, event buses, Kubernetes, elaborate abstractions, excessive design patterns or infrastructure that does not solve a real requirement.
- Prefer a modular monolith unless the specification gives a concrete reason otherwise.
- Use clear names, small functions, type hints where useful, sensible comments and straightforward control flow.
- Do not generate huge files. Separate API routes, business logic, data access, schemas and configuration when that improves clarity.
- Do not hide complexity behind magic frameworks. I must be able to explain the important code and architecture in an interview.
- Do not claim metrics, performance improvements, user counts, business impact or model results that have not actually been measured.
- Never silently fabricate data, sources, labels, evaluation results or credentials.

### 2. Work process: approval before implementation
**Phase 0 is mandatory. Do not start implementation immediately.**
1. Inspect the existing folder/repository and identify existing code, data, configuration and constraints.
2. Read this complete specification.
3. Produce a concise implementation plan covering architecture, components, data sources, schema, milestones, dependencies, risks and deployment.
4. Identify any proposed changes to this specification. Explain why each change is beneficial, its trade-offs, and whether it is essential or optional.
5. Identify any unavailable APIs, paid services, data access limitations or deployment costs.
6. Ask me to approve the plan and any proposed deviations.
7. Do not modify project files or start implementation until I approve. Read-only inspection is allowed.

If the specification is ambiguous, ask only the most important clarification questions. Do not invent major requirements.

### 3. Implementation workflow after approval
- Implement in small, reviewable phases.
- After each phase, run relevant tests and fix failures before proceeding.
- Maintain `README.md`, `PROGRESS.md`, `DECISIONS.md` and `.env.example`.
- Keep `PROGRESS.md` updated with completed work, commands run, test results, known issues and next steps.
- Do not mark a feature complete unless it works.
- Ask before introducing a paid service, paid API, unexpected cloud resource or material scope change.
- Use free/local alternatives where practical. Keep provider/API integrations replaceable.
- Never commit secrets, API keys, personal data or large raw datasets.
- Provide exact commands for Windows PowerShell as well as generic commands where useful.

### 4. Testing and reliability
- Add tests for important business logic and API behaviour.
- Validate inputs and outputs.
- Handle missing data, invalid inputs, timeouts, provider errors and empty results.
- Use deterministic seeds where applicable.
- Include a small sample dataset or sample inputs so the project can be tested without downloading a huge dataset.
- Add linting/formatting only when it improves maintainability; do not turn setup into a tooling project.

### 5. GitHub and portfolio quality
Every repository must include:
- A clear, truthful README with problem, solution, features, architecture, setup, screenshots, limitations and results.
- Architecture diagram (Mermaid is acceptable).
- `.gitignore` and `.env.example`.
- Reproducible setup and run instructions.
- Tests and instructions to run them.
- Dataset/API attribution and acquisition instructions.
- Screenshots or a short demo plan.
- Honest evaluation results, including weaknesses.
- A clear explanation of what is implemented versus planned.

Do not create fake badges, fake CI status, fake user testimonials or fake benchmark numbers.

### 6. Frontend
- Build a clean, responsive, usable interface. It does not need to be visually extravagant.
- Prioritize readable typography, clear navigation, loading states, empty states, useful error messages and sensible forms.
- Use Streamlit for analytical projects unless the specification explicitly requires a separate frontend.
- For AI flagship applications, use a simple React frontend if it is justified and can be kept maintainable. Otherwise propose a simpler option before changing the stack.
- Do not spend disproportionate time on animation or decorative UI.

### 7. Final handoff
At completion, provide:
- What works and how to run it.
- Exact test commands and actual results.
- Environment variables required.
- Deployment instructions and what has/hasn't been deployed.
- Known limitations and next improvements.
- A short interview explanation: problem, architecture, key decisions, trade-offs, evaluation and what I personally need to understand.

**Portfolio track:** Data Science
**Priority:** Strong supporting project
**Target:** Demonstrate customer analytics, classification, clustering and business interpretation.

## 1. Product brief
Build a customer intelligence application that identifies churn risk, segments customers and estimates customer value where the dataset supports it. Present retention opportunities without claiming that prediction alone proves an intervention will work.

## 2. Data strategy
Use datasets with distinct, documented purposes:
- IBM Telco Customer Churn for churn classification.
- UCI Online Retail or another suitable transaction dataset for RFM segmentation.
Do not join these unrelated datasets. Present separate modules in one application, clearly explaining their different source populations and limitations.
Only estimate CLV when the chosen transaction data supports a defensible definition and observation window. Otherwise omit CLV rather than inventing it.

## 3. Modules
### Churn prediction
- Data cleaning and EDA.
- Leakage review.
- Train/test split.
- Baseline Logistic Regression.
- Random Forest and XGBoost/LightGBM comparison.
- Churn probability and risk groups.
- SHAP explanation.
- CSV batch scoring.

### Customer segmentation
- Transaction cleaning.
- RFM feature construction with a documented reference date.
- Scaling and outlier handling.
- K-Means with justified cluster selection.
- Segment profiles and business-readable labels.
- Silhouette score plus qualitative interpretability.

### Business insights
- Churn distribution by customer attributes.
- High-risk / high-value segment exploration where supported.
- Retention prioritization framework using explicit assumptions.
- Cohort/retention analysis where transaction timestamps permit it.

## 4. Evaluation
Churn:
- Precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix and threshold analysis.
Segmentation:
- Silhouette score, cluster stability if feasible, cluster profiles and business interpretability.
CLV, if implemented:
- Define prediction target and horizon; use MAE/RMSE and avoid future-data leakage.
Do not claim a retention campaign causes reduced churn without randomized or credible causal evidence.

## 5. Stack
- Python, Pandas, NumPy.
- Scikit-learn, XGBoost / LightGBM.
- SHAP.
- Plotly.
- Streamlit.
- PostgreSQL only if persistence is genuinely useful.
- Pytest.
- Streamlit Community Cloud or Render.
- Docker optional.

## 6. App pages
- Customer overview.
- Churn prediction and explanations.
- RFM segmentation.
- Segment profiles.
- Retention opportunity analysis.
- Data and model limitations.

## 7. Acceptance criteria
- Churn and segmentation modules work independently.
- No invalid join between unrelated datasets.
- Evaluation is reproducible.
- Cluster labels are supported by profiles.
- Business recommendations state assumptions.
- README explains the datasets and actual results.

## 8. Interview deliverables

Explain RFM, clustering choices, scaling, cluster interpretation, churn metrics, class imbalance, SHAP and the distinction between prediction and causal intervention.
