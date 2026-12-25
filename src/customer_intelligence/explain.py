"""Permutation SHAP on whole inputs so each service has one valid category."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .churn import CATEGORICAL, FEATURES, SEED, clean_telco


def explain_customer(model: Pipeline, row: pd.DataFrame, background: pd.DataFrame):
    import shap

    # SHAP's tabular masker needs numbers. Decode every categorical value
    # before scoring so the pipeline always receives the original schema.
    fitted = model.named_steps["preprocess"].named_transformers_["categorical"]
    encoder = OrdinalEncoder(categories=fitted.categories_).fit(background[CATEGORICAL])

    def encode(frame):
        data = frame[FEATURES].copy()
        data[CATEGORICAL] = encoder.transform(data[CATEGORICAL])
        return data.to_numpy(dtype=float)

    def predict(values):
        data = pd.DataFrame(values, columns=pd.Index(FEATURES))
        data[CATEGORICAL] = encoder.inverse_transform(data[CATEGORICAL])
        return model.predict_proba(data)[:, 1]

    clean = clean_telco(row, require_target=False)
    explainer = shap.Explainer(predict, encode(background), algorithm="permutation", seed=SEED)
    result = explainer(encode(clean), max_evals=10 * (2 * len(FEATURES) + 1), silent=True)
    if isinstance(result, list):
        raise ValueError("Expected a single churn probability output.")
    base = float(result.base_values[0])
    effects = result.values[0]
    predicted = model.predict_proba(clean[FEATURES])[0, 1]
    if not np.isclose(base + effects.sum(), predicted, atol=1e-6):
        raise ValueError("Contributions did not reconstruct the prediction.")
    table = pd.DataFrame({"Feature": FEATURES, "Value": clean[FEATURES].iloc[0].astype(str).to_numpy(),
                          "Change (percentage points)": effects * 100})
    return base, table.iloc[np.argsort(-np.abs(effects))]
