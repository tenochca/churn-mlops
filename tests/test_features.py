import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churn_mlops.config import SAMPLE_DATA_DIR
from churn_mlops.data import load_data, split_data
from churn_mlops.features import build_pipeline, build_preprocessor


@pytest.fixture(scope="module")
def fit_pipeline():
    df = load_data(SAMPLE_DATA_DIR)
    X_train, _, y_train, _ = split_data(df)
    pipeline = build_pipeline(build_preprocessor(), LogisticRegression(max_iter=1000))
    pipeline.fit(X_train, y_train)
    return pipeline, X_train

def test_pipeline_predicts_probabilities(fit_pipeline):
    pipeline, X = fit_pipeline
    probs = pipeline.predict_proba(X)[:, 1]
    assert len(probs) == len(X)
    assert ((probs >= 0) & (probs <=1)).all()

def handles_total_missing_charges(fit_pipeline):
    pipeline, X = fit_pipeline
    row = X.head(1).copy()
    row["TotalCharges"] = float("nan")
    assert pipeline.predict_proba(row).shape == (1, 2)

def test_processor_output_has_no_nans(fit_pipeline):
    pipeline, X = fit_pipeline
    out = pipeline.named_steps["preprocessor"].transform(X)
    assert not pd.isna(out.toarray() if hasattr(out, "toarray") else out).any()
