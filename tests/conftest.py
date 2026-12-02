from pathlib import Path

import mlflow.sklearn
import pytest
from sklearn.linear_model import LogisticRegression

from churn_mlops.config import SAMPLE_DATA_DIR, SKOPS_TRUSTED_TYPES
from churn_mlops.data import load_data, split_data
from churn_mlops.features import build_pipeline, build_preprocessor


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """Train a tiny pipeline on the fixture CSV and save it to a temp folder."""
    df = load_data(SAMPLE_DATA_DIR)
    X_train, _, y_train, _ = split_data(df)

    pipe = build_pipeline(build_preprocessor(), LogisticRegression(max_iter=1000))
    pipe.fit(X_train, y_train)

    path = tmp_path_factory.mktemp("model") / "churn_model"
    mlflow.sklearn.save_model(pipe, str(path), skops_trusted_types=SKOPS_TRUSTED_TYPES)
    return path


@pytest.fixture(scope="session")
def client(model_dir):
    """A TestClient whose app loads the tiny model instead of the champion."""
    from fastapi.testclient import TestClient

    from churn_mlops import predict as predict_module
    from churn_mlops.api import app

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(predict_module, "MODEL_URI", str(model_dir))
        predict_module.load_model.cache_clear()
        with TestClient(app) as c:  # `with` runs the lifespan, which loads the model
            yield c
    predict_module.load_model.cache_clear()
