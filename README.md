---
title: Churn Predictor
emoji: 📉
sdk: docker
app_port: 7860
pinned: false
---

[![CI](https://github.com/tenochca/churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/tenochca/churn-mlops/actions/workflows/ci.yml)

# Churn MLOps

An end-to-end MLOps project that takes a customer churn model from training to a containerized, tested prediction API. The model is intentionally simple; the focus is the workflow around it: reproducible environments, experiment tracking, a model registry, CI with a model-quality gate, and serving.

<img width="1910" height="986" alt="chrurn_ui" src="https://github.com/user-attachments/assets/9362503f-4bb3-4018-9d2b-1bd2698e12bc" />
<img width="1915" height="955" alt="churn_ui2" src="https://github.com/user-attachments/assets/1cfb5866-8b44-415c-aadb-1e6016cdc34d" />

## What it does

- Trains and compares a random forest and a logistic regression on the Telco Customer Churn dataset
- Uses a single scikit-learn `Pipeline` (imputation, scaling, encoding, and model), so training and serving apply identical transformations
- Tracks parameters, metrics, and model artifacts with MLflow
- Registers every trained model and promotes the best one (by PR-AUC) to a `best` alias
- Serves predictions with FastAPI, with Pydantic validation that rejects values the model never saw in training
- Packages the API and the exported best model in a Docker image
- Runs linting (ruff) and tests (pytest) on every push with GitHub Actions
- Blocks changes that push model quality below set thresholds (PR-AUC, ROC-AUC, recall)
- Builds the Docker image in CI and smoke-tests the running container
- Manages dependencies and the Python version with uv and a committed lockfile

## Architecture

```
Raw CSV -> clean/split -> sklearn Pipeline -> train.py -> MLflow tracking + registry
                                                                  |
                                                    registry.py promotes "best"
                                                                  |
                                      scripts/export_model.py -> models/churn_model
                                                                  |
                                       Docker image -> predict.py -> FastAPI /predict

GitHub Actions: lint + tests -> model quality gate -> train, export, build image, smoke test
```

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and, for the container, Docker.

```bash
git clone https://github.com/tenochca/churn-mlops.git
cd churn-mlops
uv sync
```

The [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) lives at `data/raw/Telco-Customer-Churn.csv`.

### Train, promote, and serve locally

```bash
# Train models and register them in MLflow
uv run python -m churn_mlops.train

# Promote the best model (by PR-AUC) to the "best" alias
uv run python -m churn_mlops.registry

# Start the API
uv run uvicorn churn_mlops.api:app --reload

# Browse experiments and models
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

API docs are at http://localhost:8000/docs.

### Run the full stack (API + UI)

```bash
uv run python scripts/export_model.py
docker compose up --build
```

UI at http://localhost:7860, API docs at http://localhost:8000/docs.
### Tests, lint, and the quality gate

```bash
uv run pytest -v
uv run ruff check .
uv run python scripts/check_model.py   # exits non-zero if metrics fall below thresholds
```

### Example request

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 151.65
}'
```

`TotalCharges` may be `null` (new customers with tenure 0 have no billed total yet). The pipeline imputes it as 0.

The decision threshold defaults to 0.5 and can be changed per request: `/predict?threshold=0.4`.

## Results

Evaluated on a stratified 20% hold-out set. Churn is imbalanced (~26%), so ROC-AUC and PR-AUC are the primary metrics rather than accuracy.

| Model | ROC-AUC | PR-AUC | Recall | Precision |
|-------|---------|--------|--------|-----------|
| Random forest | 0.841 | 0.631 | 0.794 | 0.525 |
| Logistic regression | 0.833 | 0.620 | 0.791 | 0.496 |

## CI/CD

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs three jobs in order, and a failure at any stage stops the rest:

1. **test**: installs from the lockfile (`uv sync --frozen`), runs `ruff`, then `pytest`
2. **model-gate**: trains a model and fails the build if PR-AUC, ROC-AUC, or recall drop below the thresholds in `scripts/check_model.py`
3. **docker**: trains, promotes, and exports a fresh model, builds the image, starts the container, and checks `/health`

## Project structure

```
src/churn_mlops/
├── config.py     # paths and settings, resolved from the project root
├── data.py       # loading, cleaning, train/test split
├── features.py   # preprocessing and pipeline construction
├── train.py      # training, evaluation, MLflow logging and registration
├── registry.py   # promotes the best model to the "best" alias
├── predict.py    # loads the best model and runs inference
└── api.py        # FastAPI app and Pydantic request schema
scripts/
├── export_model.py   # exports the best model for the Docker image
└── check_model.py    # model-quality gate used by CI
tests/
├── conftest.py       # trains a tiny model on fixture data for API tests
├── fixtures/         # small sample of the dataset
├── test_data.py
├── test_features.py
└── test_api.py
.github/workflows/ci.yml
Dockerfile
notebooks/            # exploratory data analysis only
```

## Design decisions

- **Whole pipeline is the artifact.** The registered model includes preprocessing, so the API only needs raw input columns.
- **Strict input validation.** Categorical fields use `Literal` types, because the one-hot encoder would otherwise silently turn a typo into an all-zeros row.
- **Alias-based promotion.** The registry's `best` alias marks the model to serve (`models:/churn-model@best`), so deploying a new model means moving an alias, not changing code.
- **Exported model for the container.** The Docker image bundles a plain model folder and loads it through `CHURN_MODEL_URI`, so serving never depends on the training database.
- **Self-contained tests.** API tests train a tiny pipeline on fixture data and point the app at it, so they never depend on the local registry or the best model and run the same in CI.
- **Missing values handled in the pipeline.** Numeric features are imputed before scaling inside a sub-pipeline, which an API test covers (a
