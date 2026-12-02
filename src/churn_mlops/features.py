from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERICAL_FEATURES = ['tenure', "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
"gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
"InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
"TechSupport", "StreamingTV", "StreamingMovies", "Contract",
"PaperlessBilling", "PaymentMethod", "SeniorCitizen",
]

SERVICE_FEATURES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

def standardize_missing(X):
    if isinstance(X, pd.DataFrame):
        return X.astype(object).fillna(np.nan)
    return np.where(pd.isna(X), np.nan, X)

def build_preprocessor() -> ColumnTransformer:
    "Preps the transformers to be used in the pipeline"

    processor = ColumnTransformer([
        ("imputer", SimpleImputer(missing_values=np.nan, strategy="constant", fill_value=0), NUMERICAL_FEATURES),
        ("scaler", StandardScaler(), NUMERICAL_FEATURES),
        ("onehot", OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_FEATURES)
    ])

    return processor

def build_pipeline(processor: ColumnTransformer, classifier: Any) -> Pipeline:
    "Assembles the pipeline with preprocessing and model steps"

    pipeline = Pipeline(steps=[
        ('preprocessor', processor),
        ('classifier', classifier)
    ])

    return pipeline
