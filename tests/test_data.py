import numpy as np
import pandas as pd

from churn_mlops.config import SAMPLE_DATA_DIR
from churn_mlops.data import load_data, split_data


def test_load_data():
    df = load_data(SAMPLE_DATA_DIR)
    assert isinstance(df, pd.DataFrame) == True
    assert df["TotalCharges"].dtype == "float64"
    assert df["Churn"].unique().tolist() == [0, 1]
    print("load_data() - OK")

def test_split_data():
    df = load_data(SAMPLE_DATA_DIR)
    _, _, y_train, y_test = split_data(df)
    orig_dist = np.bincount(df["Churn"].astype(int)) / len(df)
    train_dist = np.bincount(y_train) / len(y_train)
    test_dist = np.bincount(y_test) / len(y_test)

    assert np.allclose(orig_dist, train_dist, atol=0.02)
    assert np.allclose(orig_dist, test_dist, atol=0.02)
    print("split_data() - OK")
