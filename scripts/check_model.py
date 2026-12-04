import sys

from sklearn.ensemble import RandomForestClassifier

from churn_mlops.config import RAW_DATA_PATH
from churn_mlops.data import load_data, split_data
from churn_mlops.features import build_pipeline, build_preprocessor
from churn_mlops.train import RANDOM_STATE, evaluate

THRESHOLDS = {"pr_auc": 0.60, "roc_auc": 0.80, "recall": 0.70}


def main() -> int:
    df = load_data(RAW_DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(df, random_state=RANDOM_STATE)

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    pipeline = build_pipeline(build_preprocessor(), clf)
    pipeline.fit(X_train, y_train)
    metrics = evaluate(pipeline, X_test, y_test)

    failed = False
    for name, minimum in THRESHOLDS.items():
        value = metrics[name]
        status = "ok" if value >= minimum else "FAIL"
        print(f"{name}: {value:.3f} (min {minimum}) {status}")
        failed |= value < minimum

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
