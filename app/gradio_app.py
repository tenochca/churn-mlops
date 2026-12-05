import json
import os

import gradio as gr
import pandas as pd
import requests

from churn_mlops.schema import Customer

API_URL = os.getenv("API_URL", "http://localhost:8000")
FIELDS = list(Customer.model_fields)
PROPS = Customer.model_json_schema()["properties"]

PRESETS = {
    "High risk": {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 80.0, "TotalCharges": 160.0,
    },
    "Low risk": {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
        "tenure": 60, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
        "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": 55.0, "TotalCharges": 3300.0,
    },
}


def call_api(record: dict, threshold: float) -> dict:
    try:
        r = requests.post(
            f"{API_URL}/predict", params={"threshold": threshold}, json=record, timeout=10
        )
    except requests.ConnectionError:
        raise gr.Error(f"Can't reach the API at {API_URL}. Is it running?")
    if r.status_code == 422:
        problems = "; ".join(
            f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in r.json()["detail"]
        )
        raise gr.Error(f"Invalid input: {problems}")
    r.raise_for_status()
    return r.json()


def predict_one(threshold, *values):
    result = call_api(dict(zip(FIELDS, values)), threshold)
    p = result["churn_probability"]
    verdict = "Likely to churn" if result["churn"] else "Likely to stay"
    return {"Churn": p, "Stay": 1 - p}, f"**{verdict}** (threshold {threshold:.2f})"


def predict_batch(file, threshold):
    if file is None:
        raise gr.Error("Upload a CSV first.")
    df = pd.read_csv(file)
    missing = [c for c in FIELDS if c not in df.columns]
    if missing:
        raise gr.Error(f"CSV is missing columns: {', '.join(missing)}")
    if len(df) > 500:
        raise gr.Error("Please upload at most 500 rows.")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    records = json.loads(df[FIELDS].to_json(orient="records"))  # NaN -> null
    results = [call_api(rec, threshold) for rec in records]
    df["churn_probability"] = [r["churn_probability"] for r in results]
    df["churn"] = [r["churn"] for r in results]
    return df.sort_values("churn_probability", ascending=False)


def make_input(name: str) -> gr.components.Component:
    prop = PROPS[name]
    if "enum" in prop:
        return gr.Dropdown(prop["enum"], value=prop["enum"][0], label=name)
    if name == "tenure":
        return gr.Slider(0, 100, value=12, step=1, label="tenure (months)")
    if name == "TotalCharges":
        return gr.Number(value=None, label="TotalCharges (leave blank for new customers)")
    return gr.Number(value=50.0, label=name, minimum=0)


with gr.Blocks(title="Churn Predictor") as demo:
    gr.Markdown("# Customer churn predictor\nCalls the FastAPI service at the configured `API_URL`.")

    with gr.Tab("Single customer"):
        preset = gr.Dropdown(list(PRESETS), label="Load an example customer", value=None)
        with gr.Row():
            with gr.Column():
                inputs = [make_input(f) for f in FIELDS]
            with gr.Column():
                threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision threshold")
                button = gr.Button("Predict", variant="primary")
                label = gr.Label(label="Probability")
                verdict = gr.Markdown()

        preset.change(lambda p: [PRESETS[p][f] for f in FIELDS] if p else [gr.skip()] * len(FIELDS),
                      preset, inputs)
        button.click(predict_one, [threshold, *inputs], [label, verdict])

    with gr.Tab("Batch (CSV)"):
        gr.Markdown("Upload a CSV with the same columns as the training data (`Churn` and `customerID` are ignored).")
        file = gr.File(file_types=[".csv"], label="CSV file")
        batch_threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision threshold")
        run = gr.Button("Score customers", variant="primary")
        table = gr.Dataframe(label="Results, highest churn risk first")
        run.click(predict_batch, [file, batch_threshold], table)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
