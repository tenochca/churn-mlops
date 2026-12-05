from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from churn_mlops.predict import THRESHOLD, load_model, predict
from churn_mlops.schema import Customer


class Prediction(BaseModel):
    churn_probability: float
    churn: bool

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield

app = FastAPI(title="Churn API", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=Prediction)
def predict_churn(customer: Customer, threshold: float = THRESHOLD):
    return predict([customer.model_dump()], threshold=threshold)[0]
