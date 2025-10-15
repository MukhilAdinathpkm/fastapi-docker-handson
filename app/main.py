from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from joblib import load
import os
import numpy as np

app = FastAPI(title="FastAPI Hands-on 2", version="1.1.0")

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")
_model = None

class PredictIn(BaseModel):
    x: float
    y: float

class PredictOut(BaseModel):
    prediction: float

@app.on_event("startup")
def _load_model():
    global _model
    _model = load(MODEL_PATH)

@app.get("/")
def root():
    return {"message": "Hello from FastAPI + Model 🚀", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None}

@app.post("/predict", response_model=PredictOut)
def predict(inp: PredictIn):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    X = np.array([[inp.x, inp.y]], dtype=float)
    y_hat = float(_model.predict(X)[0])
    return {"prediction": y_hat}
