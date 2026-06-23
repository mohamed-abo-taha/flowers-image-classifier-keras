"""FastAPI inference service for the flowers image classifier.

Run training first (writes artifacts/model.keras), then:
    uvicorn src.serve:app --reload
"""
from __future__ import annotations

import io
import json
import os

import numpy as np
import keras
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.keras")
CLASS_PATH = os.environ.get("CLASS_PATH", "artifacts/class_names.json")
IMG_SIZE = 160

app = FastAPI(title="Flowers image classifier")
_model = None
_classes = None


def _load():
    global _model, _classes
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"model not found at {MODEL_PATH}; run training first")
        _model = keras.models.load_model(MODEL_PATH)
        with open(CLASS_PATH) as f:
            _classes = json.load(f)
    return _model, _classes


@app.get("/health")
def health():
    return {"status": "ok", "model_present": os.path.exists(MODEL_PATH)}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    try:
        model, classes = _load()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image")
    x = np.asarray(img, dtype="float32")[None]
    proba = model.predict(x, verbose=0)[0]
    idx = proba.argsort()[::-1][: max(1, top_k)]
    return {
        "predictions": [
            {"label": classes[int(i)], "probability": float(proba[int(i)])} for i in idx
        ]
    }
