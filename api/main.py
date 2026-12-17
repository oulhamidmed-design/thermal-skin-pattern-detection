"""Inference API: upload a 16-bit radiometric PNG, get the class, the probabilities and the
Grad-CAM heatmap (where the model looked).

    MODEL_PATH=runs/local/model.pt uvicorn api.main:app
"""

import base64
import os

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, UploadFile

from thermal.gradcam import grad_cam, load_model
from thermal.preprocessing import preprocess
from thermal.synth import from_png16

app = FastAPI(title="Thermal skin pattern detection", version="1.0.0")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model(os.environ.get("MODEL_PATH", "runs/local/model.pt"))
    return _model


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile, heatmap: bool = True) -> dict:
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint16 or img.ndim != 2:
        raise HTTPException(415, "Expected a single-channel 16-bit PNG in centi-degrees Celsius")
    model, ckpt = get_model()
    x = torch.from_numpy(preprocess(from_png16(img), ckpt["size"]))
    cam, cls, probs = grad_cam(model, x)
    result = {
        "prediction": ckpt["classes"][cls],
        "probabilities": {c: round(float(p), 4) for c, p in zip(ckpt["classes"], probs, strict=True)},
        "abnormal": ckpt["classes"][cls] != "normal",
    }
    if heatmap:
        colored = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        result["gradcam_png_base64"] = base64.b64encode(cv2.imencode(".png", colored)[1]).decode()
    return result
