from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from thermal.synth import make_thermogram, to_png16

MODEL = Path(__file__).resolve().parents[1] / "runs" / "local" / "model.pt"


@pytest.mark.skipif(not MODEL.exists(), reason="trained model not available")
def test_predict_returns_class_probabilities_and_heatmap(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(MODEL))
    from api.main import app

    temp, _ = make_thermogram("asymmetric", np.random.default_rng(123))
    png = cv2.imencode(".png", to_png16(temp))[1].tobytes()
    body = TestClient(app).post("/predict", files={"file": ("t.png", png, "image/png")}).json()
    assert body["prediction"] in body["probabilities"]
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["gradcam_png_base64"]


def test_predict_rejects_non_radiometric_images():
    from api.main import app

    png8 = cv2.imencode(".png", np.zeros((32, 32), np.uint8))[1].tobytes()
    assert TestClient(app).post("/predict", files={"file": ("x.png", png8, "image/png")}).status_code == 415
