"""Grad-CAM: which pixels made the CNN choose its class?

For a screening tool, a prediction alone is not enough: the clinician needs to see *where* the
model looked. Grad-CAM weights the feature maps of the last convolution block by the gradient of
the predicted class score, and upsamples the result to the image size.

    python -m thermal.gradcam --model runs/local/model.pt --data-dir data/synthetic --out docs/figures/gradcam.png
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from thermal.data import load_temperature, read_labels, split  # noqa: E402
from thermal.model import ThermalCNN  # noqa: E402
from thermal.preprocessing import preprocess  # noqa: E402
from thermal.synth import CLASSES  # noqa: E402


def grad_cam(model: ThermalCNN, x: torch.Tensor) -> tuple[np.ndarray, int, np.ndarray]:
    """x: (3, H, W). Returns (heatmap in [0, 1] of shape (H, W), predicted class, probabilities)."""
    model.eval()
    store = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    try:
        logits = model(x.unsqueeze(0))
        cls = int(logits.argmax(1))
        model.zero_grad()
        logits[0, cls].backward()
    finally:
        h1.remove()
        h2.remove()
    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * store["act"]).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (x.shape[2], x.shape[1]))
    cam = cam / cam.max() if cam.max() > 0 else cam
    probs = torch.softmax(logits, 1)[0].detach().numpy()
    return cam, cls, probs


def load_model(path: str) -> tuple[ThermalCNN, dict]:
    ckpt = torch.load(path, map_location="cpu")
    model = ThermalCNN(n_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="runs/local/model.pt")
    p.add_argument("--data-dir", default="data/synthetic")
    p.add_argument("--out", default="docs/figures/gradcam.png")
    a = p.parse_args()

    model, ckpt = load_model(a.model)
    _, _, test_rows = split(read_labels(Path(a.data_dir)))  # images the model never saw
    picks = [next(r for r in test_rows if r["label"] == c) for c in CLASSES]
    fig, axes = plt.subplots(2, len(picks), figsize=(3 * len(picks), 6))
    for col, row in enumerate(picks):
        temp = load_temperature(Path(a.data_dir) / "images" / row["file"])
        cam, cls, probs = grad_cam(model, torch.from_numpy(preprocess(temp, ckpt["size"])))
        axes[0, col].imshow(temp, cmap="inferno")
        axes[0, col].set_title(f"réel : {row['label']}")
        if row["box"]:
            x, y, w, h = map(int, row["box"].split())
            axes[0, col].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="cyan", lw=1.5))
        axes[1, col].imshow(temp, cmap="gray")
        axes[1, col].imshow(cv2.resize(cam, temp.shape[::-1]), cmap="jet", alpha=0.45)
        axes[1, col].set_title(f"prédit : {CLASSES[cls]} ({probs[cls]:.0%})")
        for ax in axes[:, col]:
            ax.axis("off")
    fig.suptitle("Thermogrammes (haut, boîte annotée en cyan) et Grad-CAM (bas)")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
