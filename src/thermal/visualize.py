"""Figures for the README: one sample per class, and the preprocessing steps.

python -m thermal.visualize --data-dir data/synthetic
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from thermal.data import load_temperature, read_labels  # noqa: E402
from thermal.preprocessing import asymmetry, delta_t, denoise, segment_skin  # noqa: E402
from thermal.synth import CLASSES  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/synthetic")
    p.add_argument("--out", default="docs/figures")
    a = p.parse_args()
    data, out = Path(a.data_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_labels(data)

    fig, axes = plt.subplots(1, len(CLASSES), figsize=(3.2 * len(CLASSES), 3.3))
    for ax, c in zip(axes, CLASSES, strict=True):
        row = next(r for r in rows if r["label"] == c)
        temp = load_temperature(data / "images" / row["file"])
        im = ax.imshow(temp, cmap="inferno")
        if row["box"]:
            x, y, w, h = map(int, row["box"].split())
            ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="cyan", lw=1.5))
        ax.set_title(c)
        ax.axis("off")
    fig.colorbar(im, ax=axes, fraction=0.02, label="°C")
    fig.savefig(out / "samples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    row = next(r for r in rows if r["label"] == "asymmetric")
    temp = denoise(load_temperature(data / "images" / row["file"]))
    mask = segment_skin(temp)
    dt = delta_t(temp, mask)
    steps = [
        ("température (°C)", temp, "inferno"),
        ("masque de peau (Otsu)", mask, "gray"),
        ("ΔT vs médiane de la peau", dt, "coolwarm"),
        ("asymétrie gauche/droite", asymmetry(dt, mask), "coolwarm"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, (title, img, cmap) in zip(axes, steps, strict=True):
        ax.imshow(img, cmap=cmap, **({"vmin": -2.5, "vmax": 2.5} if cmap == "coolwarm" else {}))
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(out / "preprocessing.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"figures saved in {out}")


if __name__ == "__main__":
    main()
