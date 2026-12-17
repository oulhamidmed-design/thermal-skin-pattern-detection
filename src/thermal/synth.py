"""Synthetic thermograms of a skin region, with annotations.

Real clinical thermography datasets are small and access-controlled, so the project ships a
generator that reproduces the physics that matter for the classifier:

* the skin region is warmer than the background (ambient ~22 °C, skin ~30-34 °C);
* skin temperature is not flat: smooth gradient, slightly warmer superficial vessels;
* the camera adds noise (NETD of a typical microbolometer: ~0.05-0.1 °C);

and four classes of thermal patterns:

* ``normal``     : smooth, symmetric pattern;
* ``hotspot``    : localized hyperthermia (+0.8 to +3 °C), e.g. inflammation;
* ``coldspot``   : localized hypothermia (-0.8 to -3 °C), e.g. poor perfusion;
* ``asymmetric`` : one side warmer than the other (+0.6 to +2 °C), a classic clinical warning sign.

Images are saved as 16-bit PNG in centi-degrees Celsius (3250 = 32.50 °C), the same kind of
radiometric data a thermal camera exports. ``labels.csv`` stores the class and, for local
anomalies, the annotated box of the anomaly.

    python -m thermal.synth --out data/synthetic --n-per-class 600
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["normal", "hotspot", "coldspot", "asymmetric"]
SIZE = 128
AMBIENT = 22.0


def _skin_mask(rng: np.random.Generator) -> np.ndarray:
    """Random rounded limb-like region (ellipse with some rotation and a wobbly border)."""
    mask = np.zeros((SIZE, SIZE), np.uint8)
    center = (int(SIZE / 2 + rng.integers(-6, 7)), int(SIZE / 2 + rng.integers(-6, 7)))
    axes = (int(rng.integers(34, 50)), int(rng.integers(46, 60)))
    cv2.ellipse(mask, center, axes, float(rng.uniform(-20, 20)), 0, 360, 1, -1)
    wobble = cv2.GaussianBlur(rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), 6)
    mask = ((mask + 0.25 * wobble) > 0.5).astype(np.uint8)
    return mask


def _gaussian(cx: float, cy: float, sigma: float) -> np.ndarray:
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))


def _vessels(rng: np.random.Generator, mask: np.ndarray) -> np.ndarray:
    """A few thin, slightly warmer curves, like superficial veins."""
    img = np.zeros((SIZE, SIZE), np.float32)
    for _ in range(rng.integers(2, 5)):
        pts = np.cumsum(rng.normal(0, 4, (12, 2)), axis=0) + rng.uniform(30, 98, 2)
        cv2.polylines(img, [pts.astype(np.int32)], False, 1.0, 2)
    return cv2.GaussianBlur(img, (0, 0), 1.5) * mask


def make_thermogram(label: str, rng: np.random.Generator) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Return a temperature map in °C and the anomaly box (x, y, w, h) when there is one."""
    mask = _skin_mask(rng)
    base = rng.uniform(30.0, 34.0)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    angle = rng.uniform(0, 2 * np.pi)
    gradient = rng.uniform(0.3, 1.5) * ((xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle))
    skin = base + gradient + rng.uniform(0.3, 0.8) * _vessels(rng, mask)
    # Benign broad warm/cool areas (muscle activity, clothing contact) exist on healthy skin too:
    # they make the task harder, as on real thermograms.
    for _ in range(rng.integers(0, 3)):
        i = rng.integers(mask.sum())
        cy, cx = np.argwhere(mask)[i]
        skin = skin + rng.uniform(-0.6, 0.6) * _gaussian(cx, cy, rng.uniform(14, 26))

    box = None
    ys, xs = np.nonzero(mask)
    if label in ("hotspot", "coldspot"):
        i = rng.integers(len(xs))
        cx, cy, sigma = xs[i], ys[i], rng.uniform(4, 10)
        delta = rng.uniform(0.8, 3.0) * (1 if label == "hotspot" else -1)
        skin = skin + delta * _gaussian(cx, cy, sigma)
        r = int(2 * sigma)
        box = (int(max(cx - r, 0)), int(max(cy - r, 0)), 2 * r, 2 * r)
    elif label == "asymmetric":
        side = (xx > 0.5) if rng.random() < 0.5 else (xx <= 0.5)
        ramp = cv2.GaussianBlur(side.astype(np.float32), (0, 0), 4)
        skin = skin + rng.uniform(0.6, 2.0) * ramp

    temp = np.where(mask > 0, skin, AMBIENT + rng.normal(0, 0.3))
    temp = cv2.GaussianBlur(temp.astype(np.float32), (0, 0), 0.8)  # optics blur at the border
    temp = temp + rng.normal(0, rng.uniform(0.05, 0.12), temp.shape)  # sensor noise (NETD)
    return temp.astype(np.float32), box


def to_png16(temp_c: np.ndarray) -> np.ndarray:
    return np.clip(temp_c * 100, 0, 65535).astype(np.uint16)


def from_png16(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 100.0


def generate(out: Path, n_per_class: int, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for label in CLASSES:
        for i in range(n_per_class):
            temp, box = make_thermogram(label, rng)
            name = f"{label}_{i:04d}.png"
            cv2.imwrite(str(out / "images" / name), to_png16(temp))
            rows.append({"file": name, "label": label, "box": "" if box is None else " ".join(map(str, box))})
    with open(out / "labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "label", "box"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} thermograms written to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n-per-class", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    generate(Path(a.out), a.n_per_class, a.seed)
