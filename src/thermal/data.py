"""Dataset, stratified split and augmentations."""

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from thermal.preprocessing import preprocess
from thermal.synth import CLASSES, from_png16


def read_labels(data_dir: Path) -> list[dict]:
    with open(data_dir / "labels.csv", newline="") as f:
        return list(csv.DictReader(f))


def split(rows: list[dict], seed: int = 42) -> tuple[list[dict], list[dict], list[dict]]:
    """70 / 15 / 15, stratified on the label so every split has the same class balance."""
    labels = [r["label"] for r in rows]
    train, rest = train_test_split(rows, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=[r["label"] for r in rest], random_state=seed)
    return train, val, test


def load_temperature(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype == np.uint16:
        return from_png16(img)
    raise ValueError(f"{path.name}: expected a 16-bit radiometric PNG (centi-degrees Celsius)")


def augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Label-preserving augmentations. A horizontal flip keeps every class (an asymmetric
    pattern stays asymmetric), small rotations mimic the position of the limb, and the
    noise mimics another camera."""
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
    if rng.random() < 0.5:
        x = x[:, ::-1, :]
    angle = rng.uniform(-15, 15)
    m = cv2.getRotationMatrix2D((x.shape[2] / 2, x.shape[1] / 2), angle, 1.0)
    x = np.stack([cv2.warpAffine(c, m, (x.shape[2], x.shape[1])) for c in x])
    x[0] += rng.normal(0, 0.01, x[0].shape).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


class ThermalDataset(Dataset):
    def __init__(self, data_dir: Path, rows: list[dict], size: int = 128, train: bool = False, seed: int = 0):
        self.rows = rows
        self.train = train
        self.rng = np.random.default_rng(seed)
        # Preprocessing is deterministic: do it once and cache it (fast epochs on CPU)
        self.x = [preprocess(load_temperature(data_dir / "images" / r["file"]), size) for r in rows]
        self.y = [CLASSES.index(r["label"]) for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        x = augment(self.x[i].copy(), self.rng) if self.train else self.x[i]
        return torch.from_numpy(x), self.y[i]
