"""OpenCV preprocessing: from a raw temperature map to the 3-channel tensor fed to the CNN.

1. Denoise      : bilateral filter (removes sensor noise, keeps the edges of the anomalies)
2. Segment skin : Otsu threshold + morphological opening/closing + largest connected component
3. Normalize    : temperature relative to the median skin temperature (delta-T map), clipped to
                  +/- 5 °C. The absolute temperature depends on the room and the person; the
                  *difference* to the rest of the skin is what reveals an abnormal pattern.
4. Asymmetry    : delta-T minus its left/right mirror, centred on the skin region. Clinicians
                  compare both sides of the body; this channel gives the CNN that comparison.
5. Resize       : fixed input size.

Output channels: [delta-T, skin mask, asymmetry], float32, values in [-1, 1].
"""

import cv2
import numpy as np

CLIP_C = 5.0


def denoise(temp: np.ndarray) -> np.ndarray:
    return cv2.bilateralFilter(temp.astype(np.float32), d=5, sigmaColor=0.5, sigmaSpace=3)


def segment_skin(temp: np.ndarray) -> np.ndarray:
    """Binary mask (uint8 0/1) of the skin region: the largest warm connected area."""
    img8 = cv2.normalize(temp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(img8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8)


def delta_t(temp: np.ndarray, mask: np.ndarray) -> np.ndarray:
    skin = temp[mask > 0]
    ref = float(np.median(skin)) if skin.size else float(np.median(temp))
    return np.clip((temp - ref) * mask, -CLIP_C, CLIP_C)


def asymmetry(dt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """delta-T minus its mirror around the vertical axis through the centre of the skin region."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros_like(dt)
    shift = int(round(dt.shape[1] / 2 - xs.mean()))
    m = np.float32([[1, 0, shift], [0, 1, 0]])
    centred = cv2.warpAffine(dt, m, (dt.shape[1], dt.shape[0]))
    centred_mask = cv2.warpAffine(mask.astype(np.float32), m, (dt.shape[1], dt.shape[0]))
    both = centred_mask * cv2.flip(centred_mask, 1)
    diff = (centred - cv2.flip(centred, 1)) * both
    back = np.float32([[1, 0, -shift], [0, 1, 0]])
    return cv2.warpAffine(diff, back, (dt.shape[1], dt.shape[0]))


def preprocess(temp: np.ndarray, size: int = 128) -> np.ndarray:
    """Raw temperature map (°C) -> float32 array of shape (3, size, size)."""
    temp = denoise(temp)
    mask = segment_skin(temp)
    dt = delta_t(temp, mask)
    asym = np.clip(asymmetry(dt, mask), -CLIP_C, CLIP_C)
    channels = [dt / CLIP_C, mask.astype(np.float32), asym / CLIP_C]
    resized = [cv2.resize(c.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) for c in channels]
    return np.stack(resized).astype(np.float32)
