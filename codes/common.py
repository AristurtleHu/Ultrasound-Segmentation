"""Shared data, metric, and plotting helpers for EE180 Homework 3.

All paths are resolved relative to the repository root (the parent of ``codes``).
Masks are boolean arrays; files are written as 8-bit 0/255 PNGs.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IMAGE_DIR = ROOT / "image"
RESULT_DIR = ROOT / "results"
PRED_DIR = ROOT / "predictions" / "q3_held_out"

STRUCT8 = np.ones((3, 3), dtype=bool)


def load_gray(path: Path | str) -> np.ndarray:
    """Load an image as a float64 grayscale array in [0, 1]."""
    arr = np.asarray(Image.open(ROOT / path))
    if arr.ndim == 3:
        from skimage.color import rgb2gray

        arr = rgb2gray(arr / 255.0)
    else:
        arr = arr.astype(np.float64) / 255.0
    return np.clip(arr, 0.0, 1.0)


def load_mask(path: Path | str) -> np.ndarray:
    """Load a binary mask as a boolean array."""
    return np.asarray(Image.open(ROOT / path)) > 0


def save_mask(mask: np.ndarray, path: Path | str) -> None:
    """Save a boolean mask as an 8-bit PNG with values 0 and 255."""
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.asarray(mask, dtype=bool) * 255).astype(np.uint8)).save(path)


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    """Dice overlap; an empty prediction against a non-empty reference scores 0."""
    pred = np.asarray(pred, dtype=bool)
    ref = np.asarray(ref, dtype=bool)
    denom = pred.sum() + ref.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * (pred & ref).sum() / denom)


def boundary(mask: np.ndarray) -> np.ndarray:
    """Foreground pixels with at least one background 8-neighbour.

    Pixels outside the image count as background, so foreground touching the
    image border is part of the boundary.
    """
    mask = np.asarray(mask, dtype=bool)
    eroded = ndi.binary_erosion(mask, structure=STRUCT8, border_value=0)
    return mask & ~eroded


def boundary_scores(pred: np.ndarray, ref: np.ndarray, tau: float) -> tuple[float, float, float]:
    """Boundary precision, recall, and F1 with an absolute matching tolerance."""
    pb = boundary(pred)
    rb = boundary(ref)
    if rb.sum() == 0:
        return (1.0, 1.0, 1.0) if pb.sum() == 0 else (0.0, 0.0, 0.0)
    if pb.sum() == 0:
        return 0.0, 0.0, 0.0
    d_to_ref = ndi.distance_transform_edt(~rb)
    d_to_pred = ndi.distance_transform_edt(~pb)
    precision = float((d_to_ref[pb] <= tau).sum() / pb.sum())
    recall = float((d_to_pred[rb] <= tau).sum() / rb.sum())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def hd95(pred: np.ndarray, ref: np.ndarray) -> float | None:
    """95th percentile of the combined directed boundary distances in pixels."""
    pb = boundary(pred)
    rb = boundary(ref)
    if pb.sum() == 0 or rb.sum() == 0:
        return None
    d_to_ref = ndi.distance_transform_edt(~rb)[pb]
    d_to_pred = ndi.distance_transform_edt(~pb)[rb]
    return float(np.percentile(np.concatenate([d_to_ref, d_to_pred]), 95))


def nhd95(pred: np.ndarray, ref: np.ndarray) -> float | None:
    """HD95 normalised by the image diagonal and expressed in percent."""
    value = hd95(pred, ref)
    if value is None:
        return None
    h, w = np.shape(ref)
    return float(100.0 * value / np.hypot(h, w))


def component_count(mask: np.ndarray, connectivity: int = 2) -> int:
    """Number of 8-connected (default) or 4-connected components."""
    structure = STRUCT8 if connectivity == 2 else None
    _, n = ndi.label(np.asarray(mask, dtype=bool), structure=structure)
    return int(n)


def components_sorted(mask: np.ndarray) -> list[np.ndarray]:
    """Binary components ordered by decreasing area (8-connectivity)."""
    lab, n = ndi.label(mask, structure=STRUCT8)
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    return [lab == i + 1 for i in order]


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Largest 8-connected component, or an empty mask."""
    comps = components_sorted(mask)
    return comps[0] if comps else np.zeros_like(mask, dtype=bool)


def component_overlapping(mask: np.ndarray, seed: np.ndarray) -> np.ndarray:
    """Connected component of ``mask`` with the largest overlap with ``seed``."""
    lab, n = ndi.label(mask, structure=STRUCT8)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    overlaps = ndi.sum(seed, lab, index=np.arange(1, n + 1))
    if overlaps.max() == 0:
        return largest_component(mask)
    return lab == int(np.argmax(overlaps)) + 1


def write_rows(path: Path | str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    """Write a list of dictionaries to CSV (creating parent directories)."""
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path | str) -> list[dict]:
    """Read a CSV written by :func:`write_rows`, converting numeric fields."""
    with (ROOT / path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        converted = {}
        for key, value in row.items():
            if value is None:
                converted[key] = value
                continue
            try:
                converted[key] = float(value)
            except ValueError:
                converted[key] = value
        out.append(converted)
    return out


def overlay(ax, image: np.ndarray, *masks: np.ndarray, colors=("lime", "red")) -> None:
    """Show a grayscale image and draw mask contours."""
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    for mask, color in zip(masks, colors):
        if np.asarray(mask).any():
            ax.contour(np.asarray(mask, dtype=float), [0.5], colors=color, linewidths=1.0)
    ax.axis("off")


def setup_matplotlib():
    """Use a non-interactive backend and compact, consistent styling."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "font.size": 8.5,
            "image.interpolation": "nearest",
        }
    )
    return plt


def ensure_dirs() -> None:
    """Create the output directories used by all scripts."""
    for path in (IMAGE_DIR, RESULT_DIR, PRED_DIR):
        path.mkdir(parents=True, exist_ok=True)
