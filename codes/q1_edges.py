"""Question 1: Canny edge detection followed by automatic region construction.

Run from the repository root::

    python codes/q1_edges.py

The nine parameter combinations are evaluated with region Dice and boundary
precision/recall/F1 (tolerance 0.75% of the image diagonal).  The selected
combination is (sigma, t_low, t_high) = (2.0, 0.05, 0.12), which maximises
both Dice and boundary F1.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.filters import gaussian, sobel
from skimage.morphology import closing, disk, remove_small_objects

from common import (
    IMAGE_DIR,
    boundary_scores,
    dice,
    ensure_dirs,
    load_gray,
    load_mask,
    overlay,
    setup_matplotlib,
    write_rows,
)

SIGMAS = (0.6, 1.0, 2.0)
THRESHOLDS = ((0.05, 0.12), (0.10, 0.20), (0.18, 0.32))
CLOSING_RADIUS = 2
MIN_AREA = 100


def region_from_edges(edges: np.ndarray, radius: int = CLOSING_RADIUS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close the edge map and keep the largest region not connected to the border.

    Returns ``(closed_edges, enclosed, region)``.  ``enclosed`` is the raw
    foreground obtained by flood-filling the background from the image border;
    ``region`` additionally removes small objects, keeps the largest component,
    and fills holes.
    """
    closed = closing(edges, disk(radius))
    labels, _ = ndi.label(~closed)
    border_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    border_labels.discard(0)
    enclosed = ~np.isin(labels, list(border_labels))
    cleaned = remove_small_objects(enclosed, max_size=MIN_AREA)
    labels, n = ndi.label(cleaned)
    if n == 0:
        return closed, enclosed, np.zeros_like(edges, dtype=bool)
    sizes = np.bincount(labels.ravel())[1:]
    region = labels == int(np.argmax(sizes)) + 1
    return closed, enclosed, ndi.binary_fill_holes(region)


def main() -> None:
    ensure_dirs()
    plt = setup_matplotlib()

    gray = load_gray("data/q1/seastar.png")
    reference = load_mask("data/q1/seastar_reference.png")
    tau = 0.0075 * np.hypot(*gray.shape)

    rows = []
    edges_by_combo = {}
    regions_by_combo = {}
    for sigma in SIGMAS:
        smoothed = gaussian(gray, sigma=sigma)
        gradient = sobel(smoothed)
        for low, high in THRESHOLDS:
            edges = canny(gray, sigma=sigma, low_threshold=low, high_threshold=high)
            _, _, region = region_from_edges(edges)
            precision, recall, f1 = boundary_scores(region, reference, tau)
            rows.append(
                {
                    "sigma": sigma,
                    "t_low": low,
                    "t_high": high,
                    "dice": round(dice(region, reference), 4),
                    "boundary_precision": round(precision, 4),
                    "boundary_recall": round(recall, 4),
                    "boundary_f1": round(f1, 4),
                    "edge_pixels": int(edges.sum()),
                    "region_pixels": int(region.sum()),
                }
            )
            edges_by_combo[(sigma, low, high)] = (gradient, edges)
            regions_by_combo[(sigma, low, high)] = region
    write_rows("results/q1_metrics.csv", rows)

    # --- Figure: the five requested stages for the central combination. -------
    sigma, low, high = 1.0, 0.10, 0.20
    smoothed = gaussian(gray, sigma=sigma)
    gradient = sobel(smoothed)
    edges = canny(gray, sigma=sigma, low_threshold=low, high_threshold=high)
    closed, enclosed, region = region_from_edges(edges)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8))
    stages = [
        (gray, "grayscale, [0,1]", "gray", 0, 1),
        (smoothed, f"Gaussian smoothing, sigma={sigma}", "gray", 0, 1),
        (gradient, "gradient magnitude", "magma", 0, float(np.percentile(gradient, 99.7))),
        (edges, f"Canny edges ({low}, {high})", "gray", 0, 1),
        (closed, "closed edges + border flood fill", "gray", 0, 1),
        (region, "final sea-star region", "gray", 0, 1),
    ]
    for ax, (image, title, cmap, vmin, vmax) in zip(axes.ravel(), stages):
        ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.axis("off")
    axes[0, 0].contour(reference, [0.5], colors="lime", linewidths=0.9)
    axes[1, 2].contour(reference, [0.5], colors="lime", linewidths=0.9)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q1_stages.png")
    plt.close(fig)

    # --- Figure: all nine edge maps. -----------------------------------------
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.0))
    for ax, sigma in zip(axes, SIGMAS):
        for j, (low, high) in enumerate(THRESHOLDS):
            edges = edges_by_combo[(sigma, low, high)][1]
            ax[j].imshow(edges, cmap="gray", vmin=0, vmax=1)
            ax[j].set_title(f"sigma={sigma}, ({low}, {high})")
            ax[j].axis("off")
    fig.suptitle("Canny edge maps (white = edge)", y=0.995)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q1_edge_maps.png")
    plt.close(fig)

    # --- Figure: all nine final regions overlaid on the image. ---------------
    fig, axes = plt.subplots(3, 3, figsize=(9.6, 9.6))
    for ax, sigma in zip(axes, SIGMAS):
        for j, (low, high) in enumerate(THRESHOLDS):
            region = regions_by_combo[(sigma, low, high)]
            overlay(ax[j], gray, reference, region, colors=("lime", "red"))
            key = next(r for r in rows if r["sigma"] == sigma and r["t_low"] == low and r["t_high"] == high)
            ax[j].set_title(f"sigma={sigma}, ({low}, {high}), Dice={key['dice']:.3f}")
    fig.suptitle("Reference (green) and predicted (red) boundaries", y=0.995)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q1_masks.png")
    plt.close(fig)

    # --- Figure: selected result at full size. -------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 4.8))
    overlay(axes[0], gray, reference, colors=("lime",))
    axes[0].set_title("course reference")
    overlay(axes[1], gray, reference, regions_by_combo[(2.0, 0.05, 0.12)], colors=("lime", "red"))
    axes[1].set_title("selected result, sigma=2.0, (0.05, 0.12)")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q1_selected.png")
    plt.close(fig)

    for row in rows:
        print(
            f"sigma={row['sigma']:.1f} ({row['t_low']:.2f},{row['t_high']:.2f}) "
            f"Dice={row['dice']:.3f} P={row['boundary_precision']:.3f} "
            f"R={row['boundary_recall']:.3f} F1={row['boundary_f1']:.3f}"
        )


if __name__ == "__main__":
    main()
