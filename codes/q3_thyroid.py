"""Question 3: traditional thyroid-ultrasound segmentation with fold selection.

Run from the repository root::

    python codes/q3_thyroid.py

Pipeline (all steps are image-only at inference time):
  median speckle suppression -> tissue ROI / black-padding removal -> Gaussian
  smoothing -> multi-Otsu intensity classes inside the ROI -> prior-guided
  class selection -> optional geodesic-active-contour (edge-based) refinement
  -> hole filling and component selection.

Dataset-level priors (normalised gland centroid and area fraction) are fitted
from the 16 training images of each fold.  Sixteen configurations are evaluated
on the four validation images of each fold; one configuration per fold is
selected by ``(failures, mean Dice, median nHD95)``.  The five retained
pipelines are applied to the four held-out images and combined by majority vote
(at least three of five foreground predictions).
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import gaussian, threshold_multiotsu
from skimage.morphology import disk, opening
from skimage.segmentation import inverse_gaussian_gradient
from skimage.segmentation import morphological_geodesic_active_contour as gac

from common import (
    IMAGE_DIR,
    PRED_DIR,
    RESULT_DIR,
    component_overlapping,
    dice,
    ensure_dirs,
    load_gray,
    load_mask,
    nhd95,
    overlay,
    read_rows,
    save_mask,
    setup_matplotlib,
    write_rows,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# Candidate family: (sigma, number of Otsu classes, class-prior weight, GAC).
CANDIDATES = list(itertools.product((1.0, 1.5), (3, 4), (0.1, 0.5), (False, True)))
TISSUE_THRESHOLD = 0.03
MIN_COMPONENT = 100
GAC_SETTINGS = dict(num_iter=20, smoothing=1, balloon=0, threshold="auto")


def tissue_roi(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Remove black padding and return the tissue mask plus its bounding box."""
    roi = ndi.binary_fill_holes(gaussian(gray, 1.5) > TISSUE_THRESHOLD)
    labels, n = ndi.label(roi)
    if n > 1:
        sizes = np.bincount(labels.ravel())[1:]
        roi = labels == int(np.argmax(sizes)) + 1
    ys, xs = np.nonzero(roi)
    bbox = (int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1)
    return roi, bbox


def image_features(image_path: str) -> dict:
    """Image, tissue ROI, and bounding box for an unlabelled image."""
    gray = load_gray(image_path)
    roi, bbox = tissue_roi(gray)
    return {"image": gray, "roi": roi, "bbox": bbox}


def case_features(image_path: str, mask_path: str) -> dict:
    """Normalised centroid and area fraction of a labelled training mask."""
    features = image_features(image_path)
    mask = load_mask(mask_path)
    roi = features["roi"]
    y0, y1, x0, x1 = features["bbox"]
    ys, xs = np.nonzero(mask)
    features.update(
        {
            "centroid": np.array(
                [(ys.mean() - y0) / (y1 - y0), (xs.mean() - x0) / (x1 - x0)]
            ),
            "area": float(mask.sum() / roi.sum()),
            "mask": mask,
        }
    )
    return features


def fit_priors(features: list[dict]) -> dict:
    """Fit dataset-level centroid and area priors from the training images."""
    centroids = np.array([f["centroid"] for f in features])
    areas = np.array([f["area"] for f in features])
    return {
        "centroid": centroids.mean(axis=0),
        "centroid_std": centroids.std(axis=0),
        "area": float(np.exp(np.log(areas).mean())),
        "area_min": float(areas.min()),
        "area_max": float(areas.max()),
        "tissue_intensity_median": float(
            np.median(np.concatenate([f["image"][f["roi"]] for f in features]))
        ),
    }


def _anchor_pixel(roi: np.ndarray, bbox: tuple[int, int, int, int], prior_centroid: np.ndarray) -> tuple[int, int]:
    """Nearest tissue pixel to the prior centroid (in global coordinates)."""
    y0, y1, x0, x1 = bbox
    py = int(np.clip(round(y0 + prior_centroid[0] * (y1 - y0)), 0, roi.shape[0] - 1))
    px = int(np.clip(round(x0 + prior_centroid[1] * (x1 - x0)), 0, roi.shape[1] - 1))
    if roi[py, px]:
        return py, px
    ys, xs = np.nonzero(roi)
    j = int(np.argmin((ys - py) ** 2 + (xs - px) ** 2))
    return int(ys[j]), int(xs[j])


def segment(
    gray: np.ndarray,
    prior: dict,
    sigma: float,
    n_classes: int,
    weight: float,
    refine: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment one image and return ``(mask, seed, class_map)``."""
    roi, bbox = tissue_roi(gray)
    denoised = ndi.median_filter(gray, size=3)
    smoothed = gaussian(denoised, sigma=sigma)
    thresholds = threshold_multiotsu(smoothed[roi], classes=n_classes)
    classes = np.digitize(smoothed, thresholds)

    py, px = _anchor_pixel(roi, bbox, prior["centroid"])
    anchor_class = classes[py, px]

    best = None
    for label in range(n_classes):
        candidate = (classes == label) & roi
        candidate = opening(candidate, disk(1))
        labels, n = ndi.label(candidate)
        if n == 0:
            continue
        index = labels[py, px]
        if index == 0:
            ys, xs = np.nonzero(labels)
            j = int(np.argmin((ys - py) ** 2 + (xs - px) ** 2))
            index = labels[ys[j], xs[j]]
        component = labels == index
        if component.sum() < MIN_COMPONENT:
            continue
        area = component.sum() / roi.sum()
        score = abs(np.log(max(area, 1e-4) / prior["area"])) + weight * abs(label - anchor_class)
        if best is None or score < best[0]:
            best = (score, component)

    seed = best[1] if best is not None else np.zeros_like(gray, dtype=bool)
    mask = seed
    if refine and seed.any():
        image = inverse_gaussian_gradient(gaussian(gray, 1.5), alpha=100, sigma=2)
        phase = gac(image, init_level_set=seed.astype(float), **GAC_SETTINGS)
        if (phase & seed).sum() < ((~phase) & seed).sum():
            phase = ~phase
        mask = component_overlapping(ndi.binary_fill_holes(phase), seed)
    mask = ndi.binary_fill_holes(mask)
    return mask, seed, classes


def validation_metrics(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float | None]:
    """Dice and nHD95; an empty prediction is a segmentation failure."""
    return dice(pred, ref), nhd95(pred, ref)


def select_config(fold_results: dict) -> tuple:
    """Apply the stated rule: failures, mean Dice (0.01 band), then nHD95."""
    failures = min(value[2] for value in fold_results.values())
    pool = {config: value for config, value in fold_results.items() if value[2] == failures}
    best_dice = max(value[0] for value in pool.values())
    pool = {config: value for config, value in pool.items() if best_dice - value[0] < 0.01}
    return min(
        pool,
        key=lambda config: (
            np.inf if pool[config][1] is None else pool[config][1],
            -pool[config][0],
        ),
    )


def main() -> None:
    ensure_dirs()
    plt = setup_matplotlib()

    cv_rows = read_rows("data/q3/cv/folds.csv")
    held_rows = read_rows("data/q3/held_out/cases.csv")
    folds = sorted({int(row["fold"]) for row in cv_rows})

    features = {
        row["case_id"]: case_features(
            f"data/q3/cv/{row['image_file']}", f"data/q3/cv/{row['mask_file']}"
        )
        for row in cv_rows
    }

    # --- Fold-wise candidate evaluation and selection. -----------------------
    aggregate_rows = []
    case_rows = []
    selected = {}
    for fold in folds:
        training = [row for row in cv_rows if int(row["fold"]) != fold]
        validation = [row for row in cv_rows if int(row["fold"]) == fold]
        prior = fit_priors([features[row["case_id"]] for row in training])

        fold_results = {}
        for config in CANDIDATES:
            sigma, n_classes, weight, refine = config
            dice_values = []
            nhd_values = []
            failures = 0
            for row in validation:
                case = features[row["case_id"]]
                pred, _, _ = segment(
                    case["image"], prior, sigma, n_classes, weight, refine
                )
                value_dice, value_nhd = validation_metrics(pred, case["mask"])
                dice_values.append(value_dice)
                if value_nhd is None:
                    failures += 1
                else:
                    nhd_values.append(value_nhd)
                case_rows.append(
                    {
                        "fold": fold,
                        "case_id": row["case_id"],
                        "sigma": sigma,
                        "classes": n_classes,
                        "weight": weight,
                        "refine": int(refine),
                        "dice": round(value_dice, 4),
                        "nhd95": "" if value_nhd is None else round(value_nhd, 3),
                        "failure": int(value_nhd is None),
                    }
                )
            median_nhd = float(np.median(nhd_values)) if nhd_values else None
            fold_results[config] = (float(np.mean(dice_values)), median_nhd, failures)
            aggregate_rows.append(
                {
                    "fold": fold,
                    "sigma": sigma,
                    "classes": n_classes,
                    "weight": weight,
                    "refine": int(refine),
                    "mean_dice": round(float(np.mean(dice_values)), 4),
                    "median_nhd95": "" if median_nhd is None else round(median_nhd, 3),
                    "failures": failures,
                    "selected": 0,
                }
            )
        best = select_config(fold_results)
        selected[fold] = best
        for row in aggregate_rows:
            if (
                int(row["fold"]) == fold
                and (row["sigma"], int(row["classes"]), row["weight"], bool(row["refine"])) == best
            ):
                row["selected"] = 1
        print(f"fold {fold}: selected {best} -> {fold_results[best]}")

    write_rows("results/q3_cv_candidates.csv", aggregate_rows)
    write_rows("results/q3_cv_cases.csv", case_rows)

    # --- Figures: block diagram and stage illustration. ----------------------
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(7.8, 6.4))
    ax.axis("off")
    steps = [
        "input\n8-bit ultrasound",
        "3x3 median\nspeckle suppression",
        "tissue ROI\nremove black padding",
        "Gaussian smoothing\nscale sigma",
        "multi-Otsu\nintensity classes",
        "prior-guided\nclass selection",
        "geodesic active\ncontour refinement",
        "fill holes\nkeep component",
        "binary mask\nnative size",
    ]
    coords = [(0.0, 3.6), (2.45, 3.6), (4.9, 3.6), (4.9, 1.8), (2.45, 1.8), (0.0, 1.8), (0.0, 0.0), (2.45, 0.0), (4.9, 0.0)]
    width, height = 2.0, 0.9
    for i, (text, (x, y)) in enumerate(zip(steps, coords)):
        color = "#fde68a" if i == 5 else "#dbeafe"
        ax.add_patch(
            FancyBboxPatch(
                (x, y), width, height,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=color, edgecolor="#1f2937", linewidth=1.0,
            )
        )
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9.2)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.1, color="#1f2937"))

    arrow((0.0 + width, 3.6 + height / 2), (2.45, 3.6 + height / 2))
    arrow((2.45 + width, 3.6 + height / 2), (4.9, 3.6 + height / 2))
    arrow((4.9 + width / 2, 3.6), (4.9 + width / 2, 1.8 + height))
    arrow((4.9, 1.8 + height / 2), (2.45 + width, 1.8 + height / 2))
    arrow((2.45, 1.8 + height / 2), (0.0 + width, 1.8 + height / 2))
    arrow((0.0 + width / 2, 1.8), (0.0 + width / 2, 0.0 + height))
    arrow((0.0 + width, 0.0 + height / 2), (2.45, 0.0 + height / 2))
    arrow((2.45 + width, 0.0 + height / 2), (4.9, 0.0 + height / 2))

    ax.set_xlim(-0.2, 7.1)
    ax.set_ylim(-0.2, 4.8)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q3_block_diagram.png")
    plt.close(fig)

    # Stage illustration on two validation images (one easy, one difficult).
    illustration = [("case05", 2), ("case19", 5)]
    fig, axes = plt.subplots(2, 6, figsize=(15.0, 5.4))
    for row, (case, fold) in zip(axes, illustration):
        feature = features[case]
        prior = fit_priors(
            [features[r["case_id"]] for r in cv_rows if int(r["fold"]) != fold]
        )
        sigma, n_classes, weight, refine = selected[fold]
        mask, seed, classes = segment(feature["image"], prior, sigma, n_classes, weight, refine)
        smoothed = gaussian(ndi.median_filter(feature["image"], size=3), sigma)
        panels = [
            (feature["image"], "input", "gray", 0, 1),
            (smoothed, "smoothed", "gray", 0, 1),
            (classes, f"multi-Otsu (K={n_classes})", "viridis", 0, n_classes - 1),
            (seed, "selected seed", "gray", 0, 1),
            (mask, "refined mask", "gray", 0, 1),
        ]
        for ax, (image, title, cmap, vmin, vmax) in zip(row[:5], panels):
            ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{case}: {title}")
            ax.axis("off")
        overlay(row[5], feature["image"], feature["mask"], mask, colors=("lime", "red"))
        row[5].set_title(f"reference / prediction, Dice={dice(mask, feature['mask']):.2f}")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q3_stages.png")
    plt.close(fig)

    # --- Cross-validation overview. ------------------------------------------
    worst_cases = []
    best_cases = []
    for fold in folds:
        config = selected[fold]
        fold_cases = [
            row
            for row in case_rows
            if int(row["fold"]) == fold
            and (row["sigma"], int(row["classes"]), row["weight"], int(row["refine"])) == config
        ]
        fold_cases.sort(key=lambda row: row["dice"])
        worst_cases.append(fold_cases[0])
        best_cases.append(fold_cases[-1])
    chosen = worst_cases + best_cases

    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.9))
    for ax, row in zip(axes.ravel(), chosen):
        fold = int(row["fold"])
        sigma, n_classes, weight, refine = selected[fold]
        prior = fit_priors(
            [features[r["case_id"]] for r in cv_rows if int(r["fold"]) != fold]
        )
        feature = features[row["case_id"]]
        mask, _, _ = segment(feature["image"], prior, sigma, n_classes, weight, refine)
        overlay(ax, feature["image"], feature["mask"], mask, colors=("lime", "red"))
        ax.set_title(
            f"{row['case_id']} (fold {fold})\nDice={dice(mask, feature['mask']):.2f}",
            fontsize=8.5,
        )
    fig.suptitle("Best and worst selected-pipeline validation case in each fold", y=1.01)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q3_cv_overview.png")
    plt.close(fig)

    # --- Apply the five retained pipelines to the held-out images. -----------
    held_features = {
        row["case_id"]: image_features(f"data/q3/held_out/{row['image_file']}")
        for row in held_rows
    }

    fold_predictions = {}
    for fold in folds:
        prior = fit_priors([features[row["case_id"]] for row in cv_rows if int(row["fold"]) != fold])
        sigma, n_classes, weight, refine = selected[fold]
        for row in held_rows:
            case = row["case_id"]
            mask, _, _ = segment(held_features[case]["image"], prior, sigma, n_classes, weight, refine)
            fold_predictions[(fold, case)] = mask

    votes = {
        row["case_id"]: np.sum(
            [fold_predictions[(fold, row["case_id"])] for fold in folds], axis=0
        )
        for row in held_rows
    }
    ensemble = {case: vote >= 3 for case, vote in votes.items()}
    heldout_rows = []
    for row in held_rows:
        case = row["case_id"]
        save_mask(ensemble[case], PRED_DIR / f"{case}_mask.png")
        vote = votes[case]
        heldout_rows.append(
            {
                "case_id": case,
                "shape_h": ensemble[case].shape[0],
                "shape_w": ensemble[case].shape[1],
                "ensemble_foreground_percent": round(100.0 * float(ensemble[case].mean()), 3),
                "vote5_percent": round(100.0 * float((vote == 5).mean()), 3),
                "vote4_percent": round(100.0 * float((vote == 4).mean()), 3),
                "vote3_percent": round(100.0 * float((vote == 3).mean()), 3),
                "vote12_percent": round(100.0 * float((vote <= 2).mean() - (vote == 0).mean()), 3),
                "vote0_percent": round(100.0 * float((vote == 0).mean()), 3),
            }
        )
        print(
            f"{case}: ensemble foreground {ensemble[case].mean() * 100:.1f}%, "
            f"votes=3/4/5 {np.mean(votes[case] == 3) * 100:.1f}/{np.mean(votes[case] == 4) * 100:.1f}/"
            f"{np.mean(votes[case] == 5) * 100:.1f}%"
        )
    write_rows("results/q3_held_out_stats.csv", heldout_rows)
    np.savez_compressed(
        RESULT_DIR / "q3_fold_predictions.npz",
        **{f"fold{fold}_{case}": fold_predictions[(fold, case)] for fold in folds for case in votes}
    )

    # --- Held-out agreement figure. ------------------------------------------
    fig, axes = plt.subplots(2, len(held_rows), figsize=(13.0, 6.4))
    colors = ("tab:orange", "tab:cyan", "tab:green", "magenta", "tab:brown")
    for j, row in enumerate(held_rows):
        case = row["case_id"]
        image = held_features[case]["image"]
        ax = axes[0, j]
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        for fold, color in zip(folds, colors):
            mask = fold_predictions[(fold, case)]
            if mask.any():
                ax.contour(mask.astype(float), [0.5], colors=color, linewidths=0.8)
        if ensemble[case].any():
            ax.contour(ensemble[case].astype(float), [0.5], colors="red", linewidths=1.6)
        ax.set_title(f"{case}: five fold contours, red = ensemble")
        ax.axis("off")

        ax = axes[1, j]
        im = ax.imshow(votes[case], cmap="viridis", vmin=0, vmax=len(folds))
        ax.set_title(f"foreground votes (0-{len(folds)})")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "q3_held_out_agreement.png")
    plt.close(fig)

    # Save the retained configurations for the report generator.
    config_rows = [
        {
            "fold": fold,
            "sigma": selected[fold][0],
            "classes": selected[fold][1],
            "weight": selected[fold][2],
            "refine": int(selected[fold][3]),
            "mean_dice": round(
                next(
                    row["mean_dice"]
                    for row in aggregate_rows
                    if int(row["fold"]) == fold
                    and (row["sigma"], int(row["classes"]), row["weight"], bool(row["refine"]))
                    == selected[fold]
                ),
                4,
            ),
        }
        for fold in folds
    ]
    write_rows("results/q3_selected_configs.csv", config_rows)

    # Sanity checks on the submitted masks.
    for row in held_rows:
        case = row["case_id"]
        mask = load_mask(PRED_DIR / f"{case}_mask.png")
        reference_shape = held_features[case]["image"].shape
        assert mask.shape == reference_shape, (case, mask.shape, reference_shape)
        assert component_overlapping(mask, mask).any() or not mask.any()
        print(f"checked {case}_mask.png: shape={mask.shape}, pixels={int(mask.sum())}")


if __name__ == "__main__":
    main()
