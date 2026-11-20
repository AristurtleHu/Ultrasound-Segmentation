# Evaluation Protocol

This document defines conventions that complement the assignment PDF. Small numerical differences between standard implementations are acceptable.

## Common Conventions

Compute metrics on binary masks at the original image size. Reference masks are evaluation targets, not segmentation inputs. Let `P` denote a prediction and `G` its reference. Define

```text
Dice(P, G) = 2 |P and G| / (|P| + |G|).
```

Use 8-connectivity for connected components. Define a boundary pixel as a foreground pixel with at least one background pixel in its 8-neighborhood, treating pixels outside the image as background. If a predicted boundary is empty while the reference boundary is nonempty, set boundary precision, boundary recall, and boundary F1 to zero.

## Question 1: Edge-Based Region Segmentation

Convert the input to grayscale floating point in `[0,1]`. Interpret the
specified Canny thresholds as absolute thresholds, not quantiles, and use the
same implementation convention for all nine configurations.

Set the boundary-matching tolerance `tau` to 0.75% of the image diagonal. A predicted boundary pixel is matched when its Euclidean distance to the nearest reference boundary pixel does not exceed `tau`; define a reference match analogously. Use

```text
boundary precision = matched predicted boundary pixels / predicted boundary pixels
boundary recall    = matched reference boundary pixels / reference boundary pixels
boundary F1        = 2 * precision * recall / (precision + recall).
```

Use the same boundary definition and tolerance throughout.

## Question 2: Region-Based Active Contours

Use `codes/q2_chan_vese.py` for all twelve runs. The wrapper represents each
initial mask by `phi0 = +1` inside and `phi0 = -1` outside, normalizes the
grayscale image to `[0,1]`, and fixes `lambda1 = lambda2 = 1`, `dt = 0.5`,
`tol = 1e-3`, and `max_num_iter = 500`. Iteration stops at the tolerance or
iteration limit. The lower-mean final phase is returned as water. Keep the
wrapper unchanged so that only the supplied initialization and `mu` vary.

Let `P` be the predicted water mask and `G` the complete reference mask. Label the four 8-connected components of `G` and order them by decreasing area as `G1`, ..., `G4`. Define

```text
global Dice       = Dice(P, G)
per-lake recall k = |P and Gk| / |Gk|,  k = 1, ..., 4
component count   = number of 8-connected components in P.
```

Per-lake recall uses the complete prediction `P`; no matching between predicted components and individual lakes is required.

## Question 3: Traditional Thyroid Ultrasound Segmentation

Use the supplied subject-grouped folds without reshuffling them. Use the same compact candidate family in every fold.

For each fold, fit every dataset-level quantity using the other 16 images and evaluate all candidate configurations on the four validation images. Select one configuration using a clearly stated rule based on mean Dice, median normalized HD95, and segmentation failures. Apply the same rule in every fold, explain any trade-off, and do not use the held-out images for selection. Keep the selected parameters and the quantities fitted from those 16 images as one fold-specific pipeline.

Compute HD95 as the 95th percentile of the combined directed Euclidean distances between predicted and reference boundary pixels. Normalize it by the image diagonal and report `nHD95 = 100 * HD95 / sqrt(H^2 + W^2)`. If a prediction is empty while its reference is nonempty, set Dice to zero, leave nHD95 undefined, and count the case as a segmentation failure. Compute nHD95 summaries over cases where it is defined, report the failure count alongside them, and compute all summaries over images rather than pooled foreground pixels.

Report the candidate family and, for each fold, the candidate validation results and selected configuration. Apply the five retained pipelines independently to each held-out image. The final ensemble mask is foreground wherever at least three predictions are foreground. Submit the four ensemble masks and visualize fold agreement without using the held-out images to revise the method.
