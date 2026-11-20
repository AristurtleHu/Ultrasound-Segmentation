"""Fixed Chan-Vese solver for Homework 3, Question 2.

The twelve reported runs must call :func:`segment_water` with the supplied
settings.  :func:`segment_water_evolution` is an optional visualization helper
that returns snapshots of the same trajectory at selected iteration counts.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

try:
    from skimage.segmentation import chan_vese
except ImportError as exc:  # pragma: no cover - depends on the local environment
    raise ImportError(
        "q2_chan_vese.py requires scikit-image; install it with "
        "`pip install scikit-image`."
    ) from exc


LAMBDA1 = 1.0
LAMBDA2 = 1.0
TOL = 1e-3
DT = 0.5
MAX_NUM_ITER = 500

__all__ = ["initial_level_set", "segment_water", "segment_water_evolution"]


def _as_gray(image: np.ndarray) -> np.ndarray:
    """Validate a 2D image and min-max normalize it to [0, 1]."""
    try:
        gray = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("image must be a numeric 2D array") from exc

    if gray.ndim != 2:
        raise ValueError("image must be a 2D grayscale array")
    if gray.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(gray).all():
        raise ValueError("image must contain only finite values")

    gray = gray - gray.min()
    peak = float(gray.max())
    if peak <= 0.0:
        raise ValueError("image must contain more than one intensity value")
    return gray / peak


def _as_mask(mask: np.ndarray, shape: tuple[int, int] | None = None) -> np.ndarray:
    """Validate a binary mask and return it as a boolean array."""
    try:
        raw = np.asarray(mask)
    except (TypeError, ValueError) as exc:
        raise ValueError("initial_mask must be a 2D array") from exc

    if raw.ndim != 2:
        raise ValueError("initial_mask must be a 2D array")
    if shape is not None and raw.shape != shape:
        raise ValueError("initial_mask must have the same shape as image")
    if raw.size == 0:
        raise ValueError("initial_mask must not be empty")

    try:
        finite = np.isfinite(raw).all()
    except TypeError as exc:
        raise ValueError("initial_mask must be a numeric array") from exc
    if not finite:
        raise ValueError("initial_mask must contain only finite values")

    if not np.isin(np.unique(raw), (0, 1, 255)).all():
        raise ValueError(
            "initial_mask must be binary (background 0; foreground 1 or 255)"
        )

    region = raw.astype(bool)
    if not region.any() or region.all():
        raise ValueError("initial_mask must contain foreground and background")
    return region


def _level_set(region: np.ndarray) -> np.ndarray:
    """Represent a boolean region by +1 inside and -1 outside."""
    return np.where(region, 1.0, -1.0)


def initial_level_set(mask: np.ndarray) -> np.ndarray:
    """Represent the supplied binary region by fixed positive/negative phases."""
    return _level_set(_as_mask(mask))


def _validate_mu(mu: float) -> float:
    try:
        value = float(mu)
    except (TypeError, ValueError) as exc:
        raise ValueError("mu must be a finite non-negative number") from exc
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("mu must be a finite non-negative number")
    return value


def _validate_iteration(value: int, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if result > MAX_NUM_ITER:
        raise ValueError(f"{name} must not exceed {MAX_NUM_ITER}")
    return result


def _run_chan_vese(
    gray: np.ndarray,
    level_set: np.ndarray,
    mu: float,
    max_num_iter: int,
) -> tuple[np.ndarray, list[float]]:
    """Run the fixed model for a given iteration cap."""
    if gray.shape != level_set.shape:
        raise ValueError("level set and image must have the same shape")

    phase, _, energies = chan_vese(
        gray,
        mu=mu,
        lambda1=LAMBDA1,
        lambda2=LAMBDA2,
        tol=TOL,
        max_num_iter=max_num_iter,
        dt=DT,
        init_level_set=level_set,
        extended_output=True,
    )
    phase = np.asarray(phase, dtype=bool)
    if phase.shape != gray.shape:
        raise RuntimeError("chan_vese returned an unexpected phase shape")
    return phase, [float(value) for value in energies]


def _water_phase(phase: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Return the lower-mean of the two final phases as water."""
    mean_true = float(gray[phase].mean()) if phase.any() else np.inf
    mean_false = float(gray[~phase].mean()) if (~phase).any() else np.inf
    return phase if mean_true < mean_false else ~phase


def segment_water(
    image: np.ndarray,
    initial_mask: np.ndarray,
    mu: float,
) -> tuple[np.ndarray, list[float]]:
    """Run the fixed two-phase model and return the lower-mean phase as water.

    Parameters
    ----------
    image:
        Two-dimensional grayscale image.  It is min-max normalized to [0, 1].
    initial_mask:
        Binary initial region with values 0/1 or 0/255.  It must contain both
        foreground and background.
    mu:
        Non-negative contour-length weight.

    Returns
    -------
    water:
        Boolean water mask corresponding to the lower-mean final phase.
    energies:
        Chan-Vese energy history for the run, capped at 500 iterations.
    """
    gray = _as_gray(image)
    region = _as_mask(initial_mask, gray.shape)
    phase, energies = _run_chan_vese(
        gray, _level_set(region), _validate_mu(mu), MAX_NUM_ITER
    )
    return _water_phase(phase, gray), energies


def segment_water_evolution(
    image: np.ndarray,
    initial_mask: np.ndarray,
    mu: float,
    checkpoints: Sequence[int] = (0, 50, 100, 200, 500),
) -> tuple[list[tuple[int, np.ndarray]], list[float]]:
    """Return contour snapshots along the same fixed Chan-Vese trajectory.

    Each snapshot is obtained by running the same model from the same
    initialization for the requested number of iterations.  This helper is for
    the contour-evolution figure only; the twelve reported runs must use
    :func:`segment_water` with its default settings.

    Parameters
    ----------
    image, initial_mask, mu:
        Same as :func:`segment_water`.
    checkpoints:
        Iteration counts to record.  ``0`` denotes the supplied initial region.
        Values must be integers in ``[0, 500]``; duplicates are ignored.

    Returns
    -------
    snapshots:
        List of ``(iteration, water_mask)`` pairs in increasing iteration order.
    energies:
        Energy history of the longest requested run (empty if only ``0`` is
        requested).
    """
    gray = _as_gray(image)
    region = _as_mask(initial_mask, gray.shape)
    level_set = _level_set(region)
    mu_value = _validate_mu(mu)

    if isinstance(checkpoints, (str, bytes)):
        raise ValueError("checkpoints must be a non-empty sequence of integers")
    try:
        requested = list(checkpoints)
    except TypeError as exc:
        raise ValueError(
            "checkpoints must be a non-empty sequence of integers"
        ) from exc
    if not requested:
        raise ValueError("checkpoints must be a non-empty sequence of integers")

    iterations = sorted(
        {
            _validate_iteration(value, "checkpoint", minimum=0)
            for value in requested
        }
    )

    snapshots: list[tuple[int, np.ndarray]] = []
    energies: list[float] = []
    for iteration in iterations:
        if iteration == 0:
            snapshots.append((0, region.copy()))
            continue
        phase, run_energies = _run_chan_vese(
            gray, level_set, mu_value, iteration
        )
        snapshots.append((iteration, _water_phase(phase, gray)))
        energies = run_energies

    return snapshots, energies
