"""Small self-check for the shared metric implementations.

Run with ``python codes/test_common.py``.
"""

import numpy as np

from common import boundary, boundary_scores, component_count, dice, hd95, nhd95


def main() -> None:
    empty = np.zeros((10, 10), dtype=bool)
    square = np.zeros((10, 10), dtype=bool)
    square[2:6, 2:6] = True
    shifted = np.zeros((10, 10), dtype=bool)
    shifted[2:6, 4:8] = True

    assert dice(square, square) == 1.0
    assert dice(empty, square) == 0.0
    assert dice(empty, empty) == 1.0
    assert dice(square, shifted) == 0.5
    assert component_count(square) == 1
    assert component_count(square | shifted) == 1
    separated = square.copy()
    separated[8, 8] = True
    assert component_count(separated) == 2

    # The boundary of the 4x4 square has 12 pixels; all match a shifted square
    # within a two-pixel tolerance, but precision is limited by the 12 predicted
    # pixels that are farther than one pixel from the reference boundary.
    reference_boundary = boundary(square)
    assert reference_boundary.sum() == 12
    precision, recall, f1 = boundary_scores(square, square, tau=0.0)
    assert (precision, recall, f1) == (1.0, 1.0, 1.0)
    precision, recall, f1 = boundary_scores(empty, square, tau=1.0)
    assert (precision, recall, f1) == (0.0, 0.0, 0.0)
    assert hd95(square, square) == 0.0
    assert nhd95(square, square) == 0.0

    # A prediction displaced by two pixels has a well-defined HD95.
    value = hd95(square, shifted)
    assert value is not None and value > 0.0
    print("common metric self-check passed")


if __name__ == "__main__":
    main()
