"""Tract assignment from coordinates (no data or network needed)."""
import numpy as np

from src.prediction_features import assign_tracts

# Two unit squares side by side; tract "B" has two separate pieces (a MultiPolygon).
TRACTS = {
    "A": {"name": "a", "borough": "x", "polygons": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
    "B": {"name": "b", "borough": "x", "polygons": [[[1, 0], [2, 0], [2, 1], [1, 1], [1, 0]],
                                                     [[5, 5], [6, 5], [6, 6], [5, 6], [5, 5]]]},
}


def test_points_go_to_the_tract_that_contains_them():
    result = assign_tracts([0.5, 1.5, 5.5], [0.5, 0.5, 5.5], TRACTS)
    assert result.tolist() == ["A", "B", "B"]


def test_points_outside_every_tract_or_missing_get_no_tract():
    result = assign_tracts([3.0, np.nan], [3.0, 0.5], TRACTS)
    assert result.isna().all()
