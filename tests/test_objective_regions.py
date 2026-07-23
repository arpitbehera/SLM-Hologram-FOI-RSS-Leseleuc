import numpy as np
import pytest

from foitweezers.forward import make_aperture
from foitweezers.objectives import (
    PatternROI,
    SpotAperture,
    TargetRegions,
    build_pattern_roi,
    build_target_regions,
    calibrate_spot_aperture,
    centered_flat_to_natural,
)


def test_centered_to_natural_even_grid():
    centered = np.array([0, 2, 5, 10, 15])
    assert np.array_equal(
        centered_flat_to_natural(centered, (4, 4)),
        np.array([10, 8, 15, 0, 5]),
    )


def test_region_union_partition_and_tie_break():
    positions = [(4, 3), (4, 5)]
    aperture = SpotAperture(
        w0_px=4.0,
        w0_over_rA=2.0,
        half_width_px=2.0,
        fit_method="test fixture",
    )
    roi = PatternROI((1.0, 7.0, 1.0, 7.0))
    regions = build_target_regions(
        (9, 9),
        positions,
        spot_aperture=aperture,
        guard_radius_px=3.0,
        pattern_roi=roi,
    )
    assert regions.spot_indices_centered.size == np.unique(
        regions.spot_indices_centered
    ).size
    assert regions.spot_labels.shape == regions.spot_indices_centered.shape
    assert set(regions.spot_labels) == {0, 1}
    tie = np.ravel_multi_index((4, 4), (9, 9))
    assert regions.spot_labels[
        np.flatnonzero(regions.spot_indices_centered == tie)[0]
    ] == 0
    assert (
        np.intersect1d(
            regions.spot_indices_centered,
            regions.guard_indices_centered,
        ).size
        == 0
    )


def test_pattern_roi_and_sensitivity_scaling():
    positions = [(10, 10), (10, 14)]
    roi = build_pattern_roi((25, 25), positions, margin_px=3.0)
    assert roi.bounds == (7.0, 13.0, 7.0, 17.0)
    aperture = SpotAperture(4.8, 1.2, 2.4, "fixture")
    primary = build_target_regions(
        (25, 25), positions, aperture, 4.0, roi
    )
    narrow = build_target_regions(
        (25, 25), positions, aperture.scaled(0.75), 3.0, roi
    )
    wide = build_target_regions(
        (25, 25), positions, aperture.scaled(1.25), 5.0, roi
    )
    assert (
        narrow.spot_indices_centered.size
        < primary.spot_indices_centered.size
    )
    assert (
        primary.spot_indices_centered.size
        < wide.spot_indices_centered.size
    )


def test_spot_aperture_rasterizes_continuous_square():
    regions = build_target_regions(
        (9, 9),
        [(4, 4)],
        SpotAperture(4.0, 2.0, 2.0, "fixture"),
        guard_radius_px=3.0,
        pattern_roi=PatternROI((1.0, 7.0, 1.0, 7.0)),
    )
    corner = np.ravel_multi_index((2, 2), regions.shape)
    assert corner in regions.spot_indices_centered


def test_single_spot_calibration_is_finite_and_deterministic():
    amp = make_aperture(32, radius_px=12, profile="tophat")
    first = calibrate_spot_aperture(amp, oversample=4)
    second = calibrate_spot_aperture(amp, oversample=4)
    assert first == second
    assert first.w0_px > 0
    assert first.w0_over_rA > 0
    assert first.half_width_px == pytest.approx(first.w0_px / 2)
    assert first.fit_nrmse <= 0.01
    assert 0.01 < first.fit_width_bound_fraction < 0.99


@pytest.mark.parametrize(
    "amp,oversample",
    [
        (np.ones((4, 3)), 2),
        (np.full((4, 4), -1.0), 2),
        (np.full((4, 4), np.nan), 2),
        (np.ones((4, 4), dtype=np.complex128) * (1.0 + 1.0j), 2),
        (np.ones((4, 4)), 1.5),
        (np.ones((4, 4)), 0),
    ],
)
def test_calibration_rejects_invalid_inputs(amp, oversample):
    with pytest.raises(ValueError):
        calibrate_spot_aperture(amp, oversample=oversample)


def test_target_regions_defensively_copy_sparse_arrays():
    source = np.array([5], dtype=np.int64)
    regions = TargetRegions(
        shape=(4, 4),
        positions=((1, 1),),
        pattern_indices_centered=np.array([5], dtype=np.int64),
        spot_indices_centered=source,
        spot_labels=np.array([0], dtype=np.int64),
        guard_indices_centered=np.array([], dtype=np.int64),
        spot_aperture=SpotAperture(0.2, 0.1, 0.1, "fixture"),
        guard_radius_px=1.0,
        pattern_roi=PatternROI((1.0, 1.0, 1.0, 1.0)),
    )
    source[0] = 0
    assert regions.spot_indices_centered[0] == 5
    assert not regions.spot_indices_centered.flags.writeable


def test_target_regions_reject_invalid_partition():
    values = {
        "shape": (4, 4),
        "positions": ((1, 1), (1, 2)),
        "pattern_indices_centered": np.array([5, 6]),
        "spot_indices_centered": np.array([5, 6]),
        "spot_labels": np.array([0, 2]),
        "guard_indices_centered": np.array([], dtype=np.int64),
        "spot_aperture": SpotAperture(0.2, 0.1, 0.1, "fixture"),
        "guard_radius_px": 1.0,
        "pattern_roi": PatternROI((1.0, 1.0, 1.0, 2.0)),
    }
    with pytest.raises(ValueError, match="spot labels"):
        TargetRegions(**values)


@pytest.mark.parametrize(
    "values",
    [
        (np.nan, 1.0, 1.0),
        (2.0, np.inf, 1.0),
        (2.0, 1.0, 0.0),
        (2.0, 1.0, 1.5),
    ],
)
def test_spot_aperture_requires_consistent_finite_width(values):
    with pytest.raises(ValueError, match="Spot aperture"):
        SpotAperture(*values, fit_method="fixture")


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"shape": (0, 8)}, "positive"),
        ({"shape": (8, 8), "positions": []}, "position"),
        ({"shape": (8, 8), "positions": [(99, 1)]}, "bounds"),
        (
            {
                "shape": (8, 8),
                "pattern_roi": PatternROI((-1.0, 6.0, 1.0, 6.0)),
            },
            "Pattern ROI.*bounds",
        ),
    ],
)
def test_region_validation(kwargs, match):
    values = {
        "shape": (8, 8),
        "positions": [(4, 4)],
        "spot_aperture": SpotAperture(2.0, 1.0, 1.0, "fixture"),
        "guard_radius_px": 2.0,
        "pattern_roi": PatternROI((1.0, 6.0, 1.0, 6.0)),
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=match):
        build_target_regions(**values)
