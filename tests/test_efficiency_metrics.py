import numpy as np
import pytest

from foitweezers.metrics import (
    disjoint_spot_powers,
    disjoint_uniformity,
    evaluate_objective_metrics,
    guard_power,
    out_of_spot_power,
    pattern_efficiency,
    trap_efficiency,
    trap_region_power,
)
from foitweezers.objectives import (
    PatternROI,
    SpotAperture,
    build_target_regions,
)


def _fixture():
    intensity = np.zeros((7, 7))
    intensity[3, 2] = 2.0
    intensity[3, 4] = 4.0
    intensity[3, 3] = 1.0
    regions = build_target_regions(
        intensity.shape,
        [(3, 2), (3, 4)],
        SpotAperture(0.2, 0.1, 0.1, "fixture"),
        guard_radius_px=1.0,
        pattern_roi=PatternROI((2.0, 4.0, 1.0, 5.0)),
    )
    return intensity, regions


def test_explicit_metrics_use_sparse_regions_and_incident_power():
    intensity, regions = _fixture()
    metrics = evaluate_objective_metrics(
        intensity,
        regions,
        incident_power=10.0,
    )
    assert metrics["trap_region_power"] == pytest.approx(6.0)
    assert metrics["trap_efficiency"] == pytest.approx(0.6)
    assert metrics["disjoint_spot_powers"] == pytest.approx(
        [2.0, 4.0]
    )
    assert metrics["disjoint_uniformity"] == pytest.approx(
        1.0 / 3.0
    )
    assert metrics["guard_power"] == pytest.approx(0.1)
    assert metrics["out_of_spot_power"] == pytest.approx(0.4)
    assert metrics["pattern_efficiency"] == pytest.approx(0.7)


def test_named_metric_functions_match_combined_evaluation():
    intensity, regions = _fixture()
    power = 10.0
    assert pattern_efficiency(
        intensity,
        regions,
        power,
    ) == pytest.approx(0.7)
    assert trap_efficiency(
        intensity,
        regions,
        power,
    ) == pytest.approx(0.6)
    assert trap_region_power(
        intensity,
        regions,
        power,
    ) == pytest.approx(6.0)
    assert disjoint_spot_powers(
        intensity,
        regions,
        power,
    ) == pytest.approx([2.0, 4.0])
    assert disjoint_uniformity(
        intensity,
        regions,
        power,
    ) == pytest.approx(1.0 / 3.0)
    assert guard_power(
        intensity,
        regions,
        power,
    ) == pytest.approx(0.1)
    assert out_of_spot_power(
        intensity,
        regions,
        power,
    ) == pytest.approx(0.4)


@pytest.mark.parametrize("incident_power", [0.0, -1.0, np.inf, np.nan])
def test_metrics_reject_invalid_power(incident_power):
    intensity, regions = _fixture()
    with pytest.raises(ValueError, match="incident power"):
        evaluate_objective_metrics(
            intensity,
            regions,
            incident_power,
        )


def test_metrics_reject_shape_mismatch():
    _, regions = _fixture()
    with pytest.raises(ValueError, match="shapes differ"):
        evaluate_objective_metrics(
            np.ones((5, 5)),
            regions,
            1.0,
        )
