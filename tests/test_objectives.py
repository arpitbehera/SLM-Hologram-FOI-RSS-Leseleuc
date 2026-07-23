import dataclasses

import numpy as np
import pytest

from foitweezers.design import design_cgh, initial_phase
from foitweezers.forward import make_aperture
from foitweezers.losses import prepared_cost_grad, rss_cost_grad
from foitweezers.objectives import (
    ObjectiveSpec,
    ObjectiveStage,
    PatternROI,
    SpotAperture,
    _prepare_point_ablation,
    build_target_regions,
    prepare_objective,
)
from foitweezers.targets import square_lattice_target


def _fixture():
    shape = (4, 4)
    target = np.zeros(shape)
    target[2, 1] = target[2, 3] = 1.0
    regions = build_target_regions(
        shape,
        [(2, 1), (2, 3)],
        SpotAperture(0.2, 0.1, 0.1, "fixture"),
        guard_radius_px=1.0,
        pattern_roi=PatternROI((1.0, 3.0, 0.0, 3.0)),
    )
    amp = np.ones((2, 2), dtype=float)
    intensity = np.arange(1, 17, dtype=float).reshape(shape) / 100.0
    return target, regions, amp, intensity


@pytest.mark.parametrize(
    "spec",
    [
        ObjectiveSpec(base="FOI"),
        ObjectiveSpec(base="RSS"),
        ObjectiveSpec(base="FOI", efficiency_weight=0.25),
        ObjectiveSpec(
            base="FOI",
            efficiency_weight=0.25,
            imbalance_weight=0.05,
            guard_weight=0.1,
        ),
    ],
)
def test_intensity_gradient_matches_finite_difference(spec):
    target, regions, amp, intensity = _fixture()
    if any(
        (
            spec.efficiency_weight,
            spec.imbalance_weight,
            spec.guard_weight,
        )
    ):
        spec = ObjectiveSpec(
            base=spec.base,
            regions=regions,
            efficiency_weight=spec.efficiency_weight,
            imbalance_weight=spec.imbalance_weight,
            guard_weight=spec.guard_weight,
        )
    prepared = prepare_objective(
        spec,
        target,
        amp,
        oversample=2,
        ordering="centered",
    )
    value, gradient = prepared.value_and_dfdI(intensity)
    epsilon = 1e-7
    for index in range(intensity.size):
        plus = intensity.copy()
        minus = intensity.copy()
        plus.flat[index] += epsilon
        minus.flat[index] -= epsilon
        numeric = (
            prepared.value_and_dfdI(plus)[0]
            - prepared.value_and_dfdI(minus)[0]
        ) / (2 * epsilon)
        assert gradient.flat[index] == pytest.approx(
            numeric,
            abs=2e-7,
        )
    assert np.isfinite(value)


def test_rss_global_optical_scaling_invariance():
    target, _, amp, intensity = _fixture()
    first = prepare_objective(
        ObjectiveSpec(base="RSS"),
        target,
        amp,
        2,
        "centered",
    )
    scale = 3.5
    second = prepare_objective(
        ObjectiveSpec(base="RSS"),
        target,
        scale * amp,
        2,
        "centered",
    )
    assert first.value_and_dfdI(intensity)[0] == pytest.approx(
        second.value_and_dfdI(scale * scale * intensity)[0]
    )


def test_zero_optional_weights_recover_base_exactly():
    target, regions, amp, intensity = _fixture()
    base = prepare_objective(
        ObjectiveSpec(base="FOI"),
        target,
        amp,
        2,
        "centered",
    )
    composed = prepare_objective(
        ObjectiveSpec(base="FOI", regions=regions),
        target,
        amp,
        2,
        "centered",
    )
    base_value, base_gradient = base.value_and_dfdI(intensity)
    value, gradient = composed.value_and_dfdI(intensity)
    assert value == base_value
    assert np.array_equal(gradient, base_gradient)


def test_imbalance_rejects_unequal_target_spot_masses():
    target, regions, amp, _ = _fixture()
    target[2, 3] = 2.0
    with pytest.raises(ValueError, match="equal target mass"):
        prepare_objective(
            ObjectiveSpec(
                base="FOI",
                regions=regions,
                imbalance_weight=0.05,
            ),
            target,
            amp,
            oversample=2,
            ordering="centered",
        )


def test_point_ablation_is_internal_and_matches_formula():
    target, _, amp, intensity = _fixture()
    prepared = _prepare_point_ablation(
        target,
        amp,
        oversample=2,
        ordering="centered",
    )
    value, gradient = prepared.value_and_dfdI(intensity)
    q = target / target.sum()
    power = np.sum(amp * amp)
    assert value == pytest.approx(-np.sum(q * intensity) / power)
    assert np.array_equal(gradient, -q / power)


@pytest.mark.parametrize(
    "target",
    [
        np.zeros((4, 4)),
        np.full((4, 4), -1.0),
        np.full((4, 4), np.nan),
        np.full((4, 4), np.inf),
        np.ones((4, 4), dtype=np.complex128) * (1.0 + 1.0j),
    ],
)
def test_target_intensity_must_be_physical(target):
    _, _, amp, _ = _fixture()
    with pytest.raises(ValueError, match="target intensity"):
        prepare_objective(
            ObjectiveSpec(base="FOI"),
            target,
            amp,
            oversample=2,
            ordering="centered",
        )


@pytest.mark.parametrize(
    "spec,match",
    [
        (ObjectiveSpec(base="BAD"), "base"),
        (
            ObjectiveSpec(base="FOI", efficiency_weight=-1),
            "nonnegative",
        ),
        (
            ObjectiveSpec(base="FOI", efficiency_weight=np.nan),
            "finite",
        ),
        (ObjectiveSpec(base="FOI", guard_weight=np.inf), "finite"),
        (ObjectiveSpec(base="FOI", imbalance_weight=1), "regions"),
        (ObjectiveSpec(base="FOI", guard_weight=1), "regions"),
        (ObjectiveSpec(base="FOI", efficiency_floor=0), "positive"),
        (
            ObjectiveSpec(base="FOI", efficiency_floor=np.inf),
            "finite",
        ),
    ],
)
def test_objective_validation(spec, match):
    target, _, amp, _ = _fixture()
    with pytest.raises(ValueError, match=match):
        prepare_objective(spec, target, amp, 2, "centered")


def test_stage_requires_positive_iterations():
    with pytest.raises(ValueError, match="iterations"):
        ObjectiveStage(ObjectiveSpec(base="RSS"), iterations=0)


@pytest.mark.parametrize("oversample", [0, -1, 1.5, True])
def test_objective_requires_positive_integer_oversampling(oversample):
    target, _, amp, _ = _fixture()
    with pytest.raises(ValueError, match="oversample"):
        prepare_objective(
            ObjectiveSpec(base="FOI"),
            target,
            amp,
            oversample,
            "centered",
        )


def test_guard_weight_requires_nonempty_guard_region():
    target, regions, amp, _ = _fixture()
    empty_guard = dataclasses.replace(
        regions,
        guard_indices_centered=np.empty(0, dtype=np.int64),
    )
    with pytest.raises(ValueError, match="Guard region"):
        prepare_objective(
            ObjectiveSpec(
                base="FOI",
                regions=empty_guard,
                guard_weight=0.1,
            ),
            target,
            amp,
            2,
            "centered",
        )


def test_prepared_phase_gradient_matches_finite_difference():
    n, oversample = 12, 3
    amp = make_aperture(n, radius_px=5)
    target, positions, _ = square_lattice_target(
        n * oversample,
        6,
        n_spots=2,
    )
    regions = build_target_regions(
        target.shape,
        positions,
        SpotAperture(2.0, 1.0, 1.0, "fixture"),
        guard_radius_px=2.0,
        pattern_roi=PatternROI((10.0, 26.0, 10.0, 26.0)),
    )
    prepared = prepare_objective(
        ObjectiveSpec(
            base="FOI",
            regions=regions,
            efficiency_weight=0.25,
            imbalance_weight=0.05,
            guard_weight=0.1,
        ),
        target,
        amp,
        oversample,
        "natural",
    )
    phase = np.random.default_rng(3).uniform(
        0,
        2 * np.pi,
        amp.shape,
    )
    _, gradient = prepared_cost_grad(
        phase,
        amp,
        prepared,
        oversample,
    )
    epsilon = 1e-6
    for row, col in [(3, 4), (5, 7), (8, 6)]:
        plus = phase.copy()
        minus = phase.copy()
        plus[row, col] += epsilon
        minus[row, col] -= epsilon
        numeric = (
            prepared_cost_grad(
                plus,
                amp,
                prepared,
                oversample,
            )[0]
            - prepared_cost_grad(
                minus,
                amp,
                prepared,
                oversample,
            )[0]
        ) / (2 * epsilon)
        assert gradient[row, col] == pytest.approx(
            numeric,
            abs=1e-6,
        )


def test_legacy_rss_uses_explicit_incident_power():
    n, oversample = 12, 3
    amp = 2.5 * make_aperture(n, radius_px=5)
    target, _, _ = square_lattice_target(
        n * oversample,
        6,
        n_spots=2,
    )
    target = np.fft.ifftshift(target / target.sum())
    phase = np.random.default_rng(4).uniform(
        0,
        2 * np.pi,
        amp.shape,
    )
    value, gradient = rss_cost_grad(
        phase,
        amp,
        target,
        oversample,
    )
    scaled_value, scaled_gradient = rss_cost_grad(
        phase,
        amp / 2.5,
        target,
        oversample,
    )
    assert value == pytest.approx(scaled_value)
    assert np.max(np.abs(gradient - scaled_gradient)) < 1e-10


def test_legacy_calls_equal_zero_weight_specs():
    n, oversample = 16, 2
    amp = make_aperture(n, radius_px=6)
    target, _, _ = square_lattice_target(
        n * oversample,
        4,
        n_spots=2,
    )
    phase0 = initial_phase(n, 8)
    legacy = design_cgh(
        target,
        amp,
        oversample,
        method="FOI",
        phase0=phase0,
        iters=4,
    )
    structured = design_cgh(
        target,
        amp,
        oversample,
        objective=ObjectiveSpec(base="FOI"),
        phase0=phase0,
        iters=4,
    )
    assert np.array_equal(legacy, structured)


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "method": "FOI",
            "objective": ObjectiveSpec(base="FOI"),
        },
        {
            "objective": ObjectiveSpec(base="FOI"),
            "stages": [
                ObjectiveStage(
                    ObjectiveSpec(base="RSS"),
                    2,
                )
            ],
        },
        {
            "method": "RSS",
            "stages": [
                ObjectiveStage(
                    ObjectiveSpec(base="RSS"),
                    2,
                )
            ],
        },
    ],
)
def test_public_selectors_are_mutually_exclusive(kwargs):
    amp = make_aperture(8, radius_px=3)
    target, _, _ = square_lattice_target(16, 4, n_spots=1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        design_cgh(target, amp, 2, **kwargs)


def test_stages_use_declared_iterations_and_continuous_phase():
    n, oversample = 12, 2
    amp = make_aperture(n, radius_px=5)
    target, _, _ = square_lattice_target(
        24,
        4,
        n_spots=2,
    )
    phase, info = design_cgh(
        target,
        amp,
        oversample,
        stages=[
            ObjectiveStage(ObjectiveSpec(base="RSS"), 2),
            ObjectiveStage(ObjectiveSpec(base="FOI"), 3),
        ],
        seed=2,
        return_info=True,
    )
    assert phase.shape == amp.shape
    assert [
        stage["requested_iterations"] for stage in info["stages"]
    ] == [2, 3]
    assert (
        info["objective_gradient_evaluations"] >= info["nit"]
    )
    assert (
        info["forward_ffts"]
        == info["objective_gradient_evaluations"]
    )
    assert (
        info["inverse_ffts"]
        == info["objective_gradient_evaluations"]
    )


def test_legacy_zero_iterations_still_returns_phase0():
    n, oversample = 12, 2
    amp = make_aperture(n, radius_px=5)
    target, _, _ = square_lattice_target(
        24,
        4,
        n_spots=2,
    )
    phase0 = initial_phase(n, 7)
    phase, info = design_cgh(
        target,
        amp,
        oversample,
        method="RSS",
        phase0=phase0,
        iters=0,
        return_info=True,
    )
    assert np.array_equal(phase, np.mod(phase0, 2 * np.pi))
    assert info["nit"] == 0


def test_objective_api_exported_from_package():
    import foitweezers

    for name in (
        "ObjectiveSpec",
        "ObjectiveStage",
        "TargetRegions",
        "SpotAperture",
        "PatternROI",
        "calibrate_spot_aperture",
        "build_pattern_roi",
        "build_target_regions",
    ):
        assert hasattr(foitweezers, name)
