"""Torch-path tests: autodiff gradient must match the analytic FOI/RSS gradient."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

torch = pytest.importorskip("torch")

from foitweezers.design import design_cgh
from foitweezers.forward import make_aperture
from foitweezers.losses import (
    foi_cost_grad,
    prepared_cost_grad,
    rss_cost_grad,
)
from foitweezers.objectives import (
    ObjectiveSpec,
    PatternROI,
    SpotAperture,
    TorchObjective,
    build_target_regions,
    prepare_objective,
)
from foitweezers.targets import square_lattice_target


def _autodiff_grad(phase, amp, T_nat, ov, method):
    n = amp.shape[0]
    m = n * ov
    off = (m - n) // 2
    amp_t = torch.as_tensor(amp, dtype=torch.float64)
    T_t = torch.as_tensor(T_nat, dtype=torch.float64)
    ph = torch.as_tensor(phase, dtype=torch.float64).clone().requires_grad_(True)
    psi = amp_t * torch.exp(1j * ph)
    P = torch.zeros((m, m), dtype=torch.complex128)
    P[off:off + n, off:off + n] = psi
    Psi = torch.fft.fft2(P, norm="ortho")
    I = torch.abs(Psi) ** 2
    if method == "FOI":
        loss = -torch.sum((I / torch.linalg.vector_norm(I)) * (T_t / torch.linalg.vector_norm(T_t)))
    else:
        loss = torch.sum((I - T_t) ** 2)
    loss.backward()
    return float(loss.detach()), ph.grad.numpy()


@pytest.mark.parametrize("method,cost_grad", [("FOI", foi_cost_grad), ("RSS", rss_cost_grad)])
def test_autodiff_matches_analytic(method, cost_grad):
    n, ov = 24, 4
    amp = make_aperture(n, radius_px=0.45 * n)
    m = n * ov
    T, _, _ = square_lattice_target(m, spacing_fine_px=2.0 * ov, n_spots=2)
    T_nat = np.fft.ifftshift(T)
    rng = np.random.default_rng(0)
    phase = rng.uniform(0, 2 * np.pi, (n, n))

    f_ana, g_ana = cost_grad(phase, amp, T_nat, ov)
    f_ad, g_ad = _autodiff_grad(phase, amp, T_nat, ov, method)

    assert abs(f_ana - f_ad) < 1e-9
    assert np.max(np.abs(g_ana - g_ad)) < 1e-8


def _structured_fixture():
    n, oversample = 12, 3
    amp = make_aperture(n, radius_px=5)
    target, positions, _ = square_lattice_target(
        36,
        6,
        n_spots=2,
    )
    regions = build_target_regions(
        target.shape,
        positions,
        SpotAperture(2.0, 1.0, 1.0, "fixture"),
        2.0,
        PatternROI((10.0, 26.0, 10.0, 26.0)),
    )
    return n, oversample, amp, target, regions


@pytest.mark.parametrize(
    "spec",
    [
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
def test_prepared_torch_matches_numpy_intensity_gradient(spec):
    _, oversample, amp, target, regions = _structured_fixture()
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
        oversample,
        "natural",
    )
    intensity = np.random.default_rng(0).random(target.shape)
    expected_value, expected_gradient = prepared.value_and_dfdI(
        intensity
    )
    tensor = torch.tensor(
        intensity,
        dtype=torch.float64,
        requires_grad=True,
    )
    value = TorchObjective(prepared)(tensor)
    value.backward()
    assert float(value.detach()) == pytest.approx(expected_value)
    assert (
        np.max(
            np.abs(tensor.grad.numpy() - expected_gradient)
        )
        < 1e-10
    )


def test_prepared_torch_matches_numpy_phase_gradient():
    n, oversample, amp, target, regions = _structured_fixture()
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
    expected_value, expected_gradient = prepared_cost_grad(
        phase,
        amp,
        prepared,
        oversample,
    )
    phase_t = torch.tensor(
        phase,
        dtype=torch.float64,
        requires_grad=True,
    )
    amp_t = torch.tensor(amp, dtype=torch.float64)
    m = n * oversample
    off = (m - n) // 2
    nearfield = amp_t * torch.exp(1j * phase_t)
    padded = torch.zeros((m, m), dtype=torch.complex128)
    padded[off : off + n, off : off + n] = nearfield
    intensity = torch.abs(
        torch.fft.fft2(padded, norm="ortho")
    ) ** 2
    value = TorchObjective(prepared)(intensity)
    value.backward()
    assert float(value.detach()) == pytest.approx(expected_value)
    assert (
        np.max(np.abs(phase_t.grad.numpy() - expected_gradient))
        < 1e-10
    )


def test_torch_backend_accepts_structured_objective():
    n, oversample = 12, 2
    amp = make_aperture(n, radius_px=5)
    target, _, _ = square_lattice_target(
        24,
        4,
        n_spots=2,
    )
    phase = design_cgh(
        target,
        amp,
        oversample,
        objective=ObjectiveSpec(base="RSS"),
        backend="torch",
        iters=2,
    )
    assert phase.shape == amp.shape
    assert np.all(np.isfinite(phase))


def test_slmsuite_adapter_restores_supplied_incident_power():
    from foitweezers.losses import _SlmsuiteObjective

    n, oversample = 8, 2
    amp = 3.5 * make_aperture(n, radius_px=3)
    target, _, _ = square_lattice_target(
        16,
        4,
        n_spots=2,
    )
    prepared = prepare_objective(
        ObjectiveSpec(base="RSS"),
        target,
        amp,
        oversample,
        "centered",
    )
    normalized_intensity = np.random.default_rng(4).random(
        target.shape
    )
    normalized_intensity /= normalized_intensity.sum()
    farfield = torch.sqrt(
        torch.as_tensor(
            normalized_intensity,
            dtype=torch.float64,
        )
    ).to(torch.complex128)
    expected, _ = prepared.value_and_dfdI(
        normalized_intensity * prepared.incident_power
    )
    actual = _SlmsuiteObjective(prepared)(farfield, None)
    assert float(actual.detach()) == pytest.approx(expected)


@pytest.mark.parametrize("efficiency_weight", [0.0, 0.25])
def test_slmsuite_accepts_structured_objective(efficiency_weight):
    pytest.importorskip("slmsuite")
    n, oversample = 8, 2
    amp = make_aperture(n, radius_px=3)
    target, positions, _ = square_lattice_target(
        16,
        4,
        n_spots=2,
    )
    regions = build_target_regions(
        target.shape,
        positions,
        SpotAperture(2.0, 1.0, 1.0, "fixture"),
        2.0,
        PatternROI((2.0, 14.0, 2.0, 14.0)),
    )
    phase = design_cgh(
        target,
        amp,
        oversample,
        objective=ObjectiveSpec(
            base="RSS",
            regions=regions,
            efficiency_weight=efficiency_weight,
        ),
        backend="slmsuite",
        iters=1,
    )
    assert phase.shape == amp.shape
    assert np.all(np.isfinite(phase))
