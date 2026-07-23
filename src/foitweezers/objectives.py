"""Prepared efficiency-aware objectives and sparse target-region geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import curve_fit

from .forward import reproduce_intensity

Ordering = Literal["natural", "centered"]


def _validated_oversample(oversample: int) -> int:
    if (
        isinstance(oversample, (bool, np.bool_))
        or not isinstance(oversample, (int, np.integer))
        or int(oversample) < 1
    ):
        raise ValueError("oversample must be an integer >= 1")
    return int(oversample)


def _validated_incident_amplitude(amp: np.ndarray) -> np.ndarray:
    raw = np.asarray(amp)
    if (
        raw.ndim != 2
        or raw.shape[0] != raw.shape[1]
        or not np.isrealobj(raw)
    ):
        raise ValueError("incident amplitude must be a real square 2-D array")
    values = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(
            "incident amplitude must contain finite nonnegative values"
        )
    return values


@dataclass(frozen=True)
class SpotAperture:
    w0_px: float
    w0_over_rA: float
    half_width_px: float
    fit_method: str
    fit_nrmse: float | None = None
    fit_r2: float | None = None
    fit_width_bound_fraction: float | None = None
    fit_parameters: tuple[float, ...] | None = None
    fit_bounds: tuple[
        tuple[float, ...],
        tuple[float, ...],
    ] | None = None

    def __post_init__(self):
        values = (self.w0_px, self.w0_over_rA, self.half_width_px)
        if (
            not all(np.isfinite(value) and value > 0 for value in values)
            or not np.isclose(
                self.half_width_px,
                self.w0_px / 2.0,
                rtol=1e-12,
                atol=0.0,
            )
        ):
            raise ValueError(
                "Spot aperture widths must be finite, positive, and consistent"
            )
        if not isinstance(self.fit_method, str) or not self.fit_method:
            raise ValueError("Spot aperture fit_method must be nonempty")

    def scaled(self, factor: float) -> "SpotAperture":
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("spot-aperture scale must be positive")
        return SpotAperture(
            w0_px=self.w0_px * factor,
            w0_over_rA=self.w0_over_rA * factor,
            half_width_px=self.half_width_px * factor,
            fit_method=f"{self.fit_method}; width scale={factor:g}",
            fit_nrmse=self.fit_nrmse,
            fit_r2=self.fit_r2,
            fit_width_bound_fraction=self.fit_width_bound_fraction,
            fit_parameters=self.fit_parameters,
            fit_bounds=self.fit_bounds,
        )


@dataclass(frozen=True)
class PatternROI:
    bounds: tuple[float, float, float, float]

    def __post_init__(self):
        if len(self.bounds) != 4 or not np.all(np.isfinite(self.bounds)):
            raise ValueError(
                "Pattern ROI bounds must contain four finite values"
            )
        top, bottom, left, right = self.bounds
        if top > bottom or left > right:
            raise ValueError("Pattern ROI bounds must be ordered")


@dataclass(frozen=True)
class TargetRegions:
    shape: tuple[int, int]
    positions: tuple[tuple[int, int], ...]
    pattern_indices_centered: np.ndarray
    spot_indices_centered: np.ndarray
    spot_labels: np.ndarray
    guard_indices_centered: np.ndarray
    spot_aperture: SpotAperture
    guard_radius_px: float
    pattern_roi: PatternROI

    def __post_init__(self):
        if len(self.shape) != 2 or min(self.shape) <= 0:
            raise ValueError(
                "far-field shape must contain two positive dimensions"
            )
        if any(
            len(position) != 2
            or any(
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                for value in position
            )
            for position in self.positions
        ):
            raise ValueError(
                "target positions must contain integer row/column pairs"
            )
        positions = tuple(
            (int(row), int(col)) for row, col in self.positions
        )
        if not positions or len(set(positions)) != len(positions):
            raise ValueError("target positions must be nonempty and unique")
        if any(
            not (0 <= row < self.shape[0] and 0 <= col < self.shape[1])
            for row, col in positions
        ):
            raise ValueError("target position is outside shape bounds")

        arrays = {}
        size = int(np.prod(self.shape))
        for name in (
            "pattern_indices_centered",
            "spot_indices_centered",
            "guard_indices_centered",
        ):
            raw_values = np.asarray(getattr(self, name))
            if raw_values.ndim != 1 or not np.issubdtype(
                raw_values.dtype,
                np.integer,
            ):
                raise ValueError(
                    f"{name} must be a one-dimensional integer array"
                )
            values = np.array(raw_values, dtype=np.int64, copy=True)
            if values.size and (
                values[0] < 0
                or values[-1] >= size
                or np.any(values[1:] <= values[:-1])
            ):
                raise ValueError(
                    f"{name} must be sorted, unique, and in bounds"
                )
            values.flags.writeable = False
            arrays[name] = values

        raw_labels = np.asarray(self.spot_labels)
        if raw_labels.ndim != 1 or not np.issubdtype(
            raw_labels.dtype,
            np.integer,
        ):
            raise ValueError(
                "spot labels must be a one-dimensional integer array"
            )
        labels = np.array(raw_labels, dtype=np.int64, copy=True)
        if labels.shape != arrays["spot_indices_centered"].shape:
            raise ValueError(
                "spot labels must align with Spot-union indices"
            )
        if (
            labels.size == 0
            or labels.min() < 0
            or labels.max() >= len(positions)
            or set(labels.tolist()) != set(range(len(positions)))
        ):
            raise ValueError("spot labels must form a complete Spot partition")
        if np.intersect1d(
            arrays["spot_indices_centered"],
            arrays["guard_indices_centered"],
            assume_unique=True,
        ).size:
            raise ValueError("Spot and Guard regions must be disjoint")
        if arrays["pattern_indices_centered"].size == 0:
            raise ValueError("Pattern ROI indices must be nonempty")
        if not np.isfinite(self.guard_radius_px) or self.guard_radius_px <= 0:
            raise ValueError("Guard radius must be finite and positive")
        top, bottom, left, right = self.pattern_roi.bounds
        if (
            top < 0
            or bottom > self.shape[0] - 1
            or left < 0
            or right > self.shape[1] - 1
        ):
            raise ValueError(
                "Pattern ROI bounds must lie inside far-field shape"
            )
        labels.flags.writeable = False

        object.__setattr__(self, "positions", positions)
        for name, values in arrays.items():
            object.__setattr__(self, name, values)
        object.__setattr__(self, "spot_labels", labels)

    @property
    def n_spots(self) -> int:
        return len(self.positions)

    def indices(self, name: str, ordering: Ordering) -> np.ndarray:
        centered = {
            "pattern": self.pattern_indices_centered,
            "spot": self.spot_indices_centered,
            "guard": self.guard_indices_centered,
        }[name]
        if ordering == "centered":
            return centered
        if ordering == "natural":
            return centered_flat_to_natural(centered, self.shape)
        raise ValueError(f"unknown ordering {ordering!r}")


def centered_flat_to_natural(
    indices: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    rows, cols = np.unravel_index(
        np.asarray(indices, dtype=np.int64), shape
    )
    rows = (rows - shape[0] // 2) % shape[0]
    cols = (cols - shape[1] // 2) % shape[1]
    return np.ravel_multi_index((rows, cols), shape).astype(np.int64)


def _gaussian2d(coords, amplitude, row0, col0, w0, offset):
    rows, cols = coords
    radius2 = (rows - row0) ** 2 + (cols - col0) ** 2
    return offset + amplitude * np.exp(-2.0 * radius2 / (w0 * w0))


def _airy_radius_px(amp: np.ndarray, oversample: int) -> float:
    rows, cols = np.nonzero(np.asarray(amp) != 0)
    if rows.size == 0:
        raise ValueError("incident amplitude has empty support")
    center = (
        (amp.shape[0] - 1) / 2.0,
        (amp.shape[1] - 1) / 2.0,
    )
    radius = np.max(np.hypot(rows - center[0], cols - center[1]))
    return 1.22 * amp.shape[0] * oversample / (2.0 * radius)


def calibrate_spot_aperture(
    amp: np.ndarray,
    oversample: int,
) -> SpotAperture:
    amp = _validated_incident_amplitude(amp)
    oversample = _validated_oversample(oversample)
    intensity = reproduce_intensity(
        np.zeros_like(amp),
        amp,
        oversample,
        shift=True,
    )
    airy = _airy_radius_px(amp, oversample)
    center = np.unravel_index(np.argmax(intensity), intensity.shape)
    radius = int(np.ceil(2.0 * airy))
    r0 = max(0, center[0] - radius)
    r1 = min(intensity.shape[0], center[0] + radius + 1)
    c0 = max(0, center[1] - radius)
    c1 = min(intensity.shape[1], center[1] + radius + 1)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    data = intensity[r0:r1, c0:c1]
    guess = (
        float(data.max() - data.min()),
        float(center[0]),
        float(center[1]),
        float(airy),
        float(data.min()),
    )
    bounds = (
        (0.0, r0, c0, np.finfo(float).eps, 0.0),
        (np.inf, r1, c1, 4.0 * airy, np.inf),
    )
    fitted, _ = curve_fit(
        _gaussian2d,
        (rows.ravel(), cols.ravel()),
        data.ravel(),
        p0=guess,
        bounds=bounds,
        maxfev=20_000,
    )
    w0 = float(fitted[3])
    predicted = _gaussian2d((rows, cols), *fitted)
    residual_sum = float(np.sum((predicted - data) ** 2))
    peak_range = float(data.max() - data.min())
    if peak_range <= 0:
        raise ValueError(
            "single-spot calibration has zero intensity range"
        )
    fit_nrmse = float(
        np.sqrt(np.mean((predicted - data) ** 2)) / peak_range
    )
    centered_sum = float(np.sum((data - data.mean()) ** 2))
    fit_r2 = (
        1.0 - residual_sum / centered_sum
        if centered_sum > 0
        else float("-inf")
    )
    width_lower = float(bounds[0][3])
    width_upper = float(bounds[1][3])
    width_fraction = (
        (w0 - width_lower) / (width_upper - width_lower)
    )
    if (
        not np.isfinite(w0)
        or w0 <= 0
        or not np.isfinite(fit_nrmse)
        or fit_nrmse > 0.01
        or not 0.01 < width_fraction < 0.99
    ):
        raise ValueError(
            "single-spot Gaussian calibration failed fit-quality gates"
        )
    return SpotAperture(
        w0_px=w0,
        w0_over_rA=w0 / airy,
        half_width_px=w0 / 2.0,
        fit_method="2-D intensity fit: offset + A exp(-2 r^2 / w0^2)",
        fit_nrmse=fit_nrmse,
        fit_r2=fit_r2,
        fit_width_bound_fraction=width_fraction,
        fit_parameters=tuple(float(value) for value in fitted),
        fit_bounds=(
            tuple(float(value) for value in bounds[0]),
            tuple(float(value) for value in bounds[1]),
        ),
    )


def build_pattern_roi(
    shape: tuple[int, int],
    positions: Sequence[tuple[int, int]],
    margin_px: float,
) -> PatternROI:
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError(
            "far-field shape must contain two positive dimensions"
        )
    if not np.isfinite(margin_px) or margin_px < 0:
        raise ValueError(
            "Pattern ROI margin must be finite and nonnegative"
        )
    if any(
        len(position) != 2
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in position
        )
        for position in positions
    ):
        raise ValueError(
            "target positions must contain integer row/column pairs"
        )
    rows = [position[0] for position in positions]
    cols = [position[1] for position in positions]
    if not rows:
        raise ValueError("at least one target position is required")
    return PatternROI(
        (
            max(0.0, min(rows) - margin_px),
            min(shape[0] - 1.0, max(rows) + margin_px),
            max(0.0, min(cols) - margin_px),
            min(shape[1] - 1.0, max(cols) + margin_px),
        )
    )


def build_target_regions(
    shape: tuple[int, int],
    positions: Sequence[tuple[int, int]],
    spot_aperture: SpotAperture,
    guard_radius_px: float,
    pattern_roi: PatternROI,
) -> TargetRegions:
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError(
            "far-field shape must contain two positive dimensions"
        )
    positions = tuple(positions)
    if any(
        len(position) != 2
        or any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            for value in position
        )
        for position in positions
    ):
        raise ValueError(
            "target positions must contain integer row/column pairs"
        )
    positions = tuple((int(row), int(col)) for row, col in positions)
    if not positions:
        raise ValueError("at least one target position is required")
    if len(set(positions)) != len(positions):
        raise ValueError("target positions must be unique")
    if not np.isfinite(guard_radius_px) or guard_radius_px <= 0:
        raise ValueError("Guard radius must be finite and positive")
    for row, col in positions:
        if not (0 <= row < shape[0] and 0 <= col < shape[1]):
            raise ValueError(
                f"target position {(row, col)} is outside shape bounds"
            )
    top, bottom, left, right = pattern_roi.bounds
    if (
        top < 0
        or bottom > shape[0] - 1
        or left < 0
        or right > shape[1] - 1
    ):
        raise ValueError(
            "Pattern ROI bounds must lie inside far-field shape"
        )

    owners: dict[int, tuple[float, int]] = {}
    half_width = spot_aperture.half_width_px
    for label, (row0, col0) in enumerate(positions):
        for row in range(
            max(0, int(np.ceil(row0 - half_width))),
            min(
                shape[0] - 1,
                int(np.floor(row0 + half_width)),
            )
            + 1,
        ):
            for col in range(
                max(0, int(np.ceil(col0 - half_width))),
                min(
                    shape[1] - 1,
                    int(np.floor(col0 + half_width)),
                )
                + 1,
            ):
                distance2 = float(
                    (row - row0) ** 2 + (col - col0) ** 2
                )
                flat = int(np.ravel_multi_index((row, col), shape))
                candidate = (distance2, label)
                if flat not in owners or candidate < owners[flat]:
                    owners[flat] = candidate

    spot_indices = np.asarray(sorted(owners), dtype=np.int64)
    spot_labels = np.asarray(
        [owners[index][1] for index in spot_indices],
        dtype=np.int64,
    )
    spot_set = set(owners)
    guard_set: set[int] = set()
    guard2 = guard_radius_px * guard_radius_px
    guard_extent = int(np.ceil(guard_radius_px))
    for row0, col0 in positions:
        for row in range(
            max(0, row0 - guard_extent),
            min(shape[0], row0 + guard_extent + 1),
        ):
            for col in range(
                max(0, col0 - guard_extent),
                min(shape[1], col0 + guard_extent + 1),
            ):
                if (row - row0) ** 2 + (col - col0) ** 2 <= guard2:
                    flat = int(
                        np.ravel_multi_index((row, col), shape)
                    )
                    if flat not in spot_set:
                        guard_set.add(flat)

    pattern = [
        np.ravel_multi_index((row, col), shape)
        for row in range(
            max(0, int(np.ceil(top))),
            min(shape[0] - 1, int(np.floor(bottom))) + 1,
        )
        for col in range(
            max(0, int(np.ceil(left))),
            min(shape[1] - 1, int(np.floor(right))) + 1,
        )
    ]
    if not pattern or not spot_indices.size:
        raise ValueError("Pattern ROI and Spot union must be nonempty")
    return TargetRegions(
        shape=shape,
        positions=positions,
        pattern_indices_centered=np.asarray(
            pattern,
            dtype=np.int64,
        ),
        spot_indices_centered=spot_indices,
        spot_labels=spot_labels,
        guard_indices_centered=np.asarray(
            sorted(guard_set),
            dtype=np.int64,
        ),
        spot_aperture=spot_aperture,
        guard_radius_px=float(guard_radius_px),
        pattern_roi=pattern_roi,
    )


@dataclass(frozen=True)
class ObjectiveSpec:
    base: str
    regions: TargetRegions | None = None
    efficiency_weight: float = 0.0
    imbalance_weight: float = 0.0
    guard_weight: float = 0.0
    efficiency_floor: float = 0.01


@dataclass(frozen=True)
class ObjectiveStage:
    objective: ObjectiveSpec
    iterations: int

    def __post_init__(self):
        if self.iterations < 1:
            raise ValueError("stage iterations must be positive")


@dataclass(frozen=True)
class PreparedObjective:
    base: str | None
    target: np.ndarray
    incident_power: float
    shape: tuple[int, int]
    ordering: Ordering
    spot_indices: np.ndarray
    spot_labels: np.ndarray
    guard_indices: np.ndarray
    efficiency_weight: float
    imbalance_weight: float
    guard_weight: float
    efficiency_floor: float
    point_only: bool = False

    def value(self, intensity: np.ndarray) -> float:
        return self._evaluate_intensity(
            intensity,
            with_derivative=False,
        )[0]

    def value_and_dfdI(self, intensity: np.ndarray):
        return self._evaluate_intensity(
            intensity,
            with_derivative=True,
        )

    def _evaluate_intensity(self, intensity, with_derivative):
        intensity = np.asarray(intensity, dtype=np.float64)
        if intensity.shape != self.shape:
            raise ValueError(
                f"intensity shape {intensity.shape} does not match "
                f"{self.shape}"
            )
        if not np.all(np.isfinite(intensity)):
            raise ValueError("intensity must contain finite values")
        if self.point_only:
            return (
                -float(np.sum(self.target * intensity))
                / self.incident_power,
                (
                    -self.target / self.incident_power
                    if with_derivative
                    else None
                ),
            )
        derivative = (
            np.zeros_like(intensity) if with_derivative else None
        )
        if self.base == "FOI":
            intensity_norm = np.linalg.norm(intensity)
            if intensity_norm == 0:
                raise ValueError("FOI intensity norm must be nonzero")
            normalized_intensity = intensity / intensity_norm
            value = -float(
                np.sum(normalized_intensity * self.target)
            )
            if with_derivative:
                derivative += (
                    -self.target - value * normalized_intensity
                ) / intensity_norm
        else:
            difference = intensity / self.incident_power - self.target
            value = float(np.sum(difference * difference))
            if with_derivative:
                derivative += 2.0 * difference / self.incident_power

        flat_intensity = intensity.ravel()
        flat_derivative = (
            derivative.ravel() if with_derivative else None
        )
        if self.efficiency_weight:
            trap_efficiency = (
                np.sum(flat_intensity[self.spot_indices])
                / self.incident_power
            )
            value -= self.efficiency_weight * trap_efficiency
            if with_derivative:
                flat_derivative[self.spot_indices] -= (
                    self.efficiency_weight / self.incident_power
                )
        if self.imbalance_weight:
            powers = (
                np.bincount(
                    self.spot_labels,
                    weights=flat_intensity[self.spot_indices],
                    minlength=int(self.spot_labels.max()) + 1,
                )
                / self.incident_power
            )
            trap_efficiency = float(np.sum(powers))
            residual = powers - trap_efficiency / powers.size
            squared = float(np.sum(residual * residual))
            denominator = trap_efficiency + self.efficiency_floor
            imbalance = (
                powers.size * squared / (denominator * denominator)
            )
            value += self.imbalance_weight * imbalance
            if with_derivative:
                derivative_by_spot = (
                    2.0
                    * powers.size
                    * (residual * denominator - squared)
                    / denominator**3
                )
                flat_derivative[self.spot_indices] += (
                    self.imbalance_weight
                    * derivative_by_spot[self.spot_labels]
                    / self.incident_power
                )
        if self.guard_weight:
            value += (
                self.guard_weight
                * np.sum(flat_intensity[self.guard_indices])
                / self.incident_power
            )
            if with_derivative:
                flat_derivative[self.guard_indices] += (
                    self.guard_weight / self.incident_power
                )
        if not np.isfinite(value):
            raise ValueError("objective value must be finite")
        return value, derivative


def prepare_objective(
    spec: ObjectiveSpec,
    target_centered: np.ndarray,
    amp: np.ndarray,
    oversample: int,
    ordering: Ordering,
) -> PreparedObjective:
    if spec.base not in {"FOI", "RSS"}:
        raise ValueError("objective base must be 'FOI' or 'RSS'")
    if ordering not in {"natural", "centered"}:
        raise ValueError(f"unknown ordering {ordering!r}")
    oversample = _validated_oversample(oversample)
    weights = (
        spec.efficiency_weight,
        spec.imbalance_weight,
        spec.guard_weight,
    )
    if any(not np.isfinite(weight) for weight in weights):
        raise ValueError("objective weights must be finite")
    if any(weight < 0 for weight in weights):
        raise ValueError("objective weights must be nonnegative")
    if not np.isfinite(spec.efficiency_floor):
        raise ValueError("efficiency_floor must be finite")
    if spec.efficiency_floor <= 0:
        raise ValueError("efficiency_floor must be positive")
    if any(weights) and spec.regions is None:
        raise ValueError("nonzero optional weights require regions")
    amp = _validated_incident_amplitude(amp)
    shape = (amp.shape[0] * oversample,) * 2
    raw_target = np.asarray(target_centered)
    if not np.isrealobj(raw_target):
        raise ValueError("target intensity must be real")
    target = np.asarray(raw_target, dtype=np.float64)
    if target.shape != shape:
        raise ValueError(
            f"target shape {target.shape} does not match {shape}"
        )
    if (
        not np.all(np.isfinite(target))
        or np.any(target < 0)
        or not np.any(target > 0)
    ):
        raise ValueError(
            "target intensity must be finite, nonnegative, and nonzero"
        )
    if spec.regions is not None and spec.regions.shape != shape:
        raise ValueError(
            "region shape does not match far-field shape"
        )
    if (
        spec.guard_weight
        and spec.regions is not None
        and spec.regions.guard_indices_centered.size == 0
    ):
        raise ValueError(
            "nonzero guard_weight requires a nonempty Guard region"
        )
    if spec.imbalance_weight:
        region_target_masses = np.bincount(
            spec.regions.spot_labels,
            weights=target.ravel()[
                spec.regions.spot_indices_centered
            ],
            minlength=spec.regions.n_spots,
        )
        if (
            np.any(region_target_masses <= 0)
            or not np.allclose(
                region_target_masses,
                region_target_masses[0],
                rtol=1e-12,
                atol=0.0,
            )
        ):
            raise ValueError(
                "Spot imbalance requires equal target mass in every "
                "Spot region"
            )
    incident_power = float(np.sum(np.abs(amp) ** 2))
    if not np.isfinite(incident_power) or incident_power <= 0:
        raise ValueError(
            "incident power must be positive and finite"
        )
    target = (
        np.fft.ifftshift(target)
        if ordering == "natural"
        else target.copy()
    )
    if spec.base == "FOI":
        norm = float(np.linalg.norm(target))
        target /= norm
    else:
        total = float(np.sum(target))
        target /= total
    target.flags.writeable = False
    regions = spec.regions
    empty = np.empty(0, dtype=np.int64)
    empty.flags.writeable = False
    return PreparedObjective(
        base=spec.base,
        target=target,
        incident_power=incident_power,
        shape=shape,
        ordering=ordering,
        spot_indices=(
            regions.indices("spot", ordering)
            if regions is not None
            else empty
        ),
        spot_labels=(
            regions.spot_labels if regions is not None else empty
        ),
        guard_indices=(
            regions.indices("guard", ordering)
            if regions is not None
            else empty
        ),
        efficiency_weight=spec.efficiency_weight,
        imbalance_weight=spec.imbalance_weight,
        guard_weight=spec.guard_weight,
        efficiency_floor=spec.efficiency_floor,
    )


def _prepare_point_ablation(
    target_centered: np.ndarray,
    amp: np.ndarray,
    oversample: int,
    ordering: Ordering,
) -> PreparedObjective:
    prepared = prepare_objective(
        ObjectiveSpec(base="RSS"),
        target_centered,
        amp,
        oversample,
        ordering,
    )
    return PreparedObjective(
        base=None,
        target=prepared.target,
        incident_power=prepared.incident_power,
        shape=prepared.shape,
        ordering=prepared.ordering,
        spot_indices=prepared.spot_indices,
        spot_labels=prepared.spot_labels,
        guard_indices=prepared.guard_indices,
        efficiency_weight=0.0,
        imbalance_weight=0.0,
        guard_weight=0.0,
        efficiency_floor=prepared.efficiency_floor,
        point_only=True,
    )


try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None


if torch is not None:

    class TorchObjective(torch.nn.Module):
        """Device-local Torch adapter for a :class:`PreparedObjective`."""

        def __init__(self, prepared: PreparedObjective):
            super().__init__()
            self.prepared = prepared
            self.register_buffer(
                "target",
                torch.as_tensor(
                    np.array(prepared.target, copy=True),
                    dtype=torch.float64,
                ),
            )
            self.register_buffer(
                "spot_indices",
                torch.as_tensor(
                    np.array(prepared.spot_indices, copy=True),
                    dtype=torch.long,
                ),
            )
            self.register_buffer(
                "spot_labels",
                torch.as_tensor(
                    np.array(prepared.spot_labels, copy=True),
                    dtype=torch.long,
                ),
            )
            self.register_buffer(
                "guard_indices",
                torch.as_tensor(
                    np.array(prepared.guard_indices, copy=True),
                    dtype=torch.long,
                ),
            )

        def forward(self, intensity):
            if self.target.device != intensity.device:
                raise RuntimeError(
                    "TorchObjective must be moved to the intensity "
                    "device once"
                )
            target = self.target
            if self.prepared.point_only:
                return (
                    -torch.sum(target * intensity)
                    / self.prepared.incident_power
                )
            if self.prepared.base == "FOI":
                value = -torch.sum(
                    intensity
                    / torch.linalg.vector_norm(intensity)
                    * target
                )
            else:
                difference = (
                    intensity / self.prepared.incident_power
                    - target
                )
                value = torch.sum(difference * difference)
            flat = intensity.reshape(-1)
            spot_indices = self.spot_indices
            if self.prepared.efficiency_weight:
                value = value - self.prepared.efficiency_weight * (
                    torch.sum(flat[spot_indices])
                    / self.prepared.incident_power
                )
            if self.prepared.imbalance_weight:
                labels = self.spot_labels
                powers = torch.zeros(
                    int(labels.max()) + 1,
                    dtype=intensity.dtype,
                    device=intensity.device,
                ).scatter_add(
                    0,
                    labels,
                    flat[spot_indices],
                )
                powers = powers / self.prepared.incident_power
                efficiency = torch.sum(powers)
                residual = powers - efficiency / powers.numel()
                imbalance = (
                    powers.numel()
                    * torch.sum(residual * residual)
                    / (
                        efficiency
                        + self.prepared.efficiency_floor
                    )
                    ** 2
                )
                value = (
                    value
                    + self.prepared.imbalance_weight * imbalance
                )
            if self.prepared.guard_weight:
                value = value + self.prepared.guard_weight * (
                    torch.sum(flat[self.guard_indices])
                    / self.prepared.incident_power
                )
            return value

else:
    TorchObjective = None
