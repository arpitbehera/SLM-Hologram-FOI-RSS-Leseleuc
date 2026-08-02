"""Pure protocol and statistics for efficiency-objective benchmarks."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Iterable, Mapping, Sequence

import numpy as np

from .design import _design_scipy, design_cgh, initial_phase
from .forward import make_aperture, reproduce_intensity
from .metrics import (
    evaluate,
    evaluate_objective_metrics,
)
from .objectives import (
    ObjectiveSpec,
    ObjectiveStage,
    PatternROI,
    SpotAperture,
    TargetRegions,
    _prepare_point_ablation,
    build_pattern_roi,
    build_target_regions,
    calibrate_spot_aperture,
)
from .targets import (
    square_lattice_target,
    triangular_lattice_target,
)

BOOTSTRAP_SEED = 20260722
COSINE_MARGIN = 0.01
UNIFORMITY_MARGIN = 0.01
VP_MARGIN = 0.02
_AUTO_RESOURCE = object()


def _peak_cpu_bytes(
    resource_module=_AUTO_RESOURCE,
    platform_name=None,
):
    if resource_module is _AUTO_RESOURCE:
        try:
            import resource as resource_module
        except ImportError:
            return 0
    if resource_module is None:
        return 0
    maximum = resource_module.getrusage(
        resource_module.RUSAGE_SELF
    ).ru_maxrss
    if platform_name is None:
        platform_name = sys.platform
    scale = 1 if platform_name == "darwin" else 1024
    return int(maximum * scale)


@dataclass(frozen=True)
class ObjectiveCandidate:
    identity: str
    label: str
    objective: ObjectiveSpec | None = None
    stages: tuple[ObjectiveStage, ...] = ()
    point_ablation: bool = False
    selectable: bool = True

    def __post_init__(self):
        if not self.identity or not self.label:
            raise ValueError(
                "candidate identity and label must be nonempty"
            )
        modes = sum(
            (
                self.objective is not None,
                bool(self.stages),
                self.point_ablation,
            )
        )
        if modes != 1:
            raise ValueError(
                "candidate must declare exactly one objective mode"
            )


@dataclass(frozen=True)
class BenchmarkCase:
    phase: str
    scenario: str
    n: int
    oversample: int
    lattice: str
    square_side: int | None
    triangular_radius: int | None
    site_count: int
    nominal_spacing: float
    spacing_int: int
    resolved_spacing: float
    seed: int
    iterations: int
    candidate: ObjectiveCandidate

    def __post_init__(self):
        if self.phase not in {"screening", "confirmation"}:
            raise ValueError(
                "benchmark phase must be screening or confirmation"
            )
        if self.n < 1 or self.oversample < 1:
            raise ValueError(
                "benchmark dimensions must be positive"
            )
        if self.lattice == "square":
            if (
                self.square_side is None
                or self.square_side < 1
                or self.triangular_radius is not None
            ):
                raise ValueError(
                    "square geometry requires square_side only"
                )
            expected_sites = self.square_side**2
        elif self.lattice == "triangular":
            if (
                self.triangular_radius is None
                or self.triangular_radius < 0
                or self.square_side is not None
            ):
                raise ValueError(
                    "triangular geometry requires "
                    "triangular_radius only"
                )
            radius = self.triangular_radius
            expected_sites = 1 + 3 * radius * (radius + 1)
        else:
            raise ValueError(
                "lattice must be square or triangular"
            )
        if self.site_count != expected_sites:
            raise ValueError(
                "site_count does not match declared geometry"
            )
        if (
            not np.isfinite(self.nominal_spacing)
            or self.nominal_spacing <= 0
            or self.spacing_int < 1
            or not np.isfinite(self.resolved_spacing)
            or self.resolved_spacing <= 0
        ):
            raise ValueError(
                "benchmark spacing must be finite and positive"
            )
        expected_spacing = self.spacing_int / self.oversample
        if not np.isclose(
            self.resolved_spacing,
            expected_spacing,
            rtol=0.0,
            atol=1e-15,
        ):
            raise ValueError(
                "resolved spacing must equal spacing_int / oversample"
            )
        if self.iterations < 0:
            raise ValueError(
                "benchmark iterations must be nonnegative"
            )


@dataclass(frozen=True)
class ResolvedBenchmarkCase:
    case: BenchmarkCase
    amplitude: np.ndarray
    target: np.ndarray
    positions: tuple[tuple[int, int], ...]
    calibration_id: str
    geometry_id: str
    phase0: np.ndarray
    phase0_checksum: str
    primary_regions: TargetRegions
    spot_75_regions: TargetRegions
    spot_125_regions: TargetRegions
    guard_75_regions: TargetRegions
    guard_125_regions: TargetRegions


@dataclass(frozen=True)
class ResolvedProtocol:
    cases: tuple[ResolvedBenchmarkCase, ...]
    calibrations: Mapping[str, Mapping[str, object]]
    geometries: Mapping[str, Mapping[str, object]]


def _weight_label(value: float) -> str:
    return f"{value:g}"


def screening_candidates() -> tuple[ObjectiveCandidate, ...]:
    candidates = [
        ObjectiveCandidate(
            identity="FOI",
            label="Native FOI",
            objective=ObjectiveSpec(base="FOI"),
            selectable=False,
        ),
        ObjectiveCandidate(
            identity="RSS",
            label="Native RSS",
            objective=ObjectiveSpec(base="RSS"),
            selectable=False,
        ),
        ObjectiveCandidate(
            identity="POINT",
            label="Target-point overlap",
            point_ablation=True,
            selectable=False,
        ),
    ]
    for efficiency_weight in (0.05, 0.1, 0.25, 0.5, 1.0):
        weight = _weight_label(efficiency_weight)
        candidates.append(
            ObjectiveCandidate(
                identity=f"EFOI-{weight}",
                label=f"EFOI λη={weight}",
                objective=ObjectiveSpec(
                    base="FOI",
                    efficiency_weight=efficiency_weight,
                ),
            )
        )
    for imbalance_weight in (0.0, 0.01, 0.05):
        for guard_weight in (0.0, 0.05, 0.1):
            if imbalance_weight == 0 and guard_weight == 0:
                continue
            imbalance = _weight_label(imbalance_weight)
            guard = _weight_label(guard_weight)
            candidates.append(
                ObjectiveCandidate(
                    identity=(
                        f"MULTI-0.25-{imbalance}-{guard}"
                    ),
                    label=(
                        "MULTI "
                        f"λη=0.25 λu={imbalance} λb={guard}"
                    ),
                    objective=ObjectiveSpec(
                        base="FOI",
                        efficiency_weight=0.25,
                        imbalance_weight=imbalance_weight,
                        guard_weight=guard_weight,
                    ),
                )
            )
    candidates.append(
        ObjectiveCandidate(
            identity="RSS20-EFOI-0.25-40",
            label="20 RSS + 40 EFOI λη=0.25",
            stages=(
                ObjectiveStage(
                    ObjectiveSpec(base="RSS"),
                    iterations=20,
                ),
                ObjectiveStage(
                    ObjectiveSpec(
                        base="FOI",
                        efficiency_weight=0.25,
                    ),
                    iterations=40,
                ),
            ),
        )
    )
    identities = [candidate.identity for candidate in candidates]
    if len(set(identities)) != len(identities):
        raise ValueError(
            "screening candidate compositions must be unique"
        )
    return tuple(candidates)


def _resolved_spacing(
    nominal_spacing: float,
    oversample: int,
) -> tuple[int, float]:
    spacing_int = round(nominal_spacing * oversample)
    if spacing_int < 1:
        raise ValueError(
            "nominal spacing resolves below one fine-grid pixel"
        )
    return spacing_int, spacing_int / oversample


def _scenario_identity(
    lattice: str,
    site_count: int,
    nominal_spacing: float,
    resolved_spacing: float,
    n: int,
    oversample: int,
) -> str:
    return (
        f"{lattice}-{site_count}-"
        f"nominal{nominal_spacing:g}-"
        f"resolved{resolved_spacing:g}-"
        f"n{n}-ov{oversample}"
    )


def _make_case(
    *,
    phase: str,
    n: int,
    oversample: int,
    lattice: str,
    square_side: int | None,
    triangular_radius: int | None,
    nominal_spacing: float,
    seed: int,
    iterations: int,
    candidate: ObjectiveCandidate,
) -> BenchmarkCase:
    if lattice == "square":
        if square_side is None:
            raise ValueError(
                "square case requires square_side"
            )
        site_count = square_side**2
    else:
        if triangular_radius is None:
            raise ValueError(
                "triangular case requires triangular_radius"
            )
        site_count = (
            1
            + 3
            * triangular_radius
            * (triangular_radius + 1)
        )
    spacing_int, resolved_spacing = _resolved_spacing(
        nominal_spacing,
        oversample,
    )
    scenario = _scenario_identity(
        lattice,
        site_count,
        nominal_spacing,
        resolved_spacing,
        n,
        oversample,
    )
    return BenchmarkCase(
        phase=phase,
        scenario=scenario,
        n=n,
        oversample=oversample,
        lattice=lattice,
        square_side=square_side,
        triangular_radius=triangular_radius,
        site_count=site_count,
        nominal_spacing=nominal_spacing,
        spacing_int=spacing_int,
        resolved_spacing=resolved_spacing,
        seed=seed,
        iterations=iterations,
        candidate=candidate,
    )


def screening_cases() -> tuple[BenchmarkCase, ...]:
    candidates = screening_candidates()
    return tuple(
        _make_case(
            phase="screening",
            n=48,
            oversample=4,
            lattice="square",
            square_side=square_side,
            triangular_radius=None,
            nominal_spacing=spacing,
            seed=seed,
            iterations=60,
            candidate=candidate,
        )
        for square_side, spacing, seed, candidate in product(
            (3, 5, 7),
            (1.6, 1.8, 2.5),
            range(3),
            candidates,
        )
    )


def _confirmation_geometry():
    return (
        ("square", 5, None, 1.6),
        ("square", 5, None, 1.8),
        ("square", 5, None, 2.5),
        ("square", 7, None, 1.8),
        ("triangular", None, 2, 1.8),
    )


def confirmation_cases(
    selected: Sequence[str],
) -> tuple[BenchmarkCase, ...]:
    selected = tuple(selected)
    if len(selected) > 3:
        raise ValueError(
            "confirmation accepts at most three selected candidates"
        )
    if len(set(selected)) != len(selected):
        raise ValueError(
            "selected candidate identities must be unique"
        )
    by_identity = {
        candidate.identity: candidate
        for candidate in screening_candidates()
    }
    invalid = [
        identity
        for identity in selected
        if identity not in by_identity
        or not by_identity[identity].selectable
    ]
    if invalid:
        raise ValueError(
            f"unknown or nonselectable candidates: {invalid}"
        )
    candidates = (
        by_identity["FOI"],
        by_identity["RSS"],
        *(by_identity[identity] for identity in selected),
    )
    cases = []
    for (
        lattice,
        square_side,
        triangular_radius,
        spacing,
    ) in _confirmation_geometry():
        for seed in range(100, 120):
            for candidate in candidates:
                cases.append(
                    _make_case(
                        phase="confirmation",
                        n=96,
                        oversample=6,
                        lattice=lattice,
                        square_side=square_side,
                        triangular_radius=triangular_radius,
                        nominal_spacing=spacing,
                        seed=seed,
                        iterations=120,
                        candidate=candidate,
                    )
                )
    return tuple(cases)


def tiny_screening_cases() -> tuple[BenchmarkCase, ...]:
    return tuple(
        _make_case(
            phase="screening",
            n=16,
            oversample=2,
            lattice="square",
            square_side=2,
            triangular_radius=None,
            nominal_spacing=1.8,
            seed=0,
            iterations=2,
            candidate=candidate,
        )
        for candidate in screening_candidates()
    )


def tiny_confirmation_cases(
    selected: Sequence[str],
) -> tuple[BenchmarkCase, ...]:
    selected = tuple(selected)
    if len(selected) > 3:
        raise ValueError(
            "confirmation accepts at most three selected candidates"
        )
    by_identity = {
        candidate.identity: candidate
        for candidate in screening_candidates()
    }
    if any(
        identity not in by_identity
        or not by_identity[identity].selectable
        for identity in selected
    ):
        raise ValueError(
            "tiny confirmation received invalid candidate"
        )
    candidates = (
        by_identity["FOI"],
        by_identity["RSS"],
        *(by_identity[identity] for identity in selected),
    )
    return tuple(
        _make_case(
            phase="confirmation",
            n=16,
            oversample=2,
            lattice="square",
            square_side=2,
            triangular_radius=None,
            nominal_spacing=1.8,
            seed=100,
            iterations=2,
            candidate=candidate,
        )
        for candidate in candidates
    )


def objective_spec_record(spec: ObjectiveSpec):
    return {
        "base": spec.base,
        "efficiency_weight": spec.efficiency_weight,
        "imbalance_weight": spec.imbalance_weight,
        "guard_weight": spec.guard_weight,
        "efficiency_floor": spec.efficiency_floor,
    }


def candidate_record(candidate: ObjectiveCandidate):
    return {
        "identity": candidate.identity,
        "label": candidate.label,
        "objective": (
            objective_spec_record(candidate.objective)
            if candidate.objective is not None
            else None
        ),
        "stages": [
            {
                "objective": objective_spec_record(
                    stage.objective
                ),
                "iterations": stage.iterations,
            }
            for stage in candidate.stages
        ],
        "point_ablation": candidate.point_ablation,
        "selectable": candidate.selectable,
    }


def benchmark_case_record(case: BenchmarkCase):
    values = asdict(case)
    values["candidate"] = candidate_record(case.candidate)
    return values


def _canonical_sha256(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _calibration_record(
    aperture: SpotAperture,
    *,
    n: int,
    oversample: int,
    illumination: str,
):
    return {
        "n": n,
        "oversample": oversample,
        "illumination": illumination,
        "w0_px": aperture.w0_px,
        "w0_over_rA": aperture.w0_over_rA,
        "half_width_px": aperture.half_width_px,
        "fit_method": aperture.fit_method,
        "fit_nrmse": aperture.fit_nrmse,
        "fit_r2": aperture.fit_r2,
        "fit_width_bound_fraction": (
            aperture.fit_width_bound_fraction
        ),
        "fit_parameters": aperture.fit_parameters,
        "fit_bounds": aperture.fit_bounds,
    }


def _target_for_case(case: BenchmarkCase):
    m = case.n * case.oversample
    if case.lattice == "square":
        target, positions, spacing_int = (
            square_lattice_target(
                m,
                case.nominal_spacing * case.oversample,
                n_spots=case.square_side,
            )
        )
    else:
        target, positions, spacing_int = (
            triangular_lattice_target(
                m,
                case.nominal_spacing * case.oversample,
                radius=case.triangular_radius,
            )
        )
    if spacing_int != case.spacing_int:
        raise ValueError(
            "resolved target spacing differs from benchmark case"
        )
    return (
        np.asarray(target, dtype=np.float64),
        tuple(positions),
    )


def _geometry_record(
    case,
    positions,
    calibration_id,
    primary,
    spot_75,
    spot_125,
    guard_75,
    guard_125,
):
    return {
        "scenario": case.scenario,
        "shape": list(primary.shape),
        "positions": [list(position) for position in positions],
        "calibration_id": calibration_id,
        "pattern_roi": list(primary.pattern_roi.bounds),
        "primary_guard_radius_px": primary.guard_radius_px,
        "primary_spot_half_width_px": (
            primary.spot_aperture.half_width_px
        ),
        "region_counts": {
            "primary_spot": int(
                primary.spot_indices_centered.size
            ),
            "primary_guard": int(
                primary.guard_indices_centered.size
            ),
            "spot_75": int(
                spot_75.spot_indices_centered.size
            ),
            "spot_125": int(
                spot_125.spot_indices_centered.size
            ),
            "guard_75": int(
                guard_75.guard_indices_centered.size
            ),
            "guard_125": int(
                guard_125.guard_indices_centered.size
            ),
        },
    }


def resolve_protocol(
    cases: Sequence[BenchmarkCase],
    *,
    illumination: str = "gaussian",
) -> ResolvedProtocol:
    cases = tuple(cases)
    if not cases:
        raise ValueError(
            "benchmark protocol must contain at least one case"
        )
    if illumination not in {"gaussian", "tophat"}:
        raise ValueError(
            "illumination must be gaussian or tophat"
        )
    amplitude_cache = {}
    calibration_cache = {}
    calibration_records = {}
    geometry_cache = {}
    geometry_records = {}
    phase_cache = {}
    resolved_cases = []

    for case in cases:
        optical_key = (
            case.n,
            case.oversample,
            illumination,
        )
        if optical_key not in amplitude_cache:
            radius = 0.45 * case.n
            amplitude = make_aperture(
                case.n,
                radius_px=radius,
                profile=illumination,
                gauss_radius_px=(
                    radius
                    if illumination == "gaussian"
                    else None
                ),
            )
            amplitude = np.asarray(
                amplitude,
                dtype=np.float64,
            )
            amplitude.flags.writeable = False
            aperture = calibrate_spot_aperture(
                amplitude,
                case.oversample,
            )
            record = _calibration_record(
                aperture,
                n=case.n,
                oversample=case.oversample,
                illumination=illumination,
            )
            calibration_id = (
                f"cal-{_canonical_sha256(record)[:16]}"
            )
            amplitude_cache[optical_key] = amplitude
            calibration_cache[optical_key] = (
                aperture,
                calibration_id,
            )
            calibration_records[calibration_id] = record
        amplitude = amplitude_cache[optical_key]
        aperture, calibration_id = calibration_cache[
            optical_key
        ]

        geometry_key = (
            case.scenario,
            calibration_id,
        )
        if geometry_key not in geometry_cache:
            target, positions = _target_for_case(case)
            target.flags.writeable = False
            airy_radius = (
                aperture.w0_px / aperture.w0_over_rA
            )
            pattern_roi = build_pattern_roi(
                target.shape,
                positions,
                margin_px=airy_radius,
            )
            primary = build_target_regions(
                target.shape,
                positions,
                aperture,
                airy_radius,
                pattern_roi,
            )
            spot_75 = build_target_regions(
                target.shape,
                positions,
                aperture.scaled(0.75),
                airy_radius,
                pattern_roi,
            )
            spot_125 = build_target_regions(
                target.shape,
                positions,
                aperture.scaled(1.25),
                airy_radius,
                pattern_roi,
            )
            guard_75 = build_target_regions(
                target.shape,
                positions,
                aperture,
                airy_radius * 0.75,
                pattern_roi,
            )
            guard_125 = build_target_regions(
                target.shape,
                positions,
                aperture,
                airy_radius * 1.25,
                pattern_roi,
            )
            geometry_record = _geometry_record(
                case,
                positions,
                calibration_id,
                primary,
                spot_75,
                spot_125,
                guard_75,
                guard_125,
            )
            geometry_id = (
                f"geo-{_canonical_sha256(geometry_record)[:16]}"
            )
            geometry_cache[geometry_key] = (
                target,
                positions,
                geometry_id,
                primary,
                spot_75,
                spot_125,
                guard_75,
                guard_125,
            )
            geometry_records[geometry_id] = geometry_record
        (
            target,
            positions,
            geometry_id,
            primary,
            spot_75,
            spot_125,
            guard_75,
            guard_125,
        ) = geometry_cache[geometry_key]

        phase_key = (*optical_key, case.seed)
        if phase_key not in phase_cache:
            phase0 = np.asarray(
                initial_phase(case.n, case.seed),
                dtype=np.float64,
            )
            phase0.flags.writeable = False
            phase_cache[phase_key] = (
                phase0,
                _array_sha256(phase0),
            )
        phase0, phase0_checksum = phase_cache[phase_key]
        resolved_cases.append(
            ResolvedBenchmarkCase(
                case=case,
                amplitude=amplitude,
                target=target,
                positions=positions,
                calibration_id=calibration_id,
                geometry_id=geometry_id,
                phase0=phase0,
                phase0_checksum=phase0_checksum,
                primary_regions=primary,
                spot_75_regions=spot_75,
                spot_125_regions=spot_125,
                guard_75_regions=guard_75,
                guard_125_regions=guard_125,
            )
        )
    return ResolvedProtocol(
        cases=tuple(resolved_cases),
        calibrations=calibration_records,
        geometries=geometry_records,
    )


def _with_regions(
    spec: ObjectiveSpec,
    regions: TargetRegions,
) -> ObjectiveSpec:
    return replace(spec, regions=regions)


def _scaled_stages(
    stages: Sequence[ObjectiveStage],
    total_iterations: int,
    regions: TargetRegions,
) -> tuple[ObjectiveStage, ...]:
    if total_iterations < len(stages):
        raise ValueError(
            "staged benchmark needs at least one iteration per stage"
        )
    declared_total = sum(stage.iterations for stage in stages)
    allocations = [
        max(
            1,
            int(
                round(
                    total_iterations
                    * stage.iterations
                    / declared_total
                )
            ),
        )
        for stage in stages
    ]
    allocations[-1] += total_iterations - sum(allocations)
    if allocations[-1] < 1:
        raise ValueError(
            "scaled stage allocation is not positive"
        )
    return tuple(
        ObjectiveStage(
            _with_regions(stage.objective, regions),
            iterations,
        )
        for stage, iterations in zip(stages, allocations)
    )


def run_resolved_case(
    resolved: ResolvedBenchmarkCase,
):
    case = resolved.case
    candidate = case.candidate
    amp = resolved.amplitude
    target = resolved.target
    phase0 = resolved.phase0.copy()
    start = time.perf_counter()

    if candidate.point_ablation:
        prepared = _prepare_point_ablation(
            target,
            amp,
            case.oversample,
            "natural",
        )
        phase, info = _design_scipy(
            phase0,
            amp,
            prepared,
            case.oversample,
            case.iterations,
        )
        phase = np.mod(phase, 2 * np.pi)
    elif candidate.stages:
        stages = _scaled_stages(
            candidate.stages,
            case.iterations,
            resolved.primary_regions,
        )
        phase, info = design_cgh(
            target,
            amp,
            case.oversample,
            stages=stages,
            phase0=phase0,
            backend="scipy",
            return_info=True,
        )
    else:
        objective = _with_regions(
            candidate.objective,
            resolved.primary_regions,
        )
        phase, info = design_cgh(
            target,
            amp,
            case.oversample,
            objective=objective,
            phase0=phase0,
            iters=case.iterations,
            backend="scipy",
            return_info=True,
        )

    intensity = reproduce_intensity(
        phase,
        amp,
        case.oversample,
        shift=True,
    )
    incident_power = float(np.sum(np.abs(amp) ** 2))
    primary = evaluate_objective_metrics(
        intensity,
        resolved.primary_regions,
        incident_power,
    )
    narrow = evaluate_objective_metrics(
        intensity,
        resolved.spot_75_regions,
        incident_power,
    )
    wide = evaluate_objective_metrics(
        intensity,
        resolved.spot_125_regions,
        incident_power,
    )
    guard_narrow = evaluate_objective_metrics(
        intensity,
        resolved.guard_75_regions,
        incident_power,
    )
    guard_wide = evaluate_objective_metrics(
        intensity,
        resolved.guard_125_regions,
        incident_power,
    )
    target_norm = target / np.linalg.norm(target)
    intensity_norm = intensity / np.linalg.norm(intensity)
    cosine_similarity = float(
        np.sum(target_norm * intensity_norm)
    )
    target_probability = target / np.sum(target)
    rss_cost = float(
        np.sum(
            (
                intensity / incident_power
                - target_probability
            )
            ** 2
        )
    )
    legacy = evaluate(
        intensity,
        resolved.positions,
        case.spacing_int,
        n_spots=(
            case.square_side
            if case.square_side is not None
            else 1
        ),
        lattice=case.lattice,
    )
    elapsed = time.perf_counter() - start
    peak_cpu_bytes = _peak_cpu_bytes()
    peak_gpu_bytes = 0
    try:
        import torch

        if torch.cuda.is_available():
            peak_gpu_bytes = int(
                torch.cuda.max_memory_allocated()
            )
    except ImportError:
        pass
    return {
        "phase": case.phase,
        "scenario": case.scenario,
        "lattice": case.lattice,
        "square_side": case.square_side,
        "triangular_radius": case.triangular_radius,
        "site_count": case.site_count,
        "nominal_spacing": case.nominal_spacing,
        "spacing_int": case.spacing_int,
        "resolved_spacing": case.resolved_spacing,
        "objective": candidate.identity,
        "seed": case.seed,
        "calibration_id": resolved.calibration_id,
        "geometry_id": resolved.geometry_id,
        "phase0_checksum": resolved.phase0_checksum,
        "cosine_similarity": cosine_similarity,
        "rss_cost": rss_cost,
        "pattern_efficiency": primary[
            "pattern_efficiency"
        ],
        "trap_efficiency": primary["trap_efficiency"],
        "trap_region_power": primary["trap_region_power"],
        "disjoint_spot_powers": [
            float(value)
            for value in primary["disjoint_spot_powers"]
        ],
        "out_of_spot_power": primary["out_of_spot_power"],
        "trap_efficiency_75": narrow["trap_efficiency"],
        "trap_efficiency_125": wide["trap_efficiency"],
        "disjoint_uniformity": primary[
            "disjoint_uniformity"
        ],
        "disjoint_uniformity_75": narrow[
            "disjoint_uniformity"
        ],
        "disjoint_uniformity_125": wide[
            "disjoint_uniformity"
        ],
        "guard_power": primary["guard_power"],
        "guard_power_75": guard_narrow["guard_power"],
        "guard_power_125": guard_wide["guard_power"],
        "vp_ratio": legacy["vp_ratio"],
        "legacy_efficiency": legacy["efficiency"],
        "legacy_uniformity": legacy["uniformity"],
        "optimizer_iterations": info["nit"],
        "objective_gradient_evaluations": info[
            "objective_gradient_evaluations"
        ],
        "forward_ffts": info["forward_ffts"],
        "measurement_forward_ffts": 1,
        "total_forward_ffts": info["forward_ffts"] + 1,
        "inverse_ffts": info["inverse_ffts"],
        "wall_seconds": elapsed,
        "peak_cpu_bytes": peak_cpu_bytes,
        "peak_gpu_bytes": peak_gpu_bytes,
        "history": [
            float(value) for value in info["history"]
        ],
    }


SCREENING_SCENARIOS = tuple(
    dict.fromkeys(case.scenario for case in screening_cases())
)
CONFIRMATION_SCENARIOS = tuple(
    dict.fromkeys(
        case.scenario for case in confirmation_cases(())
    )
)


_REQUIRED_METRICS = (
    "cosine_similarity",
    "disjoint_uniformity",
    "disjoint_uniformity_75",
    "disjoint_uniformity_125",
    "vp_ratio",
    "trap_efficiency",
    "trap_efficiency_75",
    "trap_efficiency_125",
    "guard_power",
    "guard_power_75",
    "guard_power_125",
)


def _invalid_rows(reason: str):
    raise ValueError(
        f"invalid paired benchmark rows: {reason}"
    )


def _validate_paired_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    expected_scenarios: Sequence[str],
    expected_seeds: Iterable[int],
    expected_objectives: Sequence[str],
):
    rows = tuple(rows)
    scenarios = tuple(expected_scenarios)
    seeds = tuple(expected_seeds)
    objectives = tuple(expected_objectives)
    if (
        not scenarios
        or not seeds
        or not objectives
        or len(set(scenarios)) != len(scenarios)
        or len(set(seeds)) != len(seeds)
        or len(set(objectives)) != len(objectives)
    ):
        _invalid_rows(
            "expected scenarios, seeds, and objectives "
            "must be nonempty and unique"
        )
    if "FOI" not in objectives:
        _invalid_rows("FOI baseline is required")

    expected_scenario_set = set(scenarios)
    expected_seed_set = set(seeds)
    expected_objective_set = set(objectives)
    indexed = {}
    for row in rows:
        try:
            scenario = row["scenario"]
            objective = row["objective"]
            seed = row["seed"]
        except (KeyError, TypeError):
            _invalid_rows(
                "row lacks scenario, objective, or seed"
            )
        if scenario not in expected_scenario_set:
            _invalid_rows(
                f"undeclared scenario {scenario!r}"
            )
        if seed not in expected_seed_set:
            _invalid_rows(f"undeclared seed {seed!r}")
        if objective not in expected_objective_set:
            _invalid_rows(
                f"undeclared objective {objective!r}"
            )
        key = (scenario, objective, seed)
        if key in indexed:
            _invalid_rows(f"duplicate row {key!r}")
        for metric in _REQUIRED_METRICS:
            try:
                value = float(row[metric])
            except (KeyError, TypeError, ValueError):
                _invalid_rows(
                    f"row {key!r} lacks finite {metric}"
                )
            if not np.isfinite(value):
                _invalid_rows(
                    f"row {key!r} has nonfinite {metric}"
                )
        indexed[key] = row

    expected_keys = set(
        product(scenarios, objectives, seeds)
    )
    actual_keys = set(indexed)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        extra = sorted(actual_keys - expected_keys)
        _invalid_rows(
            f"incomplete table; missing={missing[:1]}, "
            f"extra={extra[:1]}"
        )
    return indexed


def _paired_differences(
    indexed,
    scenario,
    objective,
    seeds,
    *,
    spot_suffix="",
):
    uniformity_metric = f"disjoint_uniformity{spot_suffix}"
    efficiency_metric = f"trap_efficiency{spot_suffix}"
    foi_rows = [
        indexed[(scenario, "FOI", seed)] for seed in seeds
    ]
    candidate_rows = [
        indexed[(scenario, objective, seed)]
        for seed in seeds
    ]
    return {
        "cosine_decrease": np.asarray(
            [
                float(foi["cosine_similarity"])
                - float(candidate["cosine_similarity"])
                for foi, candidate in zip(
                    foi_rows,
                    candidate_rows,
                )
            ]
        ),
        "uniformity_increase": np.asarray(
            [
                float(candidate[uniformity_metric])
                - float(foi[uniformity_metric])
                for foi, candidate in zip(
                    foi_rows,
                    candidate_rows,
                )
            ]
        ),
        "vp_increase": np.asarray(
            [
                float(candidate["vp_ratio"])
                - float(foi["vp_ratio"])
                for foi, candidate in zip(
                    foi_rows,
                    candidate_rows,
                )
            ]
        ),
        "trap_efficiency_gain": np.asarray(
            [
                float(candidate[efficiency_metric])
                - float(foi[efficiency_metric])
                for foi, candidate in zip(
                    foi_rows,
                    candidate_rows,
                )
            ]
        ),
    }


def _confirmation_analysis(
    indexed,
    candidates,
    scenarios,
    seeds,
    *,
    spot_suffix,
    bootstrap_seed,
    bootstrap_replicates,
):
    decisions = {}
    passing = []
    for candidate in sorted(candidates):
        scenario_decisions = {}
        candidate_passes = True
        trap_lowers = []
        for scenario in scenarios:
            differences = _paired_differences(
                indexed,
                scenario,
                candidate,
                seeds,
                spot_suffix=spot_suffix,
            )
            bounds = {
                name: paired_bootstrap_bounds(
                    values,
                    replicates=bootstrap_replicates,
                    seed=bootstrap_seed,
                )
                for name, values in differences.items()
            }
            gates = {
                "cosine": (
                    bounds["cosine_decrease"]["upper"]
                    <= COSINE_MARGIN
                ),
                "uniformity": (
                    bounds["uniformity_increase"]["upper"]
                    <= UNIFORMITY_MARGIN
                ),
                "vp": (
                    bounds["vp_increase"]["upper"]
                    <= VP_MARGIN
                ),
                "trap_efficiency": (
                    bounds["trap_efficiency_gain"]["lower"]
                    > 0
                ),
            }
            scenario_passes = all(gates.values())
            candidate_passes &= scenario_passes
            trap_lowers.append(
                bounds["trap_efficiency_gain"]["lower"]
            )
            scenario_decisions[scenario] = {
                "passes": scenario_passes,
                "gates": gates,
                "bounds": bounds,
            }
        minimum_trap_lower = min(trap_lowers)
        decisions[candidate] = {
            "passes": candidate_passes,
            "minimum_trap_efficiency_lower": (
                minimum_trap_lower
            ),
            "scenarios": scenario_decisions,
        }
        if candidate_passes:
            passing.append(
                (minimum_trap_lower, candidate)
            )
    passing.sort(key=lambda item: (-item[0], item[1]))
    decisions["recommendation"] = (
        passing[0][1] if passing else None
    )
    return decisions


def _guard_radius_analysis(
    indexed,
    candidates,
    scenarios,
    seeds,
    *,
    bootstrap_seed,
    bootstrap_replicates,
    recommendation,
):
    radius_metrics = {
        "primary": "guard_power",
        "75": "guard_power_75",
        "125": "guard_power_125",
    }
    candidate_results = {}
    for candidate in sorted(candidates):
        radius_results = {}
        for radius, metric in radius_metrics.items():
            scenario_results = {}
            for scenario in scenarios:
                differences = np.asarray(
                    [
                        float(
                            indexed[
                                (scenario, candidate, seed)
                            ][metric]
                        )
                        - float(
                            indexed[
                                (scenario, "FOI", seed)
                            ][metric]
                        )
                        for seed in seeds
                    ]
                )
                bounds = paired_bootstrap_bounds(
                    differences,
                    replicates=bootstrap_replicates,
                    seed=bootstrap_seed,
                )
                scenario_results[scenario] = {
                    "reduces_guard_power": bounds["upper"] < 0,
                    "bounds": bounds,
                }
            radius_results[radius] = {
                "all_scenarios_reduce_guard_power": all(
                    result["reduces_guard_power"]
                    for result in scenario_results.values()
                ),
                "scenarios": scenario_results,
            }
        primary_conclusion = radius_results["primary"][
            "all_scenarios_reduce_guard_power"
        ]
        radius_results["sensitive"] = any(
            radius_results[radius][
                "all_scenarios_reduce_guard_power"
            ]
            != primary_conclusion
            for radius in ("75", "125")
        )
        candidate_results[candidate] = radius_results

    candidate_specs = {
        candidate.identity: candidate
        for candidate in screening_candidates()
    }
    recommended_spec = candidate_specs.get(recommendation)
    applies = bool(
        recommended_spec is not None
        and recommended_spec.objective is not None
        and recommended_spec.objective.guard_weight > 0
    )
    sensitive = bool(
        applies
        and candidate_results[recommendation]["sensitive"]
    )
    return {
        "applies_to_recommendation": applies,
        "sensitive": sensitive,
        "candidates": candidate_results,
    }


def select_screening_candidates(
    rows,
    maximum=3,
    *,
    expected_scenarios=SCREENING_SCENARIOS,
    expected_seeds=range(3),
):
    if (
        isinstance(maximum, (bool, np.bool_))
        or not isinstance(maximum, (int, np.integer))
        or maximum < 0
    ):
        raise ValueError(
            "maximum selected candidates must be nonnegative"
        )
    candidates = screening_candidates()
    objectives = tuple(
        candidate.identity for candidate in candidates
    )
    indexed = _validate_paired_rows(
        rows,
        expected_scenarios=expected_scenarios,
        expected_seeds=expected_seeds,
        expected_objectives=objectives,
    )
    seeds = tuple(expected_seeds)
    survivors = []
    for candidate in candidates:
        if not candidate.selectable:
            continue
        scenario_gains = []
        passes = True
        for scenario in expected_scenarios:
            differences = _paired_differences(
                indexed,
                scenario,
                candidate.identity,
                seeds,
            )
            estimates = {
                name: float(np.mean(values))
                for name, values in differences.items()
            }
            if not (
                estimates["cosine_decrease"]
                <= COSINE_MARGIN
                and estimates["uniformity_increase"]
                <= UNIFORMITY_MARGIN
                and estimates["vp_increase"] <= VP_MARGIN
                and estimates["trap_efficiency_gain"] > 0
            ):
                passes = False
                break
            scenario_gains.append(
                estimates["trap_efficiency_gain"]
            )
        if passes:
            survivors.append(
                (
                    min(scenario_gains),
                    candidate.identity,
                )
            )
    survivors.sort(key=lambda item: (-item[0], item[1]))
    return [
        identity
        for _, identity in survivors[: int(maximum)]
    ]


def paired_bootstrap_bounds(
    differences,
    replicates=10_000,
    seed=BOOTSTRAP_SEED,
):
    differences = np.asarray(
        differences,
        dtype=np.float64,
    )
    if (
        differences.ndim != 1
        or differences.size == 0
        or not np.all(np.isfinite(differences))
    ):
        raise ValueError(
            "paired differences must be a nonempty finite vector"
        )
    if (
        isinstance(replicates, (bool, np.bool_))
        or not isinstance(replicates, (int, np.integer))
        or replicates < 1
    ):
        raise ValueError(
            "bootstrap replicates must be a positive integer"
        )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        differences.size,
        size=(int(replicates), differences.size),
    )
    means = np.mean(differences[indices], axis=1)
    return {
        "estimate": float(np.mean(differences)),
        "lower": float(np.quantile(means, 0.05)),
        "upper": float(np.quantile(means, 0.95)),
    }


def confirm_candidates(
    rows,
    *,
    bootstrap_seed=BOOTSTRAP_SEED,
    bootstrap_replicates=10_000,
    expected_scenarios=CONFIRMATION_SCENARIOS,
    expected_seeds=range(100, 120),
    expected_objectives=None,
):
    rows = tuple(rows)
    if expected_objectives is None:
        try:
            observed = {
                row["objective"] for row in rows
            }
        except (KeyError, TypeError):
            _invalid_rows("row lacks objective")
        expected_objectives = tuple(sorted(observed))
    indexed = _validate_paired_rows(
        rows,
        expected_scenarios=expected_scenarios,
        expected_seeds=expected_seeds,
        expected_objectives=expected_objectives,
    )
    seeds = tuple(expected_seeds)
    candidates = [
        objective
        for objective in expected_objectives
        if objective not in {"FOI", "RSS"}
    ]
    decisions = _confirmation_analysis(
        indexed,
        candidates,
        tuple(expected_scenarios),
        seeds,
        spot_suffix="",
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
    )
    spot_75 = _confirmation_analysis(
        indexed,
        candidates,
        tuple(expected_scenarios),
        seeds,
        spot_suffix="_75",
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
    )
    spot_125 = _confirmation_analysis(
        indexed,
        candidates,
        tuple(expected_scenarios),
        seeds,
        spot_suffix="_125",
        bootstrap_seed=bootstrap_seed,
        bootstrap_replicates=bootstrap_replicates,
    )
    recommendation = decisions["recommendation"]
    decisions["sensitivity"] = {
        "spot_aperture": {
            "75": spot_75,
            "125": spot_125,
            "sensitive": (
                spot_75["recommendation"] != recommendation
                or spot_125["recommendation"] != recommendation
            ),
        },
        "guard_radius": _guard_radius_analysis(
            indexed,
            candidates,
            tuple(expected_scenarios),
            seeds,
            bootstrap_seed=bootstrap_seed,
            bootstrap_replicates=bootstrap_replicates,
            recommendation=recommendation,
        ),
    }
    return decisions
