"""Pure protocol and statistics for efficiency-objective benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, Mapping, Sequence

import numpy as np

from .objectives import ObjectiveSpec, ObjectiveStage

BOOTSTRAP_SEED = 20260722
COSINE_MARGIN = 0.01
UNIFORMITY_MARGIN = 0.01
VP_MARGIN = 0.02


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
    "vp_ratio",
    "trap_efficiency",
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
):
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
                float(candidate["disjoint_uniformity"])
                - float(foi["disjoint_uniformity"])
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
                float(candidate["trap_efficiency"])
                - float(foi["trap_efficiency"])
                for foi, candidate in zip(
                    foi_rows,
                    candidate_rows,
                )
            ]
        ),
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
    decisions = {}
    passing = []
    for candidate in sorted(candidates):
        scenario_decisions = {}
        candidate_passes = True
        trap_lowers = []
        for scenario in expected_scenarios:
            differences = _paired_differences(
                indexed,
                scenario,
                candidate,
                seeds,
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
