import copy

import numpy as np
import pytest

from foitweezers.benchmark import (
    CONFIRMATION_SCENARIOS,
    SCREENING_SCENARIOS,
    confirmation_cases,
    confirm_candidates,
    paired_bootstrap_bounds,
    screening_candidates,
    screening_cases,
    select_screening_candidates,
)


def test_screening_matrix_matches_preregistered_protocol():
    candidates = screening_candidates()
    assert len(candidates) == 17
    assert len({candidate.identity for candidate in candidates}) == 17
    assert sum(candidate.selectable for candidate in candidates) == 14
    cases = screening_cases()
    assert len(cases) == 3 * 3 * 3 * 17
    assert {case.seed for case in cases} == {0, 1, 2}
    resolved = {
        (case.nominal_spacing, case.resolved_spacing)
        for case in cases
    }
    assert (1.6, 1.5) in resolved
    assert (1.8, 1.75) in resolved
    assert (2.5, 2.5) in resolved
    assert {case.scenario for case in cases} == set(
        SCREENING_SCENARIOS
    )


def test_confirmation_triangular_geometry_is_explicit():
    triangular = [
        case
        for case in confirmation_cases(["EFOI-0.25"])
        if case.lattice == "triangular"
    ]
    assert {case.square_side for case in triangular} == {None}
    assert {case.triangular_radius for case in triangular} == {2}
    assert {case.site_count for case in triangular} == {19}


def _row(scenario, objective, seed, **overrides):
    values = {
        "scenario": scenario,
        "objective": objective,
        "seed": seed,
        "cosine_similarity": 0.95,
        "disjoint_uniformity": 0.05,
        "vp_ratio": 0.10,
        "trap_efficiency": 0.20,
    }
    values.update(overrides)
    return values


def _screening_rows_fixture():
    rows = []
    candidates = screening_candidates()
    passing = {
        "EFOI-0.25",
        "MULTI-0.25-0.01-0.05",
    }
    for scenario in SCREENING_SCENARIOS:
        for seed in range(3):
            for candidate in candidates:
                if candidate.identity == "FOI":
                    rows.append(_row(scenario, "FOI", seed))
                elif candidate.identity in passing:
                    rows.append(
                        _row(
                            scenario,
                            candidate.identity,
                            seed,
                            cosine_similarity=0.945,
                            disjoint_uniformity=0.055,
                            vp_ratio=0.11,
                            trap_efficiency=0.25,
                        )
                    )
                else:
                    rows.append(
                        _row(
                            scenario,
                            candidate.identity,
                            seed,
                            cosine_similarity=0.92,
                            trap_efficiency=0.19,
                        )
                    )
    return rows


def test_screening_selection_uses_every_scenario_and_stable_tie_break():
    rows = _screening_rows_fixture()
    selected = select_screening_candidates(rows, maximum=3)
    assert selected == [
        "EFOI-0.25",
        "MULTI-0.25-0.01-0.05",
    ]


def test_paired_bootstrap_is_deterministic():
    baseline = np.arange(20, dtype=float)
    candidate = baseline + 0.2
    first = paired_bootstrap_bounds(
        candidate - baseline,
        replicates=10_000,
        seed=20260722,
    )
    second = paired_bootstrap_bounds(
        candidate - baseline,
        replicates=10_000,
        seed=20260722,
    )
    assert first == second
    assert first["lower"] > 0


def _confirmation_rows_fixture(failing_scenario=None):
    rows = []
    objectives = ("FOI", "RSS", "EFOI-0.25")
    for scenario in CONFIRMATION_SCENARIOS:
        for seed in range(100, 120):
            for objective in objectives:
                if objective == "FOI":
                    rows.append(_row(scenario, objective, seed))
                elif objective == "RSS":
                    rows.append(
                        _row(
                            scenario,
                            objective,
                            seed,
                            cosine_similarity=0.90,
                            trap_efficiency=0.70,
                        )
                    )
                else:
                    uniformity = (
                        0.08
                        if scenario == failing_scenario
                        else 0.055
                    )
                    rows.append(
                        _row(
                            scenario,
                            objective,
                            seed,
                            cosine_similarity=0.945,
                            disjoint_uniformity=uniformity,
                            vp_ratio=0.11,
                            trap_efficiency=0.25,
                        )
                    )
    return rows


def test_confirmation_fails_if_one_scenario_fails_one_gate():
    failing = next(
        scenario
        for scenario in CONFIRMATION_SCENARIOS
        if scenario.startswith("triangular-19-")
    )
    rows = _confirmation_rows_fixture(failing_scenario=failing)
    decisions = confirm_candidates(rows, bootstrap_seed=20260722)
    assert decisions["EFOI-0.25"]["passes"] is False
    assert decisions["recommendation"] is None


def test_confirmation_recommends_best_worst_scenario_gain():
    rows = _confirmation_rows_fixture()
    decisions = confirm_candidates(rows, bootstrap_seed=20260722)
    assert decisions["EFOI-0.25"]["passes"] is True
    assert decisions["recommendation"] == "EFOI-0.25"


def _damaged_confirmation_rows_fixture(damage):
    rows = _confirmation_rows_fixture()
    if damage == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif damage == "missing":
        rows.pop()
    elif damage == "nan":
        rows[0]["trap_efficiency"] = np.nan
    elif damage == "scenario":
        rows[0]["scenario"] = "undeclared"
    return rows


@pytest.mark.parametrize(
    "damage",
    ["duplicate", "missing", "nan", "scenario"],
)
def test_statistics_reject_malformed_paired_rows(damage):
    rows = _damaged_confirmation_rows_fixture(damage)
    with pytest.raises(
        ValueError,
        match="invalid paired benchmark rows",
    ):
        confirm_candidates(
            rows,
            bootstrap_seed=20260722,
            expected_scenarios=CONFIRMATION_SCENARIOS,
            expected_seeds=range(100, 120),
        )
