import copy
import csv
import json
import os
import runpy
import shutil
import subprocess
import sys

import numpy as np
import pytest

import foitweezers.benchmark as benchmark
from foitweezers.benchmark import (
    CONFIRMATION_SCENARIOS,
    SCREENING_SCENARIOS,
    confirmation_cases,
    confirm_candidates,
    paired_bootstrap_bounds,
    resolve_protocol,
    run_resolved_case,
    screening_candidates,
    screening_cases,
    select_screening_candidates,
    tiny_screening_cases,
)


def test_benchmark_git_commands_do_not_require_rtk(monkeypatch):
    git = shutil.which("git")
    assert git is not None
    monkeypatch.setenv("PATH", os.path.dirname(git))
    namespace = runpy.run_path(
        "scripts/benchmark_efficiency_objectives.py"
    )
    assert namespace["_git"](["rev-parse", "--is-inside-work-tree"]).strip() == (
        "true"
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
        "guard_power": 0.10,
    }
    values.update(overrides)
    for suffix in ("75", "125"):
        values.setdefault(
            f"disjoint_uniformity_{suffix}",
            values["disjoint_uniformity"],
        )
        values.setdefault(
            f"trap_efficiency_{suffix}",
            values["trap_efficiency"],
        )
        values.setdefault(
            f"guard_power_{suffix}",
            values["guard_power"],
        )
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
    assert (
        decisions["sensitivity"]["spot_aperture"]["sensitive"]
        is False
    )


def test_confirmation_marks_spot_aperture_sensitive_recommendation():
    rows = _confirmation_rows_fixture()
    for row in rows:
        if row["objective"] == "EFOI-0.25":
            row["trap_efficiency_75"] = 0.15
    decisions = confirm_candidates(rows, bootstrap_seed=20260722)
    sensitivity = decisions["sensitivity"]["spot_aperture"]
    assert decisions["recommendation"] == "EFOI-0.25"
    assert sensitivity["75"]["recommendation"] is None
    assert sensitivity["125"]["recommendation"] == "EFOI-0.25"
    assert sensitivity["sensitive"] is True


def test_confirmation_marks_guard_radius_sensitive_candidate():
    rows = _confirmation_rows_fixture()
    for row in rows:
        if row["objective"] == "EFOI-0.25":
            row["objective"] = "MULTI-0.25-0.01-0.05"
            row["guard_power"] = 0.08
            row["guard_power_75"] = 0.12
            row["guard_power_125"] = 0.07
    decisions = confirm_candidates(
        rows,
        bootstrap_seed=20260722,
        expected_objectives=(
            "FOI",
            "RSS",
            "MULTI-0.25-0.01-0.05",
        ),
    )
    sensitivity = decisions["sensitivity"]["guard_radius"]
    assert sensitivity["applies_to_recommendation"] is True
    assert sensitivity["sensitive"] is True
    assert (
        sensitivity["candidates"]["MULTI-0.25-0.01-0.05"][
            "75"
        ]["all_scenarios_reduce_guard_power"]
        is False
    )


def test_confirmation_reports_sensitivity_qualification():
    rows = _confirmation_rows_fixture()
    for row in rows:
        if row["objective"] == "EFOI-0.25":
            row["trap_efficiency_75"] = 0.15
    decisions = confirm_candidates(rows, bootstrap_seed=20260722)
    namespace = runpy.run_path(
        "scripts/benchmark_efficiency_objectives.py"
    )
    noninferiority = namespace["_noninferiority_markdown"](
        decisions
    )
    assert "Spot-aperture sensitivity: SENSITIVE" in noninferiority
    summary = namespace["_confirmation_summary"](
        canonical_eligible=True,
        dirty=False,
        lineage_mismatch=False,
        recommendation=decisions["recommendation"],
        rows=[
            {
                "nominal_spacing": 1.8,
                "resolved_spacing": 1.8,
                "optimizer_iterations": 1,
                "objective_gradient_evaluations": 1,
            }
        ],
        decisions=decisions,
    )
    assert "Spot-aperture-sensitive" in summary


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


@pytest.fixture(scope="module")
def tiny_screening_dir(tmp_path_factory):
    output = tmp_path_factory.mktemp("tiny-screening")
    subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_efficiency_objectives.py",
            "screen",
            "--preset",
            "tiny",
            "--allow-dirty",
            "--output-dir",
            str(output),
        ],
        check=True,
    )
    return output


def test_screen_tiny_writes_selection_before_confirmation(
    tiny_screening_dir,
):
    output = tiny_screening_dir
    assert (output / "manifest.json").exists()
    assert (output / "screening" / "results.csv").exists()
    selection = json.loads(
        (output / "screening" / "selection.json").read_text()
    )
    assert len(selection["selected"]) <= 3
    assert selection["generated_before_confirmation"] is True
    assert selection["selected_candidate_specs"] == [
        specification
        for specification in selection["selected_candidate_specs"]
        if specification["identity"] in selection["selected"]
    ]
    manifest = json.loads(
        (output / "manifest.json").read_text()
    )
    assert manifest["bootstrap_seed"] == 20260722
    assert manifest["jobs"] == 1
    assert manifest["execution_mode"] == "canonical_sequential"
    assert manifest["canonical_eligible"] is False
    assert "tracked_diff_sha256" in manifest
    assert "untracked_files" in manifest
    assert "git_commit" in manifest
    assert "dirty_worktree" in manifest
    assert manifest["calibrations"]
    calibration = next(iter(manifest["calibrations"].values()))
    assert calibration["fit_parameters"]
    assert calibration["fit_bounds"]
    for name in (
        "results.csv",
        "selection.json",
        "pareto_by_scenario.png",
        "convergence_by_scenario.png",
        "runtime_memory.png",
    ):
        assert (output / "screening" / name).exists()


def _resolved_tiny_foi():
    case = next(
        case
        for case in tiny_screening_cases()
        if case.candidate.identity == "FOI"
    )
    protocol = resolve_protocol((case,))
    return protocol, protocol.cases[0]


def test_run_record_accounts_for_fft_and_memory():
    _, resolved = _resolved_tiny_foi()
    row = run_resolved_case(resolved)
    assert (
        row["objective_gradient_evaluations"]
        >= row["optimizer_iterations"]
    )
    assert (
        row["forward_ffts"]
        == row["objective_gradient_evaluations"]
    )
    assert (
        row["inverse_ffts"]
        == row["objective_gradient_evaluations"]
    )
    assert row["measurement_forward_ffts"] == 1
    assert row["total_forward_ffts"] == row["forward_ffts"] + 1
    assert row["wall_seconds"] >= 0
    assert row["peak_cpu_bytes"] > 0


def test_run_record_persists_complete_explicit_metrics():
    _, resolved = _resolved_tiny_foi()
    row = run_resolved_case(resolved)
    assert row["trap_region_power"] == pytest.approx(
        sum(row["disjoint_spot_powers"])
    )
    assert row["out_of_spot_power"] == pytest.approx(
        1.0 - row["trap_efficiency"]
    )
    assert np.isfinite(row["disjoint_uniformity_75"])
    assert np.isfinite(row["disjoint_uniformity_125"])


def test_csv_json_encodes_disjoint_spot_powers(tmp_path):
    namespace = runpy.run_path(
        "scripts/benchmark_efficiency_objectives.py"
    )
    row = {
        header: None for header in namespace["CSV_HEADERS"]
    }
    row["history"] = [1.0, 0.5]
    row["disjoint_spot_powers"] = [0.1, 0.2]
    path = tmp_path / "results.csv"
    namespace["_write_csv"](path, [row])
    with path.open(newline="", encoding="utf-8") as handle:
        written = next(csv.DictReader(handle))
    assert json.loads(written["disjoint_spot_powers"]) == [0.1, 0.2]


class _FakeResource:
    RUSAGE_SELF = object()

    @staticmethod
    def getrusage(who):
        assert who is _FakeResource.RUSAGE_SELF
        return type("Usage", (), {"ru_maxrss": 7})()


def test_peak_cpu_bytes_uses_platform_units_and_fallback():
    assert benchmark._peak_cpu_bytes(resource_module=None) == 0
    assert benchmark._peak_cpu_bytes(
        resource_module=_FakeResource,
        platform_name="linux",
    ) == 7 * 1024
    assert benchmark._peak_cpu_bytes(
        resource_module=_FakeResource,
        platform_name="darwin",
    ) == 7


def test_sensitivity_regions_change_one_factor_at_a_time():
    _, resolved = _resolved_tiny_foi()
    assert (
        resolved.spot_75_regions.guard_radius_px
        == resolved.primary_regions.guard_radius_px
    )
    assert (
        resolved.spot_125_regions.guard_radius_px
        == resolved.primary_regions.guard_radius_px
    )
    assert (
        resolved.guard_75_regions.spot_aperture
        == resolved.primary_regions.spot_aperture
    )
    assert (
        resolved.guard_125_regions.spot_aperture
        == resolved.primary_regions.spot_aperture
    )
    assert {
        resolved.primary_regions.pattern_roi,
        resolved.spot_75_regions.pattern_roi,
        resolved.spot_125_regions.pattern_roi,
        resolved.guard_75_regions.pattern_roi,
        resolved.guard_125_regions.pattern_roi,
    } == {resolved.primary_regions.pattern_roi}


def test_parent_resolves_one_calibration_per_optical_configuration():
    protocol = resolve_protocol(tiny_screening_cases())
    assert len(protocol.calibrations) == 1
    assert len(
        {case.geometry_id for case in protocol.cases}
    ) == 1
    by_seed = {}
    for case in protocol.cases:
        by_seed.setdefault(case.case.seed, set()).add(
            case.phase0_checksum
        )
    assert all(len(checksums) == 1 for checksums in by_seed.values())


def test_confirmation_rejects_parallel_jobs(tmp_path):
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_efficiency_objectives.py",
            "confirm",
            "--preset",
            "tiny",
            "--jobs",
            "2",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert (
        "canonical confirmation requires --jobs 1"
        in completed.stderr
    )


def _copy_screening(source, destination):
    shutil.copytree(source, destination, dirs_exist_ok=True)


def test_dirty_confirmation_never_recommends(
    tiny_screening_dir,
    tmp_path,
):
    _copy_screening(tiny_screening_dir, tmp_path)
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_efficiency_objectives.py",
            "confirm",
            "--preset",
            "tiny",
            "--allow-dirty",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    manifest = json.loads(
        (tmp_path / "manifest.json").read_text()
    )
    assert manifest["canonical_eligible"] is False
    summary = (tmp_path / "summary.md").read_text()
    for name in (
        "results.csv",
        "noninferiority.md",
        "efficiency_gain_by_scenario.png",
        "shape_deltas_by_scenario.png",
        "pareto_by_scenario.png",
        "runtime_memory.png",
    ):
        assert (tmp_path / "confirmation" / name).exists()
    assert "Incident-power normalization" in summary
    assert "Full-scale limitations" in summary
    assert (
        "Exploratory dirty-worktree run; no recommendation."
        in summary
    )
    assert "Recommended candidate:" not in summary


def test_confirmation_rejects_mismatched_selection_lineage(
    tiny_screening_dir,
    tmp_path,
):
    _copy_screening(tiny_screening_dir, tmp_path)
    path = tmp_path / "screening" / "selection.json"
    selection = json.loads(path.read_text())
    selection["source_fingerprint"] = "tampered"
    path.write_text(json.dumps(selection))
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_efficiency_objectives.py",
            "confirm",
            "--preset",
            "tiny",
            "--allow-dirty",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0
    assert "selection lineage mismatch" in completed.stderr
