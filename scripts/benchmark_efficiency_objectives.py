#!/usr/bin/env python3
"""Run screening and confirmation for efficiency-aware objectives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import multiprocessing
import os
import platform
import queue
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from foitweezers.benchmark import (  # noqa: E402
    BOOTSTRAP_SEED,
    benchmark_case_record,
    candidate_record,
    confirm_candidates,
    confirmation_cases,
    resolve_protocol,
    run_resolved_case,
    screening_candidates,
    screening_cases,
    select_screening_candidates,
    tiny_confirmation_cases,
    tiny_screening_cases,
)

SELECTION_RULE = (
    "all screening point-estimate margins per scenario; "
    "rank by worst-scenario trap-efficiency gain; identity tie-break"
)

CSV_HEADERS = (
    "phase",
    "scenario",
    "lattice",
    "square_side",
    "triangular_radius",
    "site_count",
    "nominal_spacing",
    "spacing_int",
    "resolved_spacing",
    "objective",
    "seed",
    "calibration_id",
    "geometry_id",
    "phase0_checksum",
    "cosine_similarity",
    "rss_cost",
    "pattern_efficiency",
    "trap_efficiency",
    "trap_region_power",
    "disjoint_spot_powers",
    "out_of_spot_power",
    "trap_efficiency_75",
    "trap_efficiency_125",
    "disjoint_uniformity",
    "disjoint_uniformity_75",
    "disjoint_uniformity_125",
    "guard_power",
    "guard_power_75",
    "guard_power_125",
    "vp_ratio",
    "legacy_efficiency",
    "legacy_uniformity",
    "optimizer_iterations",
    "objective_gradient_evaluations",
    "forward_ffts",
    "measurement_forward_ffts",
    "total_forward_ffts",
    "inverse_ffts",
    "wall_seconds",
    "peak_cpu_bytes",
    "peak_gpu_bytes",
    "history",
)


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(
        f"object of type {type(value).__name__} is not JSON serializable"
    )


def _json_text(value):
    return json.dumps(
        value,
        indent=2,
        sort_keys=True,
        default=_json_default,
    ) + "\n"


def _atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _write_json(path: Path, value):
    _atomic_write_text(path, _json_text(value))


def _file_sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(args, *, binary=False):
    completed = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=not binary,
    )
    return completed.stdout


def _git_state():
    commit = _git(["rev-parse", "HEAD"]).strip()
    status = _git(
        ["status", "--porcelain", "--untracked-files=all"]
    )
    tracked_diff = _git(
        ["diff", "--binary", "HEAD"],
        binary=True,
    )
    tracked_diff_sha256 = hashlib.sha256(
        tracked_diff
    ).hexdigest()
    untracked_raw = _git(
        ["ls-files", "--others", "--exclude-standard", "-z"]
    )
    untracked_files = []
    for relative in sorted(
        path for path in untracked_raw.split("\0") if path
    ):
        path = REPO_ROOT / relative
        untracked_files.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
            }
        )
    fingerprint_record = {
        "git_commit": commit,
        "tracked_diff_sha256": tracked_diff_sha256,
        "untracked_files": untracked_files,
    }
    source_fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_record,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        **fingerprint_record,
        "source_fingerprint": source_fingerprint,
        "dirty_worktree": bool(status.strip()),
    }


def _protocol_record(protocol):
    return {
        "cases": [
            {
                **benchmark_case_record(resolved.case),
                "calibration_id": resolved.calibration_id,
                "geometry_id": resolved.geometry_id,
                "phase0_checksum": resolved.phase0_checksum,
            }
            for resolved in protocol.cases
        ],
        "calibrations": protocol.calibrations,
        "geometries": protocol.geometries,
    }


def _protocol_sha256(protocol):
    return hashlib.sha256(
        json.dumps(
            _protocol_record(protocol),
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        ).encode()
    ).hexdigest()


def _package_versions():
    versions = {}
    for package in (
        "numpy",
        "scipy",
        "matplotlib",
        "pytest",
        "torch",
        "slmsuite",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _manifest(
    args,
    phase,
    protocol,
    source,
    *,
    canonical_eligible,
    execution_mode,
):
    return {
        "phase": phase,
        "status": "running",
        "arguments": vars(args),
        "jobs": args.jobs,
        "execution_mode": execution_mode,
        "canonical_eligible": canonical_eligible,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "selection_rule": SELECTION_RULE,
        "git_commit": source["git_commit"],
        "dirty_worktree": source["dirty_worktree"],
        "tracked_diff_sha256": source[
            "tracked_diff_sha256"
        ],
        "untracked_files": source["untracked_files"],
        "source_fingerprint": source[
            "source_fingerprint"
        ],
        "package_versions": _package_versions(),
        "platform": platform.platform(),
        "python": sys.version,
        "utc_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "resolved_cases": _protocol_record(protocol)["cases"],
        "calibrations": protocol.calibrations,
        "geometries": protocol.geometries,
    }


def _worker_entry(index, resolved, result_queue):
    try:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        result_queue.put(
            (index, True, run_resolved_case(resolved))
        )
    except BaseException:
        result_queue.put(
            (index, False, traceback.format_exc())
        )
        raise


def _run_batch(context, indexed_cases):
    result_queue = context.Queue()
    processes = []
    for index, resolved in indexed_cases:
        process = context.Process(
            target=_worker_entry,
            args=(index, resolved, result_queue),
        )
        process.start()
        processes.append((index, resolved, process))
    messages = {}
    for _ in processes:
        try:
            index, succeeded, payload = result_queue.get(
                timeout=300
            )
        except queue.Empty as error:
            raise RuntimeError(
                "benchmark child returned no result"
            ) from error
        messages[index] = (succeeded, payload)
    for index, resolved, process in processes:
        process.join()
        succeeded, payload = messages.get(
            index,
            (False, "missing child result"),
        )
        if process.exitcode != 0 or not succeeded:
            raise RuntimeError(
                "benchmark case failed: "
                f"{resolved.case.scenario}/"
                f"{resolved.case.candidate.identity}/"
                f"seed={resolved.case.seed}\n{payload}"
            )
    return messages


def _execute_cases(protocol, jobs):
    if jobs < 1:
        raise ValueError("--jobs must be positive")
    context = multiprocessing.get_context("spawn")
    indexed = list(enumerate(protocol.cases))
    results = {}
    for start in range(0, len(indexed), jobs):
        results.update(
            _run_batch(
                context,
                indexed[start : start + jobs],
            )
        )
    return [
        results[index][1] for index in range(len(indexed))
    ]


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        delete=False,
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=CSV_HEADERS,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            values = dict(row)
            for name in ("disjoint_spot_powers", "history"):
                values[name] = json.dumps(
                    values[name],
                    separators=(",", ":"),
                )
            writer.writerow(values)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _plot_modules():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _scenario_rows(rows):
    scenarios = tuple(
        dict.fromkeys(row["scenario"] for row in rows)
    )
    return scenarios, {
        scenario: [
            row for row in rows if row["scenario"] == scenario
        ]
        for scenario in scenarios
    }


def _objective_groups(rows):
    objectives = tuple(
        dict.fromkeys(row["objective"] for row in rows)
    )
    return {
        objective: [
            row for row in rows if row["objective"] == objective
        ]
        for objective in objectives
    }


def _plot_pareto(path, rows):
    plt = _plot_modules()
    scenarios, grouped = _scenario_rows(rows)
    figure, axes = plt.subplots(
        len(scenarios),
        1,
        figsize=(8, max(3, 3 * len(scenarios))),
        squeeze=False,
    )
    for axis, scenario in zip(axes[:, 0], scenarios):
        for objective, objective_rows in _objective_groups(
            grouped[scenario]
        ).items():
            axis.scatter(
                [
                    row["cosine_similarity"]
                    for row in objective_rows
                ],
                [
                    row["trap_efficiency"]
                    for row in objective_rows
                ],
                label=objective,
                s=20,
            )
        axis.set_title(scenario)
        axis.set_xlabel("Cosine similarity")
        axis.set_ylabel("Trap efficiency")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=6, ncol=3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_convergence(path, rows):
    plt = _plot_modules()
    scenarios, grouped = _scenario_rows(rows)
    figure, axes = plt.subplots(
        len(scenarios),
        1,
        figsize=(8, max(3, 3 * len(scenarios))),
        squeeze=False,
    )
    for axis, scenario in zip(axes[:, 0], scenarios):
        for objective, objective_rows in _objective_groups(
            grouped[scenario]
        ).items():
            for index, row in enumerate(objective_rows):
                axis.plot(
                    range(1, len(row["history"]) + 1),
                    row["history"],
                    label=objective if index == 0 else None,
                    alpha=0.7,
                )
        axis.set_title(scenario)
        axis.set_xlabel("Accepted optimizer iteration")
        axis.set_ylabel("Objective")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=6, ncol=3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_runtime_memory(path, rows):
    plt = _plot_modules()
    scenarios, grouped = _scenario_rows(rows)
    figure, axes = plt.subplots(
        len(scenarios),
        2,
        figsize=(12, max(3, 3 * len(scenarios))),
        squeeze=False,
    )
    for row_index, scenario in enumerate(scenarios):
        groups = _objective_groups(grouped[scenario])
        objectives = list(groups)
        wall = [
            sum(
                item["wall_seconds"] for item in groups[objective]
            )
            / len(groups[objective])
            for objective in objectives
        ]
        memory = [
            max(
                item["peak_cpu_bytes"]
                for item in groups[objective]
            )
            / (1024**2)
            for objective in objectives
        ]
        runtime_axis = axes[row_index, 0]
        memory_axis = axes[row_index, 1]
        runtime_axis.bar(objectives, wall)
        memory_axis.bar(objectives, memory)
        runtime_axis.set_title(f"{scenario}: wall time")
        memory_axis.set_title(f"{scenario}: peak CPU memory")
        runtime_axis.set_ylabel("Seconds")
        memory_axis.set_ylabel("MiB")
        for axis in (runtime_axis, memory_axis):
            axis.tick_params(axis="x", rotation=75, labelsize=6)
            axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _write_screening_reports(directory, rows):
    _plot_pareto(
        directory / "pareto_by_scenario.png",
        rows,
    )
    _plot_convergence(
        directory / "convergence_by_scenario.png",
        rows,
    )
    _plot_runtime_memory(
        directory / "runtime_memory.png",
        rows,
    )


def _decision_candidates(decisions):
    return [
        identity
        for identity, decision in decisions.items()
        if isinstance(decision, dict)
        and "scenarios" in decision
    ]


def _plot_efficiency_gain(path, decisions):
    plt = _plot_modules()
    candidates = _decision_candidates(decisions)
    scenarios = tuple(
        dict.fromkeys(
            scenario
            for candidate in candidates
            for scenario in decisions[candidate]["scenarios"]
        )
    )
    figure, axis = plt.subplots(figsize=(10, 5))
    if not candidates:
        axis.text(
            0.5,
            0.5,
            "No selected candidates",
            ha="center",
            va="center",
        )
    else:
        width = 0.8 / len(candidates)
        x = list(range(len(scenarios)))
        for candidate_index, candidate in enumerate(candidates):
            estimates = []
            lower_errors = []
            upper_errors = []
            for scenario in scenarios:
                bounds = decisions[candidate]["scenarios"][
                    scenario
                ]["bounds"]["trap_efficiency_gain"]
                estimates.append(bounds["estimate"])
                lower_errors.append(
                    bounds["estimate"] - bounds["lower"]
                )
                upper_errors.append(
                    bounds["upper"] - bounds["estimate"]
                )
            positions = [
                value
                - 0.4
                + width / 2
                + candidate_index * width
                for value in x
            ]
            axis.errorbar(
                positions,
                estimates,
                yerr=[lower_errors, upper_errors],
                fmt="o",
                capsize=3,
                label=candidate,
            )
        axis.axhline(0.0, color="black", linewidth=1)
        axis.set_xticks(x, scenarios, rotation=30, ha="right")
        axis.legend(fontsize=8)
    axis.set_ylabel("Paired Trap-efficiency gain")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _plot_shape_deltas(path, decisions):
    plt = _plot_modules()
    candidates = _decision_candidates(decisions)
    metrics = (
        ("cosine_decrease", "Cosine decrease", 0.01),
        (
            "uniformity_increase",
            "Disjoint-uniformity increase",
            0.01,
        ),
        ("vp_increase", "VP increase", 0.02),
    )
    figure, axes = plt.subplots(
        3,
        1,
        figsize=(10, 9),
        squeeze=False,
    )
    labels = []
    if candidates:
        labels = [
            f"{candidate}\n{scenario}"
            for candidate in candidates
            for scenario in decisions[candidate]["scenarios"]
        ]
    for axis, (metric, title, margin) in zip(
        axes[:, 0],
        metrics,
    ):
        if not candidates:
            axis.text(
                0.5,
                0.5,
                "No selected candidates",
                ha="center",
                va="center",
            )
        else:
            upper = [
                decisions[candidate]["scenarios"][scenario][
                    "bounds"
                ][metric]["upper"]
                for candidate in candidates
                for scenario in decisions[candidate]["scenarios"]
            ]
            axis.bar(range(len(labels)), upper)
            axis.set_xticks(
                range(len(labels)),
                labels,
                rotation=45,
                ha="right",
                fontsize=7,
            )
            axis.axhline(
                margin,
                color="red",
                linestyle="--",
            )
        axis.set_title(title)
        axis.set_ylabel("One-sided 95% upper bound")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _noninferiority_markdown(decisions):
    sensitivity = decisions["sensitivity"]
    spot_sensitive = sensitivity["spot_aperture"][
        "sensitive"
    ]
    guard = sensitivity["guard_radius"]
    lines = [
        "# Confirmation Noninferiority",
        "",
        (
            "Gates: cosine upper <= 0.01; disjoint-uniformity "
            "upper <= 0.01; VP upper <= 0.02; Trap-efficiency "
            "lower > 0."
        ),
        "",
        (
            "Spot-aperture sensitivity: "
            f"{'SENSITIVE' if spot_sensitive else 'stable'}"
        ),
        (
            "Guard-radius sensitivity for the recommendation: "
            + (
                "SENSITIVE"
                if guard["sensitive"]
                else (
                    "stable"
                    if guard["applies_to_recommendation"]
                    else "not applicable"
                )
            )
        ),
        "",
    ]
    candidates = _decision_candidates(decisions)
    if not candidates:
        lines.extend(["No selected candidates.", ""])
    for candidate in candidates:
        lines.extend(
            [
                f"## {candidate}",
                "",
                (
                    "Overall: "
                    + (
                        "PASS"
                        if decisions[candidate]["passes"]
                        else "FAIL"
                    )
                ),
                "",
            ]
        )
        for scenario, result in decisions[candidate][
            "scenarios"
        ].items():
            failed = [
                gate
                for gate, passed in result["gates"].items()
                if not passed
            ]
            reason = (
                "all gates passed"
                if not failed
                else "failed: " + ", ".join(failed)
            )
            lines.append(
                f"- `{scenario}`: "
                f"{'PASS' if result['passes'] else 'FAIL'}; "
                f"{reason}; bounds="
                f"`{json.dumps(result['bounds'], sort_keys=True)}`"
            )
        lines.append("")
    return "\n".join(lines)


def _write_confirmation_reports(
    directory,
    rows,
    decisions,
):
    _atomic_write_text(
        directory / "noninferiority.md",
        _noninferiority_markdown(decisions),
    )
    _plot_efficiency_gain(
        directory / "efficiency_gain_by_scenario.png",
        decisions,
    )
    _plot_shape_deltas(
        directory / "shape_deltas_by_scenario.png",
        decisions,
    )
    _plot_pareto(
        directory / "pareto_by_scenario.png",
        rows,
    )
    _plot_runtime_memory(
        directory / "runtime_memory.png",
        rows,
    )


def _screen_cases(preset):
    return (
        tiny_screening_cases()
        if preset == "tiny"
        else screening_cases()
    )


def _confirm_cases(preset, selected):
    return (
        tiny_confirmation_cases(selected)
        if preset == "tiny"
        else confirmation_cases(selected)
    )


def _screen(args):
    output = Path(args.output_dir).resolve()
    cases = _screen_cases(args.preset)
    protocol = resolve_protocol(cases)
    source = _git_state()
    execution_mode = (
        "canonical_sequential"
        if args.jobs == 1
        else "exploratory_parallel"
    )
    canonical_eligible = (
        not source["dirty_worktree"] and args.jobs == 1
    )
    manifest = _manifest(
        args,
        "screening",
        protocol,
        source,
        canonical_eligible=canonical_eligible,
        execution_mode=execution_mode,
    )
    manifest_path = output / "manifest.json"
    _write_json(manifest_path, manifest)
    rows = _execute_cases(protocol, args.jobs)
    screening_dir = output / "screening"
    _write_csv(screening_dir / "results.csv", rows)

    scenarios = tuple(
        dict.fromkeys(case.scenario for case in cases)
    )
    seeds = tuple(dict.fromkeys(case.seed for case in cases))
    selected = select_screening_candidates(
        rows,
        maximum=3,
        expected_scenarios=scenarios,
        expected_seeds=seeds,
    )
    manifest["status"] = "complete"
    manifest["result_rows"] = len(rows)
    manifest["screening_protocol_sha256"] = (
        _protocol_sha256(protocol)
    )
    _write_json(manifest_path, manifest)
    manifest_sha256 = _file_sha256(manifest_path)

    candidates = {
        candidate.identity: candidate
        for candidate in screening_candidates()
    }
    selection = {
        "selection_rule": SELECTION_RULE,
        "selected": selected,
        "selected_candidate_specs": [
            candidate_record(candidates[identity])
            for identity in selected
        ],
        "rejected": {
            candidate.identity: "failed screening gates or rank cutoff"
            for candidate in screening_candidates()
            if candidate.selectable
            and candidate.identity not in selected
        },
        "generated_before_confirmation": True,
        "canonical_eligible": canonical_eligible,
        "source_fingerprint": source[
            "source_fingerprint"
        ],
        "screening_protocol_sha256": (
            manifest["screening_protocol_sha256"]
        ),
        "calibration_ids": sorted(
            protocol.calibrations
        ),
        "geometry_ids": sorted(protocol.geometries),
        "screening_manifest_sha256": manifest_sha256,
    }
    _write_json(
        screening_dir / "selection.json",
        selection,
    )
    _write_screening_reports(screening_dir, rows)
    return 0


def _lineage_mismatches(
    selection,
    screening_manifest,
    screening_manifest_path,
    expected_protocol,
    source,
):
    expected_candidates = {
        candidate.identity: candidate_record(candidate)
        for candidate in screening_candidates()
    }
    expected_specs = [
        expected_candidates[identity]
        for identity in selection.get("selected", ())
        if identity in expected_candidates
    ]
    checks = {
        "source_fingerprint": (
            selection.get("source_fingerprint"),
            source["source_fingerprint"],
        ),
        "screening_protocol_sha256": (
            selection.get("screening_protocol_sha256"),
            _protocol_sha256(expected_protocol),
        ),
        "selected_candidate_specs": (
            selection.get("selected_candidate_specs"),
            expected_specs,
        ),
        "calibration_ids": (
            selection.get("calibration_ids"),
            sorted(expected_protocol.calibrations),
        ),
        "geometry_ids": (
            selection.get("geometry_ids"),
            sorted(expected_protocol.geometries),
        ),
        "screening_manifest_sha256": (
            selection.get("screening_manifest_sha256"),
            _file_sha256(screening_manifest_path),
        ),
        "manifest_source_fingerprint": (
            screening_manifest.get("source_fingerprint"),
            source["source_fingerprint"],
        ),
    }
    return [
        name
        for name, (actual, expected) in checks.items()
        if actual != expected
    ]


def _confirmation_summary(
    *,
    canonical_eligible,
    dirty,
    lineage_mismatch,
    recommendation,
    rows,
    decisions,
):
    sensitivity = decisions["sensitivity"]
    spot_sensitive = sensitivity["spot_aperture"][
        "sensitive"
    ]
    guard = sensitivity["guard_radius"]
    if dirty:
        result = (
            "Exploratory dirty-worktree run; no recommendation."
        )
    elif lineage_mismatch:
        result = (
            "Exploratory mismatched-lineage run; no recommendation."
        )
    elif canonical_eligible and recommendation is not None:
        qualifiers = []
        if spot_sensitive:
            qualifiers.append("Spot-aperture-sensitive")
        if guard["sensitive"]:
            qualifiers.append("Guard-radius-sensitive")
        qualification = (
            f" ({', '.join(qualifiers)})"
            if qualifiers
            else ""
        )
        result = (
            f"Recommended candidate: {recommendation}"
            f"{qualification}"
        )
    else:
        result = "No candidate met every confirmation gate."
    spacings = sorted(
        {
            (
                row["nominal_spacing"],
                row["resolved_spacing"],
            )
            for row in rows
        }
    )
    spacing_text = ", ".join(
        f"{nominal:g}/{resolved:g}"
        for nominal, resolved in spacings
    )
    iterations = [
        row["optimizer_iterations"] for row in rows
    ]
    evaluations = [
        row["objective_gradient_evaluations"]
        for row in rows
    ]
    return f"""# Efficiency Objective Benchmark

## Objective equations

FOI minimizes negative cosine similarity. EFOI adds
`-lambda_eta * Trap efficiency`. MULTI additionally adds regularized
disjoint-Spot imbalance and Guard power. RSS compares unit-sum target intensity
with `I / P_inc`.

## Incident-power normalization

Incident power is frozen as `P_inc = sum(abs(amp)**2)` during objective
preparation. RSS, Trap efficiency, Pattern efficiency, Guard power, and
out-of-Spot power never normalize from a cropped reproduced image.

## Calibrated regions

Spot regions use square apertures fitted once from the ideal single-spot PSF.
Pattern ROI bounds and one-Airy Guard radius remain independent, immutable
measurement conventions shared by every paired objective.

## Nominal and resolved spacings

Reported values are `nominal/resolved`: {spacing_text}.

## Region sensitivity

Every optimized result is remeasured at 75% and 125% Spot aperture width.
Guard sensitivity uses 0.75 and 1.25 Airy radii while keeping Spot aperture and
Pattern ROI fixed. Spot-aperture conclusions are
{"sensitive" if spot_sensitive else "stable"}; Guard-radius sensitivity for the
recommendation is
{"sensitive" if guard["sensitive"] else ("stable" if guard["applies_to_recommendation"] else "not applicable")}.

## Scaling

Each analytic evaluation uses one forward and one inverse FFT:
`O(M^2 log M)` time and `O(M^2)` memory. Sparse region terms add no FFT.

## Convergence and seed sensitivity

Observed optimizer iterations span {min(iterations)} to {max(iterations)};
objective/gradient evaluations span {min(evaluations)} to {max(evaluations)}.
Paired seeds are never dropped. Confirmation bounds use deterministic paired
bootstrap resampling.

## Resource accounting

Artifacts report optimizer iterations, objective/gradient evaluations, forward
FFTs, inverse FFTs, wall time, peak CPU memory, and available GPU peak memory.
Post-optimization measurement propagation is reported separately from optimizer
FFT equality.

## Secondary Pareto interpretation

Trap efficiency versus cosine similarity is diagnostic only. It never overrides
per-scenario noninferiority and positive paired Trap-efficiency gates.

## Selection result

{result}

## Full-scale limitations

Small-mask scalar-Fraunhofer confirmation does not establish performance at a
1200x1200 SLM. Full-scale claims require GPU runs, more seeds, phase
quantization, realistic aberrations, vector-Debye effects, and experimentally
grounded Spot fitting. Candidate weights may require recalibration across array
density and optical configuration.
"""


def _confirm(args):
    if args.jobs != 1:
        raise SystemExit(
            "canonical confirmation requires --jobs 1"
        )
    output = Path(args.output_dir).resolve()
    selection_path = output / "screening" / "selection.json"
    manifest_path = output / "manifest.json"
    if not selection_path.exists():
        raise FileNotFoundError(
            "confirmation requires screening/selection.json"
        )
    if not manifest_path.exists():
        raise FileNotFoundError(
            "confirmation requires screening manifest.json"
        )
    selection = json.loads(selection_path.read_text())
    screening_manifest = json.loads(manifest_path.read_text())
    source = _git_state()
    if source["dirty_worktree"] and not args.allow_dirty:
        raise RuntimeError(
            "canonical confirmation requires a clean worktree; "
            "use --allow-dirty for exploratory output"
        )

    expected_screening = resolve_protocol(
        _screen_cases(args.preset)
    )
    mismatches = _lineage_mismatches(
        selection,
        screening_manifest,
        manifest_path,
        expected_screening,
        source,
    )
    if mismatches and not args.allow_mismatched_selection:
        raise RuntimeError(
            "selection lineage mismatch: "
            + ", ".join(mismatches)
        )

    selected = tuple(selection.get("selected", ()))
    protocol = resolve_protocol(
        _confirm_cases(args.preset, selected)
    )
    canonical_eligible = (
        not source["dirty_worktree"]
        and not mismatches
        and selection.get("canonical_eligible") is True
    )
    manifest = _manifest(
        args,
        "confirmation",
        protocol,
        source,
        canonical_eligible=canonical_eligible,
        execution_mode="canonical_sequential",
    )
    manifest["selection_lineage_mismatches"] = mismatches
    _write_json(manifest_path, manifest)
    rows = _execute_cases(protocol, jobs=1)
    confirmation_dir = output / "confirmation"
    _write_csv(confirmation_dir / "results.csv", rows)

    scenarios = tuple(
        dict.fromkeys(
            resolved.case.scenario
            for resolved in protocol.cases
        )
    )
    seeds = tuple(
        dict.fromkeys(
            resolved.case.seed
            for resolved in protocol.cases
        )
    )
    objectives = tuple(
        dict.fromkeys(
            resolved.case.candidate.identity
            for resolved in protocol.cases
        )
    )
    decisions = confirm_candidates(
        rows,
        bootstrap_seed=BOOTSTRAP_SEED,
        expected_scenarios=scenarios,
        expected_seeds=seeds,
        expected_objectives=objectives,
    )
    recommendation = decisions["recommendation"]
    if not canonical_eligible:
        recommendation = None
        decisions["recommendation"] = None
    _write_confirmation_reports(
        confirmation_dir,
        rows,
        decisions,
    )
    _write_json(
        confirmation_dir / "decisions.json",
        decisions,
    )
    _atomic_write_text(
        output / "summary.md",
        _confirmation_summary(
            canonical_eligible=canonical_eligible,
            dirty=source["dirty_worktree"],
            lineage_mismatch=bool(mismatches),
            recommendation=recommendation,
            rows=rows,
            decisions=decisions,
        ),
    )
    manifest["status"] = "complete"
    manifest["result_rows"] = len(rows)
    manifest["recommendation"] = recommendation
    manifest["spot_aperture_sensitive"] = decisions[
        "sensitivity"
    ]["spot_aperture"]["sensitive"]
    manifest["guard_radius_sensitive"] = decisions[
        "sensitivity"
    ]["guard_radius"]["sensitive"]
    _write_json(manifest_path, manifest)
    return 0


def _parser():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )
    for command in ("screen", "confirm"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument(
            "--preset",
            choices=("canonical", "tiny"),
            default="canonical",
        )
        subparser.add_argument(
            "--jobs",
            type=int,
            default=1,
        )
        subparser.add_argument(
            "--output-dir",
            default=str(
                REPO_ROOT
                / "outputs"
                / "efficiency_benchmark"
            ),
        )
        subparser.add_argument(
            "--allow-dirty",
            action="store_true",
        )
        if command == "confirm":
            subparser.add_argument(
                "--allow-mismatched-selection",
                action="store_true",
            )
    return parser


def main():
    args = _parser().parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    if args.command == "screen":
        return _screen(args)
    return _confirm(args)


if __name__ == "__main__":
    raise SystemExit(main())
