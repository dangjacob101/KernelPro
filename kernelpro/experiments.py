"""CPU-executable correctness, aggregation, and evidence-validation utilities.

The module contains no hardware execution path. It supplies numerical protocol
primitives for a future benchmark runner and validates caller-provided experiment
records against explicit schemas and invariants.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from numbers import Number
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AllclosePolicy:
    """The correctness tolerances reported by the KernelPro manuscript."""

    absolute_tolerance: float = 1e-2
    relative_tolerance: float = 1e-3
    equal_nan: bool = False

    def __post_init__(self) -> None:
        if self.absolute_tolerance < 0 or self.relative_tolerance < 0:
            raise ValueError("allclose tolerances must be non-negative")


@dataclass(frozen=True)
class AllcloseResult:
    correct: bool
    shape: Tuple[int, ...]
    element_count: int
    mismatch_count: int
    first_mismatch_path: Optional[Tuple[int, ...]]
    first_actual: Optional[Number]
    first_reference: Optional[Number]
    maximum_absolute_error: float
    reason: str


def _shape_and_values(
    value: Any, path: Tuple[int, ...] = ()
) -> Tuple[Tuple[int, ...], List[Tuple[Tuple[int, ...], Number]]]:
    if isinstance(value, (list, tuple)):
        children = [_shape_and_values(item, path + (index,)) for index, item in enumerate(value)]
        if not children:
            return (0,), []
        child_shape = children[0][0]
        if any(shape != child_shape for shape, _ in children[1:]):
            raise ValueError("ragged nested sequences are not tensor-shaped")
        values: List[Tuple[Tuple[int, ...], Number]] = []
        for _, child_values in children:
            values.extend(child_values)
        return (len(children),) + child_shape, values
    if not isinstance(value, Number):
        raise TypeError("allclose inputs must contain only numeric scalars")
    return (), [(path, value)]


def _is_nan(value: Number) -> bool:
    if isinstance(value, complex):
        return math.isnan(value.real) or math.isnan(value.imag)
    return math.isnan(float(value))


def _is_finite(value: Number) -> bool:
    if isinstance(value, complex):
        return math.isfinite(value.real) and math.isfinite(value.imag)
    return math.isfinite(float(value))


def check_allclose(
    actual: Any,
    reference: Any,
    policy: AllclosePolicy = AllclosePolicy(),
) -> AllcloseResult:
    """Check nested numeric sequences with ``torch.allclose``-style semantics.

    The manuscript specifies the tolerances but not a serialized-output format. This
    standard-library implementation is a CPU-testable mirror for scalar and rectangular
    nested-sequence fixtures; a real KernelBench runner should call ``torch.allclose``
    on the original tensors.
    """

    actual_shape, actual_values = _shape_and_values(actual)
    reference_shape, reference_values = _shape_and_values(reference)
    if actual_shape != reference_shape:
        return AllcloseResult(
            correct=False,
            shape=reference_shape,
            element_count=len(reference_values),
            mismatch_count=max(len(actual_values), len(reference_values)),
            first_mismatch_path=None,
            first_actual=None,
            first_reference=None,
            maximum_absolute_error=math.inf,
            reason=f"shape mismatch: actual={actual_shape}, reference={reference_shape}",
        )

    mismatches = 0
    first: Optional[Tuple[Tuple[int, ...], Number, Number]] = None
    maximum_error = 0.0
    for (actual_path, actual_value), (reference_path, reference_value) in zip(
        actual_values, reference_values
    ):
        if actual_path != reference_path:
            raise AssertionError("equal shapes produced unequal scalar paths")
        both_nan = _is_nan(actual_value) and _is_nan(reference_value)
        if both_nan and policy.equal_nan:
            close = True
            error = 0.0
        elif _is_nan(actual_value) or _is_nan(reference_value):
            close = False
            error = math.inf
        elif actual_value == reference_value:
            # Covers equal finite values and equal signed infinities.
            close = True
            error = 0.0
        elif not _is_finite(actual_value) or not _is_finite(reference_value):
            close = False
            error = math.inf
        else:
            error = float(abs(actual_value - reference_value))
            bound = policy.absolute_tolerance + policy.relative_tolerance * float(
                abs(reference_value)
            )
            close = error <= bound
        maximum_error = max(maximum_error, error)
        if not close:
            mismatches += 1
            if first is None:
                first = (actual_path, actual_value, reference_value)

    return AllcloseResult(
        correct=mismatches == 0,
        shape=reference_shape,
        element_count=len(reference_values),
        mismatch_count=mismatches,
        first_mismatch_path=first[0] if first else None,
        first_actual=first[1] if first else None,
        first_reference=first[2] if first else None,
        maximum_absolute_error=maximum_error,
        reason="all elements close" if mismatches == 0 else "one or more elements differ",
    )


def speedup(reference_runtime: float, candidate_runtime: float) -> float:
    """Return baseline/candidate wall-clock speedup for positive runtimes."""

    if reference_runtime <= 0 or candidate_runtime <= 0:
        raise ValueError("runtimes must be positive")
    return reference_runtime / candidate_runtime


def geometric_mean(values: Iterable[float], cap: Optional[float] = None) -> float:
    """Compute the geometric mean, optionally capping each value first."""

    materialized = list(values)
    if not materialized:
        raise ValueError("geometric mean requires at least one value")
    if cap is not None and cap <= 0:
        raise ValueError("cap must be positive")
    if any(value <= 0 for value in materialized):
        raise ValueError("geometric mean inputs must be positive")
    adjusted = [min(value, cap) if cap is not None else value for value in materialized]
    return math.exp(math.fsum(math.log(value) for value in adjusted) / len(adjusted))


def single_observation_geomean_factor(
    new_value: float, old_value: float, task_count: int
) -> float:
    """Return the geometric-mean factor from changing one of ``task_count`` values.

    All other observations cancel, leaving ``(new_value / old_value) ** (1/N)``.
    This is useful for transparent outlier leverage checks without pretending that
    aggregate tables reveal the underlying per-task distribution.
    """

    if new_value <= 0 or old_value <= 0:
        raise ValueError("geometric-mean observations must be positive")
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    return math.exp((math.log(new_value) - math.log(old_value)) / task_count)


def capped_retained_fraction(uncapped: float, capped: float) -> float:
    """Return capped/uncapped geometric mean for an aggregate sensitivity table."""

    if uncapped <= 0 or capped <= 0:
        raise ValueError("geometric means must be positive")
    if capped > uncapped:
        raise ValueError("a capped geometric mean cannot exceed its uncapped value")
    return capped / uncapped


class EvidenceValidationError(ValueError):
    """Raised when experiment evidence loses configuration or provenance integrity."""


CONTROLLED_CONFIGURATION_FIELDS: Tuple[str, ...] = (
    "task_set_id",
    "model",
    "gpu",
    "cloud_instance",
    "search_strategy",
    "iterations",
    "candidates_per_iteration",
    "candidate_budget_per_seed",
    "seeds_per_task",
    "temperature_values",
    "temperature_count",
    "rounds",
    "profiling_feedback",
    "tool_invocation",
    "search_memory",
    "speedup_cap",
    "per_task_selection",
)


def configuration_differences(
    left: Mapping[str, Any], right: Mapping[str, Any]
) -> Tuple[str, ...]:
    """Return protocol fields that make two configurations experimentally distinct."""

    return tuple(
        field
        for field in CONTROLLED_CONFIGURATION_FIELDS
        if left.get(field) != right.get(field)
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceValidationError(message)


def validate_kernelbench_evidence(
    protocol: Mapping[str, Any], experiments: Mapping[str, Any]
) -> Tuple[str, ...]:
    """Validate configuration identity, controlled contrasts, and result provenance.

    Returns non-fatal limitations. Structural mistakes raise
    :class:`EvidenceValidationError`.
    """

    correctness = protocol.get("correctness", {})
    _require(correctness.get("function") == "torch.allclose", "correctness function changed")
    _require(correctness.get("atol") == 1e-2, "correctness atol changed")
    _require(correctness.get("rtol") == 1e-3, "correctness rtol changed")

    task_sets = {item["task_set_id"]: item for item in experiments.get("task_sets", [])}
    _require(len(task_sets) == len(experiments.get("task_sets", [])), "duplicate task_set_id")
    for task_set_id, task_set in task_sets.items():
        level_counts = 0
        for level, level_data in task_set.get("levels", {}).items():
            count = level_data["count"]
            task_ids = level_data.get("task_ids")
            _require(count > 0, f"{task_set_id}/{level} has a non-positive count")
            if task_ids is not None:
                _require(len(task_ids) == count, f"{task_set_id}/{level} task count mismatch")
                _require(len(set(task_ids)) == count, f"{task_set_id}/{level} repeats a task")
            level_counts += count
        _require(level_counts > 0, f"{task_set_id} has no tasks")
    configurations = {
        item["config_id"]: item for item in experiments.get("configurations", [])
    }
    _require(
        len(configurations) == len(experiments.get("configurations", [])),
        "duplicate config_id",
    )

    limitations: List[str] = []
    for config_id, config in configurations.items():
        missing = [field for field in CONTROLLED_CONFIGURATION_FIELDS if field not in config]
        _require(not missing, f"{config_id} lacks controlled fields: {missing}")
        _require(config["task_set_id"] in task_sets, f"{config_id} has unknown task set")
        iterations = config["iterations"]
        per_iteration = config["candidates_per_iteration"]
        budget = config["candidate_budget_per_seed"]
        if iterations is not None and per_iteration is not None:
            _require(
                budget == iterations * per_iteration,
                f"{config_id} candidate budget is inconsistent",
            )
        seed_count = config["seeds_per_task"]
        temperature_count = config["temperature_count"]
        rounds = config["rounds"]
        if seed_count is not None and temperature_count is not None and rounds is not None:
            _require(
                seed_count == temperature_count * rounds,
                f"{config_id} seed design is inconsistent",
            )
        temperatures = config["temperature_values"]
        if temperatures is not None:
            _require(
                temperature_count == len(temperatures),
                f"{config_id} temperature count is inconsistent",
            )
        if seed_count is None:
            limitations.append(f"{config_id}: seeds_per_task is not reported")
        if config["speedup_cap"] is None:
            limitations.append(f"{config_id}: speedup cap is not reported")
        if config["per_task_selection"] == "not_reported":
            limitations.append(f"{config_id}: per_task_selection is not reported")

    result_ids = set()
    for result in experiments.get("reported_results", []):
        result_id = result["result_id"]
        _require(result_id not in result_ids, f"duplicate result_id: {result_id}")
        result_ids.add(result_id)
        config_id = result.get("config_id")
        config_ids = result.get("config_ids")
        if config_id is not None:
            _require(config_id in configurations, f"{result_id} has unknown config_id")
            _require(config_ids is None, f"{result_id} has both config_id and config_ids")
        if config_ids is not None:
            _require(config_id is None, f"{result_id} has both config_id and config_ids")
            _require(len(config_ids) >= 2, f"{result_id} comparison needs at least two configs")
            _require(
                all(item in configurations for item in config_ids),
                f"{result_id} has an unknown comparison config",
            )
            metric_configs = result.get("metrics_by_config")
            if metric_configs is not None:
                _require(
                    set(metric_configs) == set(config_ids),
                    f"{result_id} metrics do not preserve configuration identity",
                )
        _require(result.get("evidence_kind") == "manuscript_reported", f"{result_id} evidence kind")
        provenance = result.get("provenance", {})
        _require(provenance.get("table") or provenance.get("lines"), f"{result_id} lacks provenance")

    contrast_ids = set()
    for contrast in experiments.get("controlled_contrasts", []):
        contrast_id = contrast["contrast_id"]
        _require(contrast_id not in contrast_ids, f"duplicate contrast_id: {contrast_id}")
        contrast_ids.add(contrast_id)
        config_ids = contrast["config_ids"]
        _require(len(config_ids) >= 2, f"{contrast_id} needs at least two configurations")
        _require(all(item in configurations for item in config_ids), f"{contrast_id} unknown config")
        declared = set(contrast["varied_fields"])
        _require(declared <= set(CONTROLLED_CONFIGURATION_FIELDS), f"{contrast_id} bad varied field")
        base = configurations[config_ids[0]]
        observed = set()
        for config_id in config_ids[1:]:
            observed.update(configuration_differences(base, configurations[config_id]))
        _require(
            observed == declared,
            f"{contrast_id} declares {sorted(declared)} but configurations differ on {sorted(observed)}",
        )

    return tuple(sorted(set(limitations)))


def validate_full_benchmark_result(
    full_result: Mapping[str, Any], experiments: Mapping[str, Any]
) -> None:
    """Cross-check the standalone 250-task import and its outlier calculations."""

    scope = full_result["scope"]
    _require(scope["task_count"] == 250, "full benchmark task count changed")
    level_counts = scope["level_task_counts"]
    _require(sum(level_counts.values()) == 250, "full benchmark level counts do not sum to 250")
    _require(
        scope["per_task_observations_available"] is False,
        "aggregate manuscript evidence cannot claim per-task observations",
    )

    configurations = {
        item["config_id"]: item for item in experiments["configurations"]
    }
    config_id = full_result["configuration_id"]
    _require(config_id in configurations, "full benchmark references an unknown configuration")
    stored_config = configurations[config_id]
    imported_config = full_result["configuration"]
    config_mapping = {
        "model": "model",
        "gpu": "gpu",
        "cloud_instance": "cloud_instance",
        "search_strategy": "search_strategy",
        "seeds_per_task": "seeds_per_task",
        "temperature_count": "temperature_count",
        "temperature_values": "temperature_values",
        "rounds": "rounds",
        "iterations": "iterations",
        "candidates_per_iteration": "candidates_per_iteration",
        "candidate_budget_per_seed": "candidate_budget_per_seed",
    }
    for imported_field, stored_field in config_mapping.items():
        _require(
            imported_config[imported_field] == stored_config[stored_field],
            f"full benchmark configuration mismatch: {imported_field}",
        )
    seed_boundary = full_result["seed_aggregation_boundary"]
    _require(imported_config["per_task_seed_aggregation"] == "not_reported", "full benchmark seed aggregation was invented")
    _require(stored_config["per_task_selection"] == "not_reported", "full benchmark catalog invents seed selection")
    _require(seed_boundary["best_of_15_reported"] is False, "full benchmark is mislabeled best-of-15")
    _require(
        seed_boundary["planned_candidate_slots_per_seed"]
        * imported_config["seeds_per_task"]
        == seed_boundary["planned_candidate_slots_across_15_seed_runs_arithmetic"]
        == 900,
        "full benchmark planned-slot arithmetic changed",
    )

    result_records = {item["result_id"]: item for item in experiments["reported_results"]}
    main_record = result_records["main_kernelpro_geomean_and_coverage"]
    comparator_record = result_records["main_kernelblaster_external_comparator"]
    capped_record = result_records["main_kernelpro_capped_geomeans"]
    full_levels = full_result["kernelpro_result"]["levels"]
    capped_levels = full_result["outlier_robustness"]["reported_capped_geometric_means"]
    cap_order = ("no_cap", "cap_100", "cap_50", "cap_20", "cap_10", "cap_5")
    numeric_caps = {"cap_100": 100.0, "cap_50": 50.0, "cap_20": 20.0, "cap_10": 10.0, "cap_5": 5.0}

    for level, task_count in level_counts.items():
        imported = full_levels[level]
        original = main_record["metrics"][level]
        _require(imported["tasks"] == task_count, f"{level} imported task count mismatch")
        _require(imported["solved"] == task_count, f"{level} is not complete coverage")
        _require(
            imported["geometric_mean_speedup"] == original["geometric_mean_speedup"],
            f"{level} main geometric mean mismatch",
        )
        capped = capped_levels[level]
        original_capped = capped_record["metrics"][level]
        _require(
            all(capped[key] == original_capped[key] for key in cap_order),
            f"{level} capped table mismatch",
        )
        previous = math.inf
        for key in cap_order:
            value = capped[key]
            _require(value <= previous, f"{level} cap sensitivity is not monotonic at {key}")
            if key in numeric_caps:
                _require(value <= numeric_caps[key], f"{level} geometric mean exceeds {key}")
            previous = value

    comparator = full_result["external_comparator"]
    _require(
        comparator["system"] == comparator_record["external_system"],
        "external comparator identity mismatch",
    )
    for level in level_counts:
        _require(
            comparator["levels"][level]["geometric_mean_speedup"]
            == comparator_record["metrics"][level]["geometric_mean_speedup"],
            f"{level} external comparator mismatch",
        )
        _require(
            comparator["reported_kernelpro_improvement_percent"][level]
            == comparator_record["reported_kernelpro_improvement_percent"][level],
            f"{level} reported improvement mismatch",
        )

    derived = full_result["outlier_robustness"]["derived_checks"]
    for cap_key in ("cap_100", "cap_10"):
        for level in level_counts:
            uncapped = capped_levels[level]["no_cap"]
            capped = capped_levels[level][cap_key]
            retained = capped_retained_fraction(uncapped, capped)
            stored = derived[cap_key][level]
            _require(
                math.isclose(stored["retained_fraction"], retained, rel_tol=1e-14),
                f"{level}/{cap_key} retained fraction is inconsistent",
            )
            _require(
                math.isclose(
                    stored["uncapped_inflation_over_capped"], 1.0 / retained, rel_tol=1e-14
                ),
                f"{level}/{cap_key} inflation ratio is inconsistent",
            )

    counterfactual = full_result["outlier_robustness"]["counterfactual_single_100x_check"]
    factor_100 = single_observation_geomean_factor(100.0, 1.0, 100)
    factor_50 = single_observation_geomean_factor(100.0, 1.0, 50)
    _require(
        math.isclose(counterfactual["100_task_level_inflation_factor"], factor_100, rel_tol=1e-14),
        "100-task outlier factor is inconsistent",
    )
    _require(
        math.isclose(counterfactual["50_task_level_inflation_factor"], factor_50, rel_tol=1e-14),
        "50-task outlier factor is inconsistent",
    )
    _require(
        math.isclose(
            counterfactual["100_task_level_increase_percent"],
            (factor_100 - 1.0) * 100.0,
            rel_tol=1e-14,
        ),
        "100-task outlier percentage is inconsistent",
    )
    _require(
        math.isclose(
            counterfactual["50_task_level_increase_percent"],
            (factor_50 - 1.0) * 100.0,
            rel_tol=1e-14,
        ),
        "50-task outlier percentage is inconsistent",
    )


def validate_micro_profiling_ablation(
    ablation: Mapping[str, Any], experiments: Mapping[str, Any]
) -> None:
    """Cross-check both profiling controls, treatment, tests, and derived effects."""

    _require(ablation["scope"]["task_count"] == 42, "profiling ablation task count changed")
    _require(
        sum(ablation["scope"]["levels"].values()) == 42,
        "profiling ablation level counts do not sum to 42",
    )
    _require(
        ablation["scope"]["per_task_observations_available"] is False,
        "profiling aggregates cannot claim per-task observations",
    )

    configurations = {
        item["config_id"]: item for item in experiments["configurations"]
    }
    contrasts = {
        item["contrast_id"]: item for item in experiments["controlled_contrasts"]
    }
    contrast = contrasts[ablation["contrast_id"]]
    condition_to_config = {
        name: condition["config_id"] for name, condition in ablation["conditions"].items()
    }
    _require(
        set(condition_to_config.values()) == set(contrast["config_ids"]),
        "profiling condition identities do not match the controlled contrast",
    )
    _require(
        contrast["varied_fields"] == ["profiling_feedback"],
        "profiling contrast varies more than feedback",
    )

    locked = ablation["locked_configuration"]
    locked_mapping = {
        "model": "model",
        "gpu": "gpu",
        "search_strategy": "search_strategy",
        "seeds_per_task": "seeds_per_task",
        "temperature_count": "temperature_count",
        "temperature_values": "temperature_values",
        "rounds": "rounds",
        "iterations": "iterations",
        "candidates_per_iteration": "candidates_per_iteration",
        "candidate_budget_per_seed": "candidate_budget_per_seed",
        "outlier_cap": "speedup_cap",
    }
    for condition_name, config_id in condition_to_config.items():
        config = configurations[config_id]
        for imported_field, config_field in locked_mapping.items():
            _require(
                locked[imported_field] == config[config_field],
                f"{condition_name} locked configuration mismatch: {imported_field}",
            )

    result_record = next(
        item
        for item in experiments["reported_results"]
        if item["result_id"] == "ablation_micro_profiling"
    )
    field_mapping = {
        "solved_correct_and_faster_than_baseline": "solved",
        "task_count": "tasks",
        "fast_1": "pass_rate_fast_1",
        "arithmetic_mean_speedup": "arithmetic_mean_speedup",
        "geometric_mean_speedup": "geometric_mean_speedup",
        "wins": "wins",
        "win_rate": "win_rate",
        "fast_p": "fast_p",
    }
    for condition_name, config_id in condition_to_config.items():
        imported = ablation["reported_results"][condition_name]
        original = result_record["metrics_by_config"][config_id]
        for imported_field, original_field in field_mapping.items():
            _require(
                imported[imported_field] == original[original_field],
                f"{condition_name} result mismatch: {imported_field}",
            )

    imported_tests = ablation["reported_paired_tests"]
    original_tests = result_record["pairwise_wilcoxon_one_sided"]
    _require(len(imported_tests) == len(original_tests) == 3, "profiling test count changed")
    for imported, original in zip(imported_tests, original_tests):
        _require(
            condition_to_config[imported["first"]] == original["first"]
            and condition_to_config[imported["second"]] == original["second"],
            "profiling paired-test comparison mismatch",
        )
        _require(imported["n_nonzero_pairs"] == original["n"], "profiling Wilcoxon n mismatch")
        _require(imported["W"] == original["W"], "profiling Wilcoxon W mismatch")
        _require(imported["p"] == original["p"], "profiling Wilcoxon p mismatch")

    results = ablation["reported_results"]
    derived = ablation["derived_effects"]
    comparisons = (
        ("interpreted_vs_raw", "interpreted_pipeline", "raw_metrics"),
        ("interpreted_vs_no_feedback", "interpreted_pipeline", "no_feedback"),
        ("no_feedback_vs_raw", "no_feedback", "raw_metrics"),
    )
    for derived_name, first_name, second_name in comparisons:
        first = results[first_name]["geometric_mean_speedup"]
        second = results[second_name]["geometric_mean_speedup"]
        ratio = first / second
        _require(
            math.isclose(derived[derived_name]["geometric_mean_ratio"], ratio, rel_tol=1e-14),
            f"{derived_name} geometric-mean ratio mismatch",
        )
        _require(
            math.isclose(
                derived[derived_name]["geometric_mean_increase_percent"],
                (ratio - 1.0) * 100.0,
                rel_tol=1e-14,
            ),
            f"{derived_name} percentage mismatch",
        )

    for threshold in ("1.5", "2", "3", "5", "10"):
        _require(
            results["no_feedback"]["fast_p"][threshold]
            > results["raw_metrics"]["fast_p"][threshold],
            f"raw/no-feedback higher-threshold interpretation failed at {threshold}",
        )


def validate_tool_attribution_external_validity(evidence: Mapping[str, Any]) -> None:
    """Validate per-tool attribution and the six-kernel transfer arithmetic."""

    attribution = evidence["kernelbench_per_tool_attribution"]
    tools = attribution["tools"]
    _require(len(tools) == 8, "per-tool attribution row count changed")
    _require(len({item["tool"] for item in tools}) == 8, "duplicate per-tool attribution row")
    _require(all(item["task_total"] == 42 for item in tools), "per-tool task total changed")
    highest_hit = max(tools, key=lambda item: item["hit_rate"])
    _require(highest_hit["tool"] == "RegisterSpill", "highest-hit tool is inconsistent")
    _require(math.isclose(highest_hit["hit_rate"], 0.182), "RegisterSpill hit rate changed")

    actions = attribution["largest_actions_by_bottleneck"]
    _require(len(actions) == 3, "bottleneck action row count changed")
    highest_action = max(actions, key=lambda item: item["average_improvement"])
    _require(
        highest_action["primary_action"] == "Tensor Core switch"
        and highest_action["tasks"] == 9
        and math.isclose(highest_action["average_improvement"], 6.25),
        "highest-magnitude action is inconsistent",
    )

    external = evidence["outside_kernelbench_controlled_ablation"]
    kernels = external["kernels"]
    _require(len(kernels) == 6, "external ablation kernel count changed")
    _require(len({item["kernel"] for item in kernels}) == 6, "duplicate external kernel")
    with_speedups = [item["with_tools"]["speedup"] for item in kernels]
    with_iterations = [item["with_tools"]["iterations"] for item in kernels]
    _require(all(value is not None for value in with_speedups), "treatment has a missing speedup")
    successful_pairs = [
        item
        for item in kernels
        if item["with_tools"]["status"] == "success"
        and item["without_tools"]["status"] == "success"
    ]
    failed_controls = [item for item in kernels if item["without_tools"]["status"] == "failed"]
    _require(len(successful_pairs) == 5, "matched external pair count changed")
    _require(
        len(failed_controls) == 1 and failed_controls[0]["kernel"] == "fused_moe",
        "external control failure identity changed",
    )

    with_all_geomean = geometric_mean(value for value in with_speedups if value is not None)
    with_all_iterations = math.fsum(with_iterations) / len(with_iterations)
    without_success_speedups = [item["without_tools"]["speedup"] for item in successful_pairs]
    without_success_iterations = [item["without_tools"]["iterations"] for item in successful_pairs]
    without_success_geomean = geometric_mean(
        value for value in without_success_speedups if value is not None
    )
    without_success_iteration_mean = math.fsum(without_success_iterations) / len(
        without_success_iterations
    )

    summary = external["manuscript_summary"]
    _require(round(with_all_geomean, 2) == summary["with_tools_geometric_mean_speedup"], "treatment summary does not reproduce")
    _require(with_all_iterations == summary["with_tools_mean_iterations"], "treatment iteration summary does not reproduce")
    _require(round(without_success_geomean, 2) == summary["without_tools_geometric_mean_speedup"], "control summary does not reproduce on successful rows")
    _require(without_success_iteration_mean == summary["without_tools_mean_iterations"], "control iteration summary does not reproduce on successful rows")

    audit = external["local_aggregate_audit"]
    reproduced_with = audit["reproduced_with_tools_all_6"]
    reproduced_without = audit["reproduced_without_tools_successful_5"]
    _require(math.isclose(reproduced_with["geometric_mean_speedup"], with_all_geomean, rel_tol=1e-14), "recomputed treatment geometric mean drifted")
    _require(reproduced_with["mean_iterations"] == with_all_iterations, "recomputed treatment iterations drifted")
    _require(math.isclose(reproduced_without["geometric_mean_speedup"], without_success_geomean, rel_tol=1e-14), "recomputed control geometric mean drifted")
    _require(reproduced_without["mean_iterations"] == without_success_iteration_mean, "recomputed control iterations drifted")
    displayed = audit["displayed_summary_ratio_unequal_denominators"]
    displayed_ratio = (
        summary["with_tools_geometric_mean_speedup"]
        / summary["without_tools_geometric_mean_speedup"]
    )
    _require(math.isclose(displayed["ratio"], displayed_ratio, rel_tol=1e-14), "displayed unequal-denominator ratio drifted")
    _require(math.isclose(displayed["increase_percent"], (displayed_ratio - 1.0) * 100.0, rel_tol=1e-14), "displayed unequal-denominator percentage drifted")

    matched = audit["matched_successful_5"]
    with_matched_speedups = [item["with_tools"]["speedup"] for item in successful_pairs]
    with_matched_iterations = [item["with_tools"]["iterations"] for item in successful_pairs]
    with_matched_geomean = geometric_mean(with_matched_speedups)
    matched_ratio = with_matched_geomean / without_success_geomean
    with_wins = sum(
        item["with_tools"]["speedup"] > item["without_tools"]["speedup"]
        for item in successful_pairs
    )
    _require(math.isclose(matched["with_tools_geometric_mean_speedup"], with_matched_geomean, rel_tol=1e-14), "matched treatment geometric mean drifted")
    _require(math.isclose(matched["without_tools_geometric_mean_speedup"], without_success_geomean, rel_tol=1e-14), "matched control geometric mean drifted")
    _require(math.isclose(matched["ratio"], matched_ratio, rel_tol=1e-14), "matched external ratio drifted")
    _require(math.isclose(matched["increase_percent"], (matched_ratio - 1.0) * 100.0, rel_tol=1e-14), "matched external percentage drifted")
    _require(matched["with_tools_wins"] == with_wins == 4, "matched treatment win count drifted")
    _require(matched["without_tools_wins"] == len(successful_pairs) - with_wins == 1, "matched control win count drifted")
    _require(matched["with_tools_mean_iterations"] == math.fsum(with_matched_iterations) / 5, "matched treatment iteration mean drifted")
    matched_iteration_reduction = (
        1.0 - matched["with_tools_mean_iterations"] / matched["without_tools_mean_iterations"]
    ) * 100.0
    _require(math.isclose(matched["iteration_reduction_percent"], matched_iteration_reduction, rel_tol=1e-14), "matched iteration reduction drifted")

    failed_as_one = audit["all_6_with_failed_control_scored_1x"]
    without_all_speedups = [
        item["without_tools"]["speedup"]
        if item["without_tools"]["speedup"] is not None
        else 1.0
        for item in kernels
    ]
    without_all_geomean = geometric_mean(without_all_speedups)
    without_all_iteration_mean = math.fsum(
        item["without_tools"]["iterations"] for item in kernels
    ) / len(kernels)
    all_ratio = with_all_geomean / without_all_geomean
    _require(math.isclose(failed_as_one["without_tools_geometric_mean_speedup"], without_all_geomean, rel_tol=1e-14), "failed-as-1x control geometric mean drifted")
    _require(math.isclose(failed_as_one["ratio"], all_ratio, rel_tol=1e-14), "failed-as-1x ratio drifted")
    _require(math.isclose(failed_as_one["increase_percent"], (all_ratio - 1.0) * 100.0, rel_tol=1e-14), "failed-as-1x percentage drifted")
    _require(math.isclose(failed_as_one["without_tools_mean_iterations_including_failure"], without_all_iteration_mean, rel_tol=1e-14), "all-six control iteration mean drifted")
    all_iteration_reduction = (1.0 - with_all_iterations / without_all_iteration_mean) * 100.0
    _require(math.isclose(failed_as_one["iteration_reduction_percent"], all_iteration_reduction, rel_tol=1e-14), "all-six iteration reduction drifted")


def validate_search_strategy_ablation(
    ablation: Mapping[str, Any], experiments: Mapping[str, Any]
) -> None:
    """Validate the MCTS/greedy matched-candidate contrast and derived effects."""

    _require(ablation["scope"]["task_count"] == 42, "search ablation task count changed")
    _require(sum(ablation["scope"]["levels"].values()) == 42, "search level counts changed")
    _require(
        ablation["scope"]["per_task_observations_available"] is False,
        "search aggregates cannot claim per-task observations",
    )
    configurations = {
        item["config_id"]: item for item in experiments["configurations"]
    }
    contrasts = {
        item["contrast_id"]: item for item in experiments["controlled_contrasts"]
    }
    contrast = contrasts[ablation["contrast_id"]]
    condition_to_config = {
        name: condition["config_id"] for name, condition in ablation["conditions"].items()
    }
    _require(set(condition_to_config) == {"greedy", "mcts"}, "search conditions changed")
    _require(
        set(condition_to_config.values()) == set(contrast["config_ids"]),
        "search condition identities do not match the contrast",
    )
    _require(
        contrast["varied_fields"] == ["search_strategy"],
        "search contrast varies more than strategy",
    )

    locked = ablation["locked_configuration"]
    locked_mapping = {
        "model": "model",
        "gpu": "gpu",
        "seeds_per_task": "seeds_per_task",
        "temperature_count": "temperature_count",
        "temperature_values": "temperature_values",
        "rounds": "rounds",
        "iterations_per_seed": "iterations",
        "candidates_per_iteration": "candidates_per_iteration",
        "candidate_slots_per_seed": "candidate_budget_per_seed",
        "speedup_cap": "speedup_cap",
    }
    for condition, config_id in condition_to_config.items():
        config = configurations[config_id]
        for imported_field, config_field in locked_mapping.items():
            _require(
                locked[imported_field] == config[config_field],
                f"{condition} search configuration mismatch: {imported_field}",
            )
    _require(
        locked["candidate_slots_per_seed"]
        == locked["iterations_per_seed"] * locked["candidates_per_iteration"],
        "search per-seed candidate budget is inconsistent",
    )
    _require(
        locked["candidate_slots_per_task_across_15_seeds"]
        == locked["candidate_slots_per_seed"] * locked["seeds_per_task"],
        "search per-task planned candidate slots are inconsistent",
    )
    _require(locked["per_task_selection"] == "not reported", "search ablation invents best-of-seeds selection")
    _require(
        all(configurations[config_id]["per_task_selection"] == "not_reported" for config_id in condition_to_config.values()),
        "search catalog invents seed aggregation",
    )

    result_record = next(
        item
        for item in experiments["reported_results"]
        if item["result_id"] == "ablation_search_strategy"
    )
    results = ablation["reported_results"]
    for condition, config_id in condition_to_config.items():
        imported = results[condition]
        original = result_record["metrics_by_config"][config_id]
        for field in (
            "geometric_mean_speedup",
            "median_speedup",
            "fast_p",
        ):
            _require(imported[field] == original[field], f"{condition} search result mismatch: {field}")
        _require(
            imported["head_to_head_wins"] == original["wins"],
            f"{condition} search wins mismatch",
        )

    total = (
        results["greedy"]["head_to_head_wins"]
        + results["mcts"]["head_to_head_wins"]
        + results["ties"]
    )
    _require(total == ablation["scope"]["task_count"], "search wins and ties do not sum to tasks")
    paired = ablation["reported_paired_test"]
    _require(paired["p"] == result_record["paired_test"]["p"], "search paired p-value mismatch")
    _require(paired["n_nonzero_pairs"] is None and paired["W"] is None, "search test invents missing statistics")

    greedy = results["greedy"]
    mcts = results["mcts"]
    denominator = results["denominator_audit"]
    _require(denominator["declared_task_count"] == 42, "search fast_p declared denominator changed")
    _require(denominator["inferred_display_denominator"] == 37, "search fast_p inferred denominator changed")
    _require(
        denominator["all_nontrivial_rates_resolve_as_integer_counts_over_37"] is True
        and denominator["all_nontrivial_rates_resolve_as_integer_counts_over_42"] is False,
        "search fast_p denominator conclusion changed",
    )
    for condition_name, condition in (("greedy", greedy), ("mcts", mcts)):
        counts = denominator["inferred_counts"][condition_name]
        for threshold, count in counts.items():
            displayed = condition["fast_p"][threshold]
            _require(round(count / 37, 3) == displayed, f"{condition_name} fast_p count mismatch at {threshold}")
    displayed_nontrivial_rates = [
        condition["fast_p"][threshold]
        for condition in (greedy, mcts)
        for threshold in ("1.5", "2", "3", "5", "10")
    ]
    _require(
        not all(
            any(round(candidate / 42, 3) == displayed for candidate in range(43))
            for displayed in displayed_nontrivial_rates
        ),
        "the complete search fast_p vector unexpectedly resolves over 42",
    )
    derived = ablation["derived_effects"]
    geomean_ratio = mcts["geometric_mean_speedup"] / greedy["geometric_mean_speedup"]
    median_ratio = mcts["median_speedup"] / greedy["median_speedup"]
    _require(math.isclose(derived["geometric_mean_ratio"], geomean_ratio, rel_tol=1e-14), "search geometric-mean ratio drifted")
    _require(math.isclose(derived["geometric_mean_increase_percent"], (geomean_ratio - 1.0) * 100.0, rel_tol=1e-14), "search geometric-mean percentage drifted")
    _require(math.isclose(derived["median_ratio"], median_ratio, rel_tol=1e-14), "search median ratio drifted")
    _require(math.isclose(derived["median_increase_percent"], (median_ratio - 1.0) * 100.0, rel_tol=1e-14), "search median percentage drifted")
    decisive = greedy["head_to_head_wins"] + mcts["head_to_head_wins"]
    _require(derived["decisive_tasks"] == decisive, "search decisive task count drifted")
    _require(math.isclose(derived["mcts_share_of_decisive_wins"], mcts["head_to_head_wins"] / decisive, rel_tol=1e-14), "search decisive win share drifted")
    for threshold, greedy_rate in greedy["fast_p"].items():
        displayed_delta = round((mcts["fast_p"][threshold] - greedy_rate) * 100.0, 1)
        _require(
            derived["fast_p_delta_from_displayed_rates_percentage_points"][threshold]
            == displayed_delta,
            f"search displayed fast_p delta drifted at {threshold}",
        )

    for example in ablation["reported_task_examples"]:
        if example["reported_mcts_over_greedy_ratio"] is not None:
            actual = example["mcts_speedup"] / example["greedy_speedup"]
            _require(
                round(actual, 1) == example["reported_mcts_over_greedy_ratio"],
                f"search example ratio drifted for {example['level']} task {example['task']}",
            )


def validate_tool_invocation_ablation(
    ablation: Mapping[str, Any], experiments: Mapping[str, Any]
) -> None:
    """Validate proactive/reactive orchestration without conflating tool availability."""

    _require(ablation["scope"]["task_count"] == 42, "tool-mode task count changed")
    _require(sum(ablation["scope"]["levels"].values()) == 42, "tool-mode level counts changed")
    _require(
        ablation["scope"]["per_task_observations_available"] is False,
        "tool-mode aggregates cannot claim per-task observations",
    )
    configurations = {
        item["config_id"]: item for item in experiments["configurations"]
    }
    contrasts = {
        item["contrast_id"]: item for item in experiments["controlled_contrasts"]
    }
    contrast = contrasts[ablation["contrast_id"]]
    condition_to_config = {
        name: condition["config_id"] for name, condition in ablation["conditions"].items()
    }
    _require(set(condition_to_config) == {"reactive", "proactive"}, "tool-mode conditions changed")
    _require(
        set(condition_to_config.values()) == set(contrast["config_ids"]),
        "tool-mode condition identities do not match the contrast",
    )
    _require(
        contrast["varied_fields"] == ["tool_invocation"],
        "tool-mode contrast varies more than invocation",
    )
    _require(
        ablation["conditions"]["reactive"]["tool_suite"]
        == ablation["conditions"]["proactive"]["tool_suite"]
        == "same 15 tools",
        "tool-mode arms do not expose the same tool suite",
    )

    locked = ablation["locked_configuration"]
    locked_mapping = {
        "model": "model",
        "gpu": "gpu",
        "search_strategy": "search_strategy",
        "seeds_per_task": "seeds_per_task",
        "temperature_values": "temperature_values",
        "temperature_count": "temperature_count",
        "rounds": "rounds",
        "iterations_per_seed": "iterations",
        "candidates_per_iteration": "candidates_per_iteration",
        "candidate_slots_per_seed": "candidate_budget_per_seed",
        "speedup_cap": "speedup_cap",
    }
    for condition, config_id in condition_to_config.items():
        config = configurations[config_id]
        for imported_field, config_field in locked_mapping.items():
            _require(
                locked[imported_field] == config[config_field],
                f"{condition} tool-mode configuration mismatch: {imported_field}",
            )
        _require(
            config["profiling_feedback"] == "full_15_tool_suite",
            f"{condition} lacks the full tool suite",
        )
    _require(
        locked["candidate_slots_per_seed"]
        == locked["iterations_per_seed"] * locked["candidates_per_iteration"],
        "tool-mode per-seed budget is inconsistent",
    )
    _require(
        locked["candidate_slots_per_task_across_10_seeds"]
        == locked["candidate_slots_per_seed"] * locked["seeds_per_task"],
        "tool-mode per-task planned slots are inconsistent",
    )

    profiling_configs = [
        configurations[item]
        for item in contrasts["micro_profiling_feedback"]["config_ids"]
    ]
    _require(
        all(item["seeds_per_task"] == 15 for item in profiling_configs)
        and locked["seeds_per_task"] == 10,
        "tool availability and invocation experiments lost distinct seed identities",
    )

    result_record = next(
        item
        for item in experiments["reported_results"]
        if item["result_id"] == "ablation_tool_invocation_mode"
    )
    results = ablation["reported_results"]
    for condition, config_id in condition_to_config.items():
        imported = results[condition]
        original = result_record["metrics_by_config"][config_id]
        _require(
            imported["geometric_mean_speedup"] == original["geometric_mean_speedup"],
            f"{condition} tool-mode geometric mean mismatch",
        )
        _require(imported["fast_p"] == original["fast_p"], f"{condition} tool-mode fast_p mismatch")
        _require(
            imported["head_to_head_wins"] == original["wins"],
            f"{condition} tool-mode wins mismatch",
        )
    head = result_record["head_to_head"]
    _require(results["decisive_tasks"] == head["decisive_tasks"] == 14, "tool-mode decisive count mismatch")
    _require(results["ties_or_other"] == head["ties_or_other"] == 28, "tool-mode ties mismatch")
    _require(
        results["reactive"]["head_to_head_wins"]
        + results["proactive"]["head_to_head_wins"]
        == results["decisive_tasks"],
        "tool-mode wins do not sum to decisive tasks",
    )
    paired = ablation["reported_paired_test"]
    _require(paired["p"] == result_record["paired_test"]["p"], "tool-mode paired p mismatch")
    _require(paired["W"] is None and paired["n_nonzero_pairs"] is None, "tool-mode invents missing Wilcoxon fields")
    _require(paired["decisive_task_count"] == 14, "tool-mode decisive qualification changed")

    reactive = results["reactive"]
    proactive = results["proactive"]
    derived = ablation["derived_effects"]
    ratio = proactive["geometric_mean_speedup"] / reactive["geometric_mean_speedup"]
    _require(math.isclose(derived["geometric_mean_ratio"], ratio, rel_tol=1e-14), "tool-mode ratio drifted")
    _require(math.isclose(derived["geometric_mean_increase_percent"], (ratio - 1.0) * 100.0, rel_tol=1e-14), "tool-mode percentage drifted")
    _require(math.isclose(derived["proactive_share_of_decisive_wins"], 10 / 14, rel_tol=1e-14), "tool-mode decisive win share drifted")
    _require(derived["candidate_slots_per_task_and_condition"] == 600, "tool-mode derived budget drifted")
    for threshold, reactive_rate in reactive["fast_p"].items():
        displayed_delta = round((proactive["fast_p"][threshold] - reactive_rate) * 100.0, 1)
        _require(
            derived["fast_p_delta_from_displayed_rates_percentage_points"][threshold]
            == displayed_delta,
            f"tool-mode displayed fast_p delta drifted at {threshold}",
        )


def validate_search_memory_ablation(
    ablation: Mapping[str, Any], experiments: Mapping[str, Any]
) -> None:
    """Validate the non-significant memory result and reporting ambiguities."""

    _require(ablation["scope"]["task_count"] == 42, "memory task count changed")
    _require(sum(ablation["scope"]["levels"].values()) == 42, "memory level counts changed")
    _require(
        ablation["scope"]["per_task_observations_available"] is False,
        "memory aggregates cannot claim per-task observations",
    )
    configurations = {
        item["config_id"]: item for item in experiments["configurations"]
    }
    contrasts = {
        item["contrast_id"]: item for item in experiments["controlled_contrasts"]
    }
    contrast = contrasts[ablation["contrast_id"]]
    condition_to_config = {
        name: condition["config_id"] for name, condition in ablation["conditions"].items()
    }
    _require(set(condition_to_config) == {"memory_off", "memory_on"}, "memory conditions changed")
    _require(
        set(condition_to_config.values()) == set(contrast["config_ids"]),
        "memory condition identities do not match the contrast",
    )
    _require(contrast["varied_fields"] == ["search_memory"], "memory contrast varies more than memory")

    locked = ablation["locked_configuration"]
    locked_mapping = {
        "model": "model",
        "gpu": "gpu",
        "search_strategy": "search_strategy",
        "temperature_values": "temperature_values",
        "temperature_count": "temperature_count",
        "seeds_per_task": "seeds_per_task",
        "rounds": "rounds",
        "iterations_per_run": "iterations",
        "candidates_per_iteration": "candidates_per_iteration",
        "candidate_slots_per_run": "candidate_budget_per_seed",
        "speedup_cap": "speedup_cap",
    }
    for condition, config_id in condition_to_config.items():
        config = configurations[config_id]
        for imported_field, config_field in locked_mapping.items():
            _require(
                locked[imported_field] == config[config_field],
                f"{condition} memory configuration mismatch: {imported_field}",
            )
    _require(locked["seeds_per_task"] is None, "memory audit invents a seed count")
    _require(
        locked["candidate_slots_per_run"]
        == locked["iterations_per_run"] * locked["candidates_per_iteration"],
        "memory candidate budget is inconsistent",
    )
    mechanism = ablation["mechanism_audit"]
    _require(
        mechanism["sections"]
        == ["Search Findings", "Errors & Corrections", "Successful Patterns", "Key Files", "Learnings"],
        "memory mechanism sections changed",
    )
    _require("system prompt" in mechanism["prompt_injection"], "memory prompt-injection target changed")
    resource = ablation["resource_equivalence_audit"]
    _require(resource["matched_candidate_slots"] is True, "memory candidate match changed")
    _require(resource["candidate_slots_per_run"] == locked["candidate_slots_per_run"] == 50, "memory resource budget changed")
    _require(resource["memory_on_additional_background_llm_call_opportunities"] == 25, "memory ON extractor-call count changed")
    _require(resource["memory_off_additional_background_llm_call_opportunities"] == 0, "memory OFF extractor-call count changed")
    _require("API cost" in resource["not_matched_or_not_reported"], "memory cost boundary missing")

    result_record = next(
        item
        for item in experiments["reported_results"]
        if item["result_id"] == "ablation_search_memory"
    )
    final = ablation["reported_final_results"]
    for condition, config_id in condition_to_config.items():
        imported = final[condition]
        original = result_record["metrics_by_config"][config_id]
        _require(imported == original, f"{condition} final memory result mismatch")
    head = final["head_to_head_memory_on"]
    original_head = result_record["head_to_head_on_over_off"]
    for field in ("wins", "losses", "ties"):
        _require(head[field] == original_head[field], f"memory head-to-head {field} mismatch")
    _require(head["accounted_tasks"] == head["wins"] + head["losses"] + head["ties"] == 36, "memory accounted task count mismatch")
    _require(head["unaccounted_from_42"] == 42 - head["accounted_tasks"] == 6, "memory omitted task count mismatch")

    paired = final["paired_test"]
    original_paired = result_record["paired_test"]
    for field in ("z", "p", "n"):
        imported_field = "reported_n" if field == "n" else field
        _require(paired[imported_field] == original_paired[field], f"memory paired {field} mismatch")
    _require(paired["log_speedup_p"] == original_paired["log_speedup_p"], "memory log p mismatch")
    _require(paired["significant_at_0_05"] is False and paired["p"] >= 0.05, "memory final significance mislabeled")
    _require(head["wins"] + head["losses"] == 16 and paired["reported_n"] == 36, "memory tie/n ambiguity disappeared")
    _require(
        final["ratio_90_percent_ci"] == result_record["effect"]["ratio_90_percent_ci"],
        "memory confidence interval mismatch",
    )
    _require(final["ratio_90_percent_ci"][0] < 1.0 < final["ratio_90_percent_ci"][1], "memory interval no longer contains 1")

    derived = ablation["derived_final_effects"]
    on = final["memory_on"]
    off = final["memory_off"]
    geometric_ratio = on["geometric_mean_speedup"] / off["geometric_mean_speedup"]
    arithmetic_ratio = on["arithmetic_mean_speedup"] / off["arithmetic_mean_speedup"]
    _require(math.isclose(derived["geometric_mean_ratio_on_over_off"], geometric_ratio, rel_tol=1e-14), "memory geometric ratio drifted")
    _require(math.isclose(derived["geometric_mean_change_percent"], (geometric_ratio - 1.0) * 100.0, rel_tol=1e-14), "memory geometric percentage drifted")
    _require(math.isclose(derived["arithmetic_mean_ratio_on_over_off"], arithmetic_ratio, rel_tol=1e-14), "memory arithmetic ratio drifted")
    _require(math.isclose(derived["arithmetic_mean_change_percent"], (arithmetic_ratio - 1.0) * 100.0, rel_tol=1e-14), "memory arithmetic percentage drifted")
    _require(derived["confidence_interval_contains_1"] is True, "memory interval interpretation drifted")

    convergence = ablation["reported_convergence"]
    original_convergence = result_record["convergence_geometric_mean_best_at_n_capped_25"]
    _require(len(convergence) == len(original_convergence) == 5, "memory convergence row count changed")
    for imported, original in zip(convergence, original_convergence):
        mapping = {
            "N": "N",
            "memory_on_geometric_mean": "on",
            "memory_off_geometric_mean": "off",
            "reported_ratio": "ratio",
            "z": "z",
            "p": "p",
        }
        for imported_field, original_field in mapping.items():
            _require(imported[imported_field] == original[original_field], f"memory convergence mismatch: {imported_field}")
        _require(imported["significant_at_0_05"] is (imported["p"] < 0.05), "memory convergence significance mislabeled")
        _require(round(imported["memory_on_geometric_mean"] / imported["memory_off_geometric_mean"], 3) == imported["reported_ratio"], "memory convergence ratio does not reproduce")
    _require(max(item["N"] for item in convergence) == locked["candidate_slots_per_run"] == 50, "memory convergence depth/budget relation changed")
    _require(
        convergence[-1]["memory_on_geometric_mean"] != final["memory_on"]["geometric_mean_speedup"]
        or convergence[-1]["memory_off_geometric_mean"] != final["memory_off"]["geometric_mean_speedup"],
        "memory final/best@50 discrepancy disappeared",
    )
    _require(all(item["p"] >= 0.05 for item in convergence), "memory convergence became significant at 0.05")

    early = ablation["reported_early_n10_detail"]
    _require(early["memory_on_wins"] + early["memory_off_wins"] + early["remaining_or_tied"] == early["reported_denominator"] == 36, "memory N=10 counts are inconsistent")
    _require(early["p"] == 0.072 and early["p"] >= 0.05, "memory N=10 trend mislabeled")


def load_and_validate_kernelbench_evidence(
    root: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[str, ...]]:
    """Load and validate the checked-in KernelBench evidence package."""

    protocol_path = root / "protocol.json"
    experiments_path = root / "experiments.json"
    full_result_path = root / "full_benchmark_result.json"
    profiling_ablation_path = root / "micro_profiling_ablation.json"
    attribution_path = root / "tool_attribution_external_validity.json"
    search_ablation_path = root / "search_strategy_ablation.json"
    invocation_ablation_path = root / "tool_invocation_ablation.json"
    memory_ablation_path = root / "search_memory_ablation.json"
    with protocol_path.open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)
    with experiments_path.open("r", encoding="utf-8") as handle:
        experiments = json.load(handle)
    with full_result_path.open("r", encoding="utf-8") as handle:
        full_result = json.load(handle)
    with profiling_ablation_path.open("r", encoding="utf-8") as handle:
        profiling_ablation = json.load(handle)
    with attribution_path.open("r", encoding="utf-8") as handle:
        attribution = json.load(handle)
    with search_ablation_path.open("r", encoding="utf-8") as handle:
        search_ablation = json.load(handle)
    with invocation_ablation_path.open("r", encoding="utf-8") as handle:
        invocation_ablation = json.load(handle)
    with memory_ablation_path.open("r", encoding="utf-8") as handle:
        memory_ablation = json.load(handle)
    limitations = validate_kernelbench_evidence(protocol, experiments)
    validate_full_benchmark_result(full_result, experiments)
    validate_micro_profiling_ablation(profiling_ablation, experiments)
    validate_tool_attribution_external_validity(attribution)
    validate_search_strategy_ablation(search_ablation, experiments)
    validate_tool_invocation_ablation(invocation_ablation, experiments)
    validate_search_memory_ablation(memory_ablation, experiments)
    return protocol, experiments, limitations
