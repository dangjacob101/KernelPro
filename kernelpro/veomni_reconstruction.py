"""CPU-only reconstruction of the manuscript's VeOmni workload and milestones."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


class VeOmniReconstructionError(ValueError):
    """Raised when the durable VeOmni reconstruction drifts from its source data."""


@dataclass(frozen=True)
class DirichletMultinomialSpec:
    experts: int
    total_rows: int
    alpha: float

    def __post_init__(self) -> None:
        if self.experts < 2:
            raise ValueError("experts must be at least two")
        if self.total_rows <= 0:
            raise ValueError("total_rows must be positive")
        if self.alpha <= 0.0:
            raise ValueError("alpha must be positive")


@dataclass(frozen=True)
class SearchMilestone:
    iteration: Optional[int]
    speedup: float
    description: str

    def __post_init__(self) -> None:
        if self.iteration is not None and self.iteration < 0:
            raise ValueError("iteration must be non-negative")
        if self.speedup <= 0.0:
            raise ValueError("speedup must be positive")
        if not self.description:
            raise ValueError("description is required")


def expected_rows_per_expert(spec: DirichletMultinomialSpec) -> float:
    return spec.total_rows / spec.experts


def uniform_multinomial_cv(spec: DirichletMultinomialSpec) -> float:
    """Within-call count CV for uniform multinomial assignment."""

    return math.sqrt((spec.experts - 1) / spec.total_rows)


def dirichlet_multinomial_cv(spec: DirichletMultinomialSpec) -> float:
    """Within-call marginal count CV under a symmetric DM distribution."""

    alpha_0 = spec.experts * spec.alpha
    numerator = (spec.experts - 1) * (spec.total_rows + alpha_0)
    denominator = spec.total_rows * (alpha_0 + 1.0)
    return math.sqrt(numerator / denominator)


def expected_empty_experts(spec: DirichletMultinomialSpec) -> float:
    """Expected categories with zero counts, evaluated through log-gamma."""

    alpha_0 = spec.experts * spec.alpha
    other_alpha = alpha_0 - spec.alpha
    log_zero_probability = (
        math.lgamma(other_alpha + spec.total_rows)
        - math.lgamma(other_alpha)
        + math.lgamma(alpha_0)
        - math.lgamma(alpha_0 + spec.total_rows)
    )
    return spec.experts * math.exp(log_zero_probability)


def independent_pooled_cv(spec: DirichletMultinomialSpec, calls: int) -> float:
    """CV after summing equal-R independent symmetric DM calls by expert ID."""

    if calls <= 0:
        raise ValueError("calls must be positive")
    return dirichlet_multinomial_cv(spec) / math.sqrt(calls)


def alpha_matching_cv(experts: int, total_rows: int, target_cv: float) -> float:
    """Invert the finite-R symmetric DM CV equation for alpha."""

    if experts < 2 or total_rows <= 0 or target_cv <= 0.0:
        raise ValueError("experts, total_rows, and target_cv must be positive")
    scaled = target_cv * target_cv / (experts - 1)
    alpha_0 = total_rows * (1.0 - scaled) / (scaled * total_rows - 1.0)
    if alpha_0 <= 0.0:
        raise ValueError("target CV does not imply a positive symmetric alpha")
    return alpha_0 / experts


def sample_dirichlet_multinomial(
    spec: DirichletMultinomialSpec, *, seed: int
) -> Tuple[int, ...]:
    """Sample one reconstructive fixture; this is not the authors' unknown RNG stream."""

    generator = random.Random(seed)
    gamma_draws = [generator.gammavariate(spec.alpha, 1.0) for _ in range(spec.experts)]
    total = sum(gamma_draws)
    probabilities = [draw / total for draw in gamma_draws]
    assignments = generator.choices(
        range(spec.experts), weights=probabilities, k=spec.total_rows
    )
    counts = [0] * spec.experts
    for expert in assignments:
        counts[expert] += 1
    return tuple(counts)


def cumulative_counts(counts: Sequence[int]) -> Tuple[int, ...]:
    running = 0
    result = []
    for count in counts:
        if count < 0:
            raise ValueError("counts must be non-negative")
        running += count
        result.append(running)
    return tuple(result)


def milestone_transition_ratios(
    milestones: Sequence[SearchMilestone],
) -> Tuple[float, ...]:
    if len(milestones) < 2:
        raise ValueError("at least two milestones are required")
    return tuple(
        current.speedup / previous.speedup
        for previous, current in zip(milestones, milestones[1:])
    )


def validate_veomni_reconstruction(document: Mapping[str, Any]) -> Dict[str, float]:
    """Recompute every locally derived workload and trajectory quantity."""

    if document.get("evidence_kind") != "manuscript_reported_with_local_derived_audit":
        raise VeOmniReconstructionError("VeOmni reconstruction evidence kind changed")
    workload = document.get("workload", {})
    generator = workload.get("synthetic_generator", {})
    spec = DirichletMultinomialSpec(
        experts=generator.get("experts"),
        total_rows=generator.get("total_rows"),
        alpha=generator.get("symmetric_alpha"),
    )
    observed_calls = workload.get("measured_routing_summary", {}).get("observation_count")
    if observed_calls != 1080:
        raise VeOmniReconstructionError("VeOmni measured observation count drifted")
    derived = workload.get("locally_derived", {})
    fixed_shape = workload.get("fixed_shape", {})
    m_dimension = fixed_shape.get("M")
    n_dimension = fixed_shape.get("N")
    top_k = fixed_shape.get("top_k_routing")
    if (
        fixed_shape.get("experts") != spec.experts
        or fixed_shape.get("total_routed_rows") != spec.total_rows
    ):
        raise VeOmniReconstructionError("VeOmni fixed shape and generator disagree")
    required_fixed_shape = {
        "experts": 128,
        "M": 2880,
        "N": 5760,
        "top_k_routing": 4,
        "total_routed_rows": 57768,
    }
    if any(fixed_shape.get(key) != value for key, value in required_fixed_shape.items()):
        raise VeOmniReconstructionError("VeOmni manuscript workload import drifted")
    measured = workload.get("measured_routing_summary", {})
    required_measured = {
        "longbench_v2_samples": 30,
        "moe_layers": 36,
        "observation_count": 1080,
        "reported_within_sample_layer_cv": 2.13,
        "reported_pooled_cv": 0.277,
        "reported_uniform_split_cv": 0.011,
        "dirichlet_multinomial_l1_fit": 0.129,
        "logistic_normal_l1_fit": 0.147,
    }
    if any(measured.get(key) != value for key, value in required_measured.items()):
        raise VeOmniReconstructionError("VeOmni measured-routing import drifted")
    if (spec.experts, spec.total_rows, spec.alpha) != (128, 57768, 0.24):
        raise VeOmniReconstructionError("VeOmni synthetic generator import drifted")
    recomputed = {
        "mean_rows_per_expert": expected_rows_per_expert(spec),
        "implied_token_positions": spec.total_rows / top_k,
        "output_elements": spec.experts * m_dimension * n_dimension,
        "fp16_or_bf16_output_bytes": spec.experts * m_dimension * n_dimension * 2,
        "mathematical_flops": 2 * m_dimension * n_dimension * spec.total_rows,
        "uniform_multinomial_cv": uniform_multinomial_cv(spec),
        "dirichlet_multinomial_cv": dirichlet_multinomial_cv(spec),
        "expected_empty_experts": expected_empty_experts(spec),
        "independent_1080_call_pooled_cv": independent_pooled_cv(spec, observed_calls),
        "alpha_matching_reported_cv_2_13": alpha_matching_cv(
            spec.experts, spec.total_rows, 2.13
        ),
    }
    for key, value in recomputed.items():
        recorded = derived.get(key)
        if not isinstance(recorded, (int, float)) or not math.isclose(
            recorded, value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise VeOmniReconstructionError(f"VeOmni derived workload value drifted: {key}")
    search = document.get("search_path", {})
    if search.get("reported_search_strategy") != "MCTS" or search.get(
        "reported_hardware"
    ) != "single H100":
        raise VeOmniReconstructionError("VeOmni search configuration import drifted")
    reported_rows = search.get("reported_milestones", [])
    if not reported_rows or reported_rows[0].get("iteration") is not None or reported_rows[
        0
    ].get("speedup") != 1.0:
        raise VeOmniReconstructionError("VeOmni baseline milestone drifted")
    milestones = tuple(
        SearchMilestone(
            iteration=item.get("iteration"),
            speedup=item.get("speedup"),
            description=item.get("description"),
        )
        for item in search.get("reported_milestones", [])
        if item.get("iteration") is not None
    )
    expected_iterations = (0, 8, 14, 16, 18)
    if tuple(item.iteration for item in milestones) != expected_iterations:
        raise VeOmniReconstructionError("VeOmni milestone iterations drifted")
    if tuple(item.speedup for item in milestones) != (0.07, 0.78, 0.97, 1.15, 1.23):
        raise VeOmniReconstructionError("VeOmni milestone speedup imports drifted")
    ratios = milestone_transition_ratios(milestones)
    recorded_ratios = tuple(search.get("locally_derived", {}).get("transition_ratios", []))
    if len(ratios) != len(recorded_ratios) or any(
        not math.isclose(actual, recorded, rel_tol=1e-12, abs_tol=1e-12)
        for actual, recorded in zip(ratios, recorded_ratios)
    ):
        raise VeOmniReconstructionError("VeOmni milestone ratios drifted")
    omitted = search.get("locally_derived", {}).get("unreported_iteration_indices", [])
    if omitted != list(range(1, 8)) + list(range(9, 14)) + [15, 17]:
        raise VeOmniReconstructionError("VeOmni omitted iteration set drifted")
    search_derived = search.get("locally_derived", {})
    expected_search_values = {
        "first_to_final_ratio": milestones[-1].speedup / milestones[0].speedup,
        "reported_optimizer_milestone_count": len(milestones),
        "iteration_index_span_inclusive": milestones[-1].iteration + 1,
        "unreported_iteration_index_count": len(omitted),
    }
    for key, value in expected_search_values.items():
        recorded = search_derived.get(key)
        if isinstance(value, float):
            matches = isinstance(recorded, (int, float)) and math.isclose(
                recorded, value, rel_tol=1e-12, abs_tol=1e-12
            )
        else:
            matches = recorded == value
        if not matches:
            raise VeOmniReconstructionError(f"VeOmni derived search value drifted: {key}")
    additional = search.get("reported_additional_search_facts", {})
    required_additional = {
        "other_distinct_correct_kernels_above_baseline": 16,
        "compiled_and_ran_zero_tensor_core_candidates": 37,
        "hmma_regression_tensor_core_ops": 16,
        "hmma_regression_stl": 125,
        "hmma_regression_ldl": 125,
        "winning_reported_warp_occupancy_percent": 18.8,
        "winning_reported_registers_per_thread": 168,
    }
    if any(additional.get(key) != value for key, value in required_additional.items()):
        raise VeOmniReconstructionError("VeOmni additional search imports drifted")
    boundary = document.get("verification_boundary", {})
    if boundary.get("locally_measured") != []:
        raise VeOmniReconstructionError("VeOmni reconstruction claims local measurements")
    return recomputed


def load_and_validate_veomni_reconstruction(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    validate_veomni_reconstruction(document)
    return document
