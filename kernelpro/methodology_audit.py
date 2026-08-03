"""Deterministic validation for the manuscript methodology gap audit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .experiments import geometric_mean


class MethodologyAuditError(ValueError):
    """Raised when a durable methodology claim or derivation drifts."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MethodologyAuditError(message)


def _rounds_from_count(count: int, denominator: int, displayed: float) -> bool:
    return round(count / denominator, 3) == displayed


def _some_count_rounds(displayed: float, denominator: int) -> bool:
    return any(round(count / denominator, 3) == displayed for count in range(denominator + 1))


def validate_methodological_gap_audit(evidence: Mapping[str, Any]) -> None:
    """Cross-check arithmetic and non-overstatement boundaries in the audit."""

    _require(evidence["local_gpu_measurements"] == [], "audit invents local GPU evidence")

    memory = evidence["search_memory"]
    mechanism = memory["mechanism"]
    section_names = [item["name"] for item in mechanism["sections"]]
    _require(
        section_names
        == [
            "Search Findings",
            "Errors & Corrections",
            "Successful Patterns",
            "Key Files",
            "Learnings",
        ],
        "search-memory sections changed",
    )
    _require("system prompt" in mechanism["injection"], "memory injection target changed")
    cost = memory["ablation_cost_boundary"]
    config = cost["reported_configuration"]
    _require(
        config["candidate_slots_per_run"]
        == config["iterations"] * config["candidates_per_iteration"]
        == 50,
        "memory candidate-slot arithmetic changed",
    )
    _require("LLM call count" in cost["not_matched_or_not_demonstrated_matched"], "memory call-cost caveat missing")
    _require("25 additional" in cost["deterministic_call_difference"], "memory extractor-call difference changed")

    fast = evidence["mcts_fast_p_denominator"]
    _require(fast["declared_scope_tasks"] == 42, "MCTS declared scope changed")
    for row in fast["rows"]:
        _require(
            _rounds_from_count(row["greedy_exact_count_over_37"], 37, row["greedy_displayed"]),
            f"greedy fast_p does not reproduce at {row['threshold']}",
        )
        _require(
            _rounds_from_count(row["mcts_exact_count_over_37"], 37, row["mcts_displayed"]),
            f"MCTS fast_p does not reproduce at {row['threshold']}",
        )
    displayed_rates = [
        row[key]
        for row in fast["rows"]
        for key in ("greedy_displayed", "mcts_displayed")
    ]
    _require(
        not all(_some_count_rounds(rate, 42) for rate in displayed_rates),
        "the complete fast_p vector unexpectedly resolves over 42",
    )
    _require(
        fast["denominator_check"]["head_to_head_decisive_tasks"] == 29 + 8 == 37,
        "MCTS decisive-task coincidence changed",
    )
    _require("cannot establish" in fast["denominator_check"]["coincidence_interpretation"], "MCTS missing-data restraint disappeared")

    triton = evidence["triton_six_kernel_denominator"]
    rows: Sequence[Mapping[str, Any]] = triton["rows"]
    _require(len(rows) == 6, "Triton row count changed")
    with_iterations = [row["with_tools_iterations"] for row in rows]
    successful = [row for row in rows if row["without_tools_status"] == "success"]
    _require(len(successful) == 5, "Triton matched denominator changed")
    _require(math.fsum(with_iterations) / 6 == 5.0, "Triton treatment iteration mean changed")
    _require(
        math.fsum(row["without_tools_iterations"] for row in successful) / 5 == 7.2,
        "Triton control iteration mean changed",
    )
    with_matched = geometric_mean(row["with_tools_speedup"] for row in successful)
    without_matched = geometric_mean(row["without_tools_speedup"] for row in successful)
    matched = triton["matched_mutually_solved_five"]
    _require(math.isclose(matched["with_tools_geometric_mean_speedup"], with_matched, rel_tol=1e-14), "matched Triton treatment drifted")
    _require(math.isclose(matched["without_tools_geometric_mean_speedup"], without_matched, rel_tol=1e-14), "matched Triton control drifted")
    _require(math.isclose(matched["speedup_ratio"], with_matched / without_matched, rel_tol=1e-14), "matched Triton ratio drifted")
    _require(matched["with_tools_mean_iterations"] == 5.6, "matched Triton treatment iterations changed")
    _require(matched["with_tools_wins"] == 4 and matched["without_tools_wins"] == 1, "matched Triton wins changed")

    energy = evidence["energy_measurement_qualifiers"]
    _require(energy["reported_onboard_sensor_runtime_coverage_approx"] == 0.25, "NVML coverage qualifier changed")
    _require(energy["reported_difference_after_duty_cycle_accounting_vs_external_meter_average"] == 0.35, "NVML average difference changed")
    _require(energy["reported_difference_after_duty_cycle_accounting_vs_external_meter_max"] == 0.65, "NVML maximum difference changed")
    _require("B4" in energy["swish_selection_mechanism"], "Swish B4 attribution missing")
    for tool in ("BankConflict", "SpillTraffic", "Uncoalesced", "RedundantBarrier"):
        _require(tool in energy["swish_selection_mechanism"], f"Swish tool exclusion missing: {tool}")

    cute_steps = [item["name"] for item in evidence["direct_cute_methodology"]["steps"]]
    _require(
        cute_steps
        == [
            "GPU-aware instruction-shape injection",
            "search_cutlass",
            "read_cutlass_file",
            "list_cutlass_directory",
            "check_smem_layout",
            "architectural-constraint mining",
            "pre-compilation validation",
        ],
        "direct CuTe methodology changed",
    )

    profiler = evidence["profiler_pipeline_details"]
    _require("STB_GLOBAL" in profiler["generated_symbol_filtering"], "generated-symbol rule missing")
    _require("duration" in profiler["library_kernel_fallback"], "library fallback changed")
    _require(profiler["nsys_gap_threshold"] == "max(1% of end-to-end time, 5 microseconds)", "NSYS gap rule changed")
    _require(
        profiler["feedback_order"]
        == [
            "SASS analysis",
            "NSYS timeline summary",
            "tool-generated bottleneck analysis with severity and recommendations",
            "NCU metrics grouped by compute, memory, occupancy, and stalls",
        ],
        "profiler feedback order changed",
    )

    under = evidence["under_emphasized_results"]
    _require(len(under["per_tool_rows"]) == 8, "per-tool table is incomplete")
    _require(under["memory_action_result"]["tasks"] == 6, "memory-action task count changed")
    _require(under["memory_action_result"]["average_improvement"] == 3.48, "memory-action average changed")
    _require(under["plateau_result"]["full_pipeline_correct_but_not_faster_trajectories"] == "0/62", "plateau numerator changed")
    _require(under["veomni_diagnostics"]["zero_tensor_core_candidates"] == 37, "VeOmni zero-TC count changed")
    _require("250 spill" in under["veomni_diagnostics"]["hmma_regression"], "VeOmni spill diagnosis changed")
    _require("18.8%" in under["veomni_diagnostics"]["late_occupancy_diagnosis"], "VeOmni occupancy diagnosis changed")

    release = evidence["release_and_production_claims"]["manuscript_claims"]
    _require(len(release) == 4, "release claim coverage changed")
    flashinfer = next(item for item in release if "FlashInfer" in item["claim"])
    _require(flashinfer["identifiers_in_comment"] == [3522, 3523, 3524, 3535, 3542, 3607], "FlashInfer identifiers changed")

    full = evidence["full_250_seed_boundary"]
    _require(full["per_task_seed_aggregation"] is None, "full-250 seed aggregation invented")
    _require(full["best_of_15_supported"] is False, "full-250 best-of-15 overstatement returned")
    _require(full["planned_slots_per_seed"] * 15 == full["planned_slots_across_15_seed_runs_arithmetic"] == 900, "full-250 slot arithmetic changed")


def validate_methodology_against_manuscript(
    evidence: Mapping[str, Any], manuscript: str
) -> None:
    """Require direct source anchors for every audited methodology family."""

    validate_methodological_gap_audit(evidence)
    anchors = {
        "memory background call": "a separate background LLM call",
        "memory search findings": r"\texttt{Search Findings}",
        "memory errors": r"\texttt{Errors \& Corrections}",
        "memory successful patterns": r"\texttt{Successful Patterns}",
        "memory key files": r"\texttt{Key Files}",
        "memory learnings": r"\texttt{Learnings}",
        "memory system prompt": "injected into the Programmer Agent's system prompt",
        "MCTS fast_p 1.5 row": r"0.649 & \textbf{0.757}",
        "MCTS fast_p 2 row": r"0.595 & \textbf{0.703}",
        "Triton fused_moe row": r"\texttt{fused\_moe}               & 3.26$\times$ & 2  & Failed       & 10",
        "Triton displayed means": r"\textbf{Geo Mean}                 & \textbf{2.02$\times$} & \textbf{5.0} & 1.49$\times$ & 7.2",
        "vec_matmul occupancy": r"shared memory limiting occupancy to 2\%",
        "NVML coverage": r"samples only $\sim$25\% of the runtime",
        "NVML external meter": "relative to an external power",
        "Swish B4": "instruction-count term (B4)",
        "CUTLASS search": r"\texttt{search\_cutlass}",
        "CUTLASS ranged read": "Read specific files with line ranges",
        "CUTLASS directory": "Directory listing for navigation",
        "CUTLASS preflight": r"\texttt{check\_smem\_layout}",
        "constraint mining": "a constraint mining tool pre-extracts hard architectural requirements",
        "pre-compilation validation": "validates generated code against these requirements before compilation",
        "generated symbols": r"filtering for \texttt{STB\_GLOBAL} entry points",
        "library duration fallback": "fallback to duration-based kernel selection for library-call solutions",
        "adaptive NSYS gap": r"\max(1\%\ \text{of end-to-end time},\ 5\mu\text{s})",
        "Stage 1 disagreement": "on disagreement, \\model defers to the theoretical bound",
        "feedback starts with SASS": "The resulting prompt structure follows a consistent format: SASS analysis results",
        "feedback then NSYS": "followed by an nsys timeline summary",
        "feedback ends with NCU": "finally ncu metrics organized by category",
        "correct-slow plateau": r"0/62 trajectories stuck at 1.0$\times$",
        "VeOmni HMMA spill": r"\texttt{16 TC ops (HMMA:16), STL:125 LDL:125}",
        "VeOmni occupancy": r"latency-bound at $18.8\%$ warp occupancy",
        "FlashInfer production": r"submitted 6 PRs to FlashInfer (1 merged, 5 under review)",
        "250 solution plan": r"open-source \model's generated solutions for all 250 KernelBench tasks",
        "complete tool release": "open-source release for the complete set and their full definitions",
        "default seeds": "15 seeds per task",
    }
    missing = [name for name, fragment in anchors.items() if fragment not in manuscript]
    _require(not missing, "manuscript anchors missing: " + ", ".join(missing))


def load_and_validate_methodological_gap_audit(path: Path) -> Mapping[str, Any]:
    """Load the durable JSON audit and validate it."""

    with path.open("r", encoding="utf-8") as handle:
        evidence = json.load(handle)
    validate_methodological_gap_audit(evidence)
    return evidence
