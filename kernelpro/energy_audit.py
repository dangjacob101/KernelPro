"""Deterministic arithmetic and evidence checks for the energy-aware extension."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Mapping


class EnergyAuditError(ValueError):
    """Raised when the manuscript-derived energy record loses its claim boundaries."""


def relative_reduction(control: float, treatment: float) -> float:
    if control <= 0.0 or treatment < 0.0:
        raise ValueError("control must be positive and treatment non-negative")
    return (control - treatment) / control


def rounded_speed_runtime_divergence(displayed_speedup: float, decimals: int) -> float:
    """Largest runtime ratio difference hidden by equal conventionally rounded speedups."""

    if displayed_speedup <= 0.0 or decimals < 0:
        raise ValueError("speedup must be positive and decimals non-negative")
    half_unit = 0.5 * 10 ** (-decimals)
    lower = displayed_speedup - half_unit
    upper = displayed_speedup + half_unit
    if lower <= 0.0:
        raise ValueError("rounding interval includes a non-positive speedup")
    return upper / lower - 1.0


def power_reduction_bounds_from_rounded_speed(
    control_energy: float,
    treatment_energy: float,
    displayed_speedup: float,
    decimals: int,
) -> tuple[float, float]:
    """Conditional average-dynamic-power reduction range under equal rounded speedups."""

    if control_energy <= 0.0 or treatment_energy < 0.0:
        raise ValueError("energy values must be non-negative with positive control")
    half_unit = 0.5 * 10 ** (-decimals)
    lower_speed = displayed_speedup - half_unit
    upper_speed = displayed_speedup + half_unit
    if lower_speed <= 0.0:
        raise ValueError("rounding interval includes a non-positive speedup")
    energy_ratio = treatment_energy / control_energy
    minimum_treatment_runtime_ratio = lower_speed / upper_speed
    maximum_treatment_runtime_ratio = upper_speed / lower_speed
    lower_power_reduction = 1.0 - energy_ratio / minimum_treatment_runtime_ratio
    upper_power_reduction = 1.0 - energy_ratio / maximum_treatment_runtime_ratio
    return tuple(sorted((lower_power_reduction, upper_power_reduction)))


def validate_energy_extension(document: Mapping[str, Any]) -> Dict[str, float]:
    if document.get("evidence_kind") != "manuscript_reported_with_local_derived_audit":
        raise EnergyAuditError("energy evidence kind changed")
    result = document.get("matched_speed_result", {})
    speed_only = result.get("speed_only", {})
    energy_aware = result.get("energy_aware", {})
    required_speed_only = {
        "displayed_speedup": 2.52,
        "dynamic_energy_mj": 2038,
        "sass_instruction_count": 216,
    }
    required_energy_aware = {
        "displayed_speedup": 2.52,
        "dynamic_energy_mj": 1802,
        "sass_instruction_count": 56,
    }
    if any(speed_only.get(key) != value for key, value in required_speed_only.items()):
        raise EnergyAuditError("speed-only energy result import drifted")
    if any(energy_aware.get(key) != value for key, value in required_energy_aware.items()):
        raise EnergyAuditError("energy-aware result import drifted")
    protocol = document.get("measurement_protocol", {})
    required_protocol = {
        "window_seconds_approx": 2,
        "repetitions": 30,
        "reported_a100_idle_power_watts": 76.7,
        "example_locked_clock_mhz": 1410,
        "reported_onboard_sensor_runtime_coverage_approx": 0.25,
        "reported_duty_cycle_accounting_difference_vs_external_meter_average": 0.35,
        "reported_duty_cycle_accounting_difference_vs_external_meter_max": 0.65,
        "device_total_not_kernel_attributed": True,
    }
    if any(protocol.get(key) != value for key, value in required_protocol.items()):
        raise EnergyAuditError("energy protocol import drifted")
    reward = document.get("search_objective", {})
    if reward.get("epsilon_value_reported") is not False:
        raise EnergyAuditError("energy epsilon reporting boundary drifted")
    energy_tools = document.get("energy_only_tools", {})
    if energy_tools.get("swish_result_attributed_to_tools") is not False:
        raise EnergyAuditError("Swish is incorrectly attributed to energy-only tools")
    if energy_tools.get("swish_reported_signal") != "B4 instruction-count reward term":
        raise EnergyAuditError("Swish B4 attribution drifted")
    derived = result.get("locally_derived", {})
    power_lower, power_upper = power_reduction_bounds_from_rounded_speed(
        2038, 1802, 2.52, 2
    )
    recomputed = {
        "energy_reduction_fraction": relative_reduction(2038, 1802),
        "energy_ratio": 1802 / 2038,
        "instruction_reduction_fraction": relative_reduction(216, 56),
        "instruction_ratio": 56 / 216,
        "max_runtime_divergence_hidden_by_equal_rounded_speedups": (
            rounded_speed_runtime_divergence(2.52, 2)
        ),
        "conditional_minimum_dynamic_power_reduction": power_lower,
        "conditional_maximum_dynamic_power_reduction": power_upper,
    }
    for key, value in recomputed.items():
        recorded = derived.get(key)
        if not isinstance(recorded, (int, float)) or not math.isclose(
            recorded, value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise EnergyAuditError(f"derived energy value drifted: {key}")
    claims = document.get("claim_assessment", [])
    status_by_id = {claim.get("claim_id"): claim.get("status") for claim in claims}
    protected = {
        "reported_energy_arithmetic": "supported",
        "speed_independence": "partially_supported",
        "strict_lexicographic_weighted_sum": "contradicted",
        "statistical_reliability": "not_verifiable",
        "causal_selection_mechanism": "not_verifiable",
    }
    for claim_id, status in protected.items():
        if status_by_id.get(claim_id) != status:
            raise EnergyAuditError(f"protected energy claim drifted: {claim_id}")
    boundary = document.get("verification_boundary", {})
    if boundary.get("locally_measured") != []:
        raise EnergyAuditError("energy audit claims local measurements")
    return recomputed


def load_and_validate_energy_extension(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        document = json.load(handle)
    validate_energy_extension(document)
    return document
