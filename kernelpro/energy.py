"""Energy-mode switches, deterministic proxy, and energy-only expert tools."""

from __future__ import annotations

import math
from typing import Mapping, Optional, Tuple

from .guidance import ExpertSurrogate, ToolRegistry
from .models import (
    BottleneckType,
    EnergyConfiguration,
    EnergyMode,
    EnergyProfile,
    EnergyProfileStatus,
    EnergyToolPolicy,
    ProfileResult,
    Severity,
    ToolCategory,
    ToolExecution,
    ToolFinding,
    ToolImplementationLevel,
    ToolRunStatus,
    ToolSpecification,
)


DRAM_BYTES = "energy__dram_bytes"
GLOBAL_LOAD_SECTORS = "energy__global_load_sectors"
SECTORS_PER_REQUEST = "energy__sectors_per_request"
LOCAL_MEMORY_SECTORS = "energy__local_memory_sectors"
INSTRUCTIONS_EXECUTED = "energy__instructions_executed"
SHARED_BANK_CONFLICTS = "energy__shared_bank_conflicts"
SHORT_SCOREBOARD_STALL_PCT = "energy__short_scoreboard_stall_pct"
LONG_SCOREBOARD_STALL_PCT = "energy__long_scoreboard_stall_pct"
BARRIERS_EXECUTED = "energy__barriers_executed"
BARRIER_STALL_PCT = "energy__barrier_stall_pct"
REFERENCE_MEMORY_BOUND = "energy__reference_memory_bound"

ENERGY_PROXY_METRICS = (
    DRAM_BYTES,
    GLOBAL_LOAD_SECTORS,
    SECTORS_PER_REQUEST,
    LOCAL_MEMORY_SECTORS,
    INSTRUCTIONS_EXECUTED,
)

ALL_BOTTLENECKS = frozenset(BottleneckType)


class EnergyMetricError(ValueError):
    """Raised when active energy optimization lacks a required counter."""


def energy_configuration_from_environment(
    environment: Mapping[str, str],
) -> EnergyConfiguration:
    """Parse the two manuscript switches plus explicit local policy parameters."""

    aware = _enabled(environment.get("IFCO_ENERGY_AWARE"))
    measure = _enabled(environment.get("IFCO_ENERGY_MEASURE"))
    if aware and measure:
        raise ValueError("IFCO_ENERGY_AWARE and IFCO_ENERGY_MEASURE are mutually exclusive")
    baseline = _optional_float(environment.get("IFCO_ENERGY_BASELINE_PROXY_PJ"))
    if aware:
        epsilon = _optional_float(environment.get("IFCO_ENERGY_EPSILON"))
        if epsilon is None:
            raise ValueError(
                "energy-aware mode requires explicit IFCO_ENERGY_EPSILON; "
                "the manuscript does not report one"
            )
        if baseline is None:
            raise ValueError(
                "energy-aware mode requires explicit IFCO_ENERGY_BASELINE_PROXY_PJ"
            )
        return EnergyConfiguration(
            mode=EnergyMode.AWARE,
            baseline_proxy_pj=baseline,
            reward_epsilon=epsilon,
        )
    if measure:
        return EnergyConfiguration(
            mode=EnergyMode.MEASURE,
            baseline_proxy_pj=baseline,
        )
    if baseline is not None:
        raise ValueError("baseline energy proxy requires an enabled energy mode")
    return EnergyConfiguration()


def compute_energy_profile(
    profile: ProfileResult,
    configuration: EnergyConfiguration,
) -> Optional[EnergyProfile]:
    if not configuration.switches.collect_proxy:
        return None
    missing = tuple(metric for metric in ENERGY_PROXY_METRICS if metric not in profile.metrics)
    if missing:
        if configuration.mode is EnergyMode.AWARE:
            raise EnergyMetricError(
                "energy-aware mode requires metrics: %s" % ", ".join(missing)
            )
        return EnergyProfile(
            status=EnergyProfileStatus.MISSING_METRICS,
            missing_metrics=missing,
            measurement_metadata={
                "mode": configuration.mode.value,
                "locally_measured": False,
            },
        )

    values = {metric: float(profile.metrics[metric]) for metric in ENERGY_PROXY_METRICS}
    if any(not math.isfinite(value) or value < 0.0 for value in values.values()):
        raise EnergyMetricError("energy proxy metrics must be finite and non-negative")
    weights = configuration.weights
    excess_factor = max(0.0, values[SECTORS_PER_REQUEST] / 4.0 - 1.0)
    terms = {
        "dram": weights.dram_pj_per_byte * values[DRAM_BYTES],
        "uncoalesced": (
            weights.uncoalesced_pj_per_excess_sector
            * values[GLOBAL_LOAD_SECTORS]
            * excess_factor
        ),
        "spill": weights.spill_pj_per_sector * values[LOCAL_MEMORY_SECTORS],
        "instructions": weights.instruction_pj * values[INSTRUCTIONS_EXECUTED],
    }
    proxy_cost = sum(terms.values())
    if proxy_cost <= 0.0:
        raise EnergyMetricError("energy proxy cost must be positive")
    reduction = None
    if configuration.baseline_proxy_pj is not None:
        reduction = configuration.baseline_proxy_pj / proxy_cost
    return EnergyProfile(
        status=EnergyProfileStatus.AVAILABLE,
        proxy_cost_pj=proxy_cost,
        energy_reduction=reduction,
        term_costs_pj=terms,
        measurement_metadata={
            "mode": configuration.mode.value,
            "source": "deterministic_ncu_counter_proxy",
            "locally_measured": False,
        },
    )


def energy_preferences_prompt(configuration: EnergyConfiguration) -> Optional[str]:
    if not configuration.switches.add_prompt_preferences:
        return None
    return (
        "Energy is subordinate to speed. Among speed-equivalent correct candidates, "
        "reduce latency-hidden hardware activity: shared-memory bank replays, spill "
        "traffic, excess global sectors, redundant barriers, and instruction count. "
        "Do not trade measurable speed or correctness for proxy energy."
    )


class BankConflictEnergyTool(ExpertSurrogate):
    def __init__(self, policy: EnergyToolPolicy = EnergyToolPolicy()) -> None:
        self._policy = policy
        self.specification = ToolSpecification(
            name="energy_bank_conflict",
            display_name="BankConflict",
            category=ToolCategory.NCU,
            bottlenecks=ALL_BOTTLENECKS,
            required_metrics=(SHARED_BANK_CONFLICTS, SHORT_SCOREBOARD_STALL_PCT),
            trigger_description=(
                "Shared-memory bank conflicts are present while short-scoreboard stalls "
                "remain below the configured latency-hidden threshold."
            ),
            source_locator="paper/ifco_arr.tex lines 2494-2523",
            display_order=101,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=20,
            implementation_notes="Energy-only tool; bypasses Stage-1 bottleneck filtering.",
            parameters={"low_short_scoreboard_pct": policy.low_short_scoreboard_pct},
        )

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        conflicts = float(metrics[SHARED_BANK_CONFLICTS])
        stall = float(metrics[SHORT_SCOREBOARD_STALL_PCT])
        if conflicts <= 0.0 or stall > self._policy.low_short_scoreboard_pct:
            return _not_triggered(
                self.name,
                "requires conflicts > 0 and short-scoreboard stall <= %.1f%%"
                % self._policy.low_short_scoreboard_pct,
            )
        return _triggered(
            self.name,
            "Latency-hidden shared-memory bank conflicts",
            "%.0f bank-conflict events with %.1f%% short-scoreboard stall"
            % (conflicts, stall),
            "Bank conflicts replay shared-memory transactions even when their latency is hidden.",
            (
                "Pad or swizzle shared-memory layouts to remove bank conflicts.",
                "Re-profile latency and proxy energy after changing the layout.",
            ),
            {"bank_conflicts": conflicts, "short_scoreboard_stall_pct": stall},
        )


class SpillTrafficEnergyTool(ExpertSurrogate):
    def __init__(self, policy: EnergyToolPolicy = EnergyToolPolicy()) -> None:
        self._policy = policy
        self.specification = ToolSpecification(
            name="energy_spill_traffic",
            display_name="SpillTraffic",
            category=ToolCategory.NCU,
            bottlenecks=ALL_BOTTLENECKS,
            required_metrics=(LOCAL_MEMORY_SECTORS, LONG_SCOREBOARD_STALL_PCT),
            trigger_description=(
                "Local-memory spill sectors are present while long-scoreboard stalls "
                "remain below the configured latency-hidden threshold."
            ),
            source_locator="paper/ifco_arr.tex lines 2494-2523",
            display_order=102,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=20,
            implementation_notes="Energy-only tool; bypasses Stage-1 bottleneck filtering.",
            parameters={"low_long_scoreboard_pct": policy.low_long_scoreboard_pct},
        )

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        sectors = float(metrics[LOCAL_MEMORY_SECTORS])
        stall = float(metrics[LONG_SCOREBOARD_STALL_PCT])
        if sectors <= 0.0 or stall > self._policy.low_long_scoreboard_pct:
            return _not_triggered(
                self.name,
                "requires spill sectors > 0 and long-scoreboard stall <= %.1f%%"
                % self._policy.low_long_scoreboard_pct,
            )
        return _triggered(
            self.name,
            "Latency-hidden spill traffic",
            "%.0f local-memory sectors with %.1f%% long-scoreboard stall" % (sectors, stall),
            "Register spills create L1/L2/DRAM activity even when latency is hidden.",
            (
                "Reduce simultaneously live values or split long live ranges.",
                "Validate any launch-bounds or register-cap change against speed.",
            ),
            {"local_memory_sectors": sectors, "long_scoreboard_stall_pct": stall},
        )


class UncoalescedEnergyTool(ExpertSurrogate):
    def __init__(self, policy: EnergyToolPolicy = EnergyToolPolicy()) -> None:
        self._policy = policy
        self.specification = ToolSpecification(
            name="energy_uncoalesced",
            display_name="Uncoalesced",
            category=ToolCategory.NCU,
            bottlenecks=ALL_BOTTLENECKS,
            required_metrics=(SECTORS_PER_REQUEST, REFERENCE_MEMORY_BOUND),
            trigger_description=(
                "Sectors/request exceeds 1.2x the four-sector ideal while the reference "
                "is not classified memory-bound."
            ),
            source_locator="paper/ifco_arr.tex lines 2494-2523",
            display_order=103,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=20,
            implementation_notes="Energy-only tool; bypasses Stage-1 bottleneck filtering.",
            parameters={
                "ideal_sectors_per_request": 4.0,
                "ideal_multiplier": policy.uncoalesced_ideal_multiplier,
            },
        )

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        sectors_per_request = float(metrics[SECTORS_PER_REQUEST])
        memory_bound = bool(metrics[REFERENCE_MEMORY_BOUND])
        threshold = 4.0 * self._policy.uncoalesced_ideal_multiplier
        if sectors_per_request <= threshold or memory_bound:
            return _not_triggered(
                self.name,
                "requires sectors/request > %.1f and a non-memory-bound reference" % threshold,
            )
        return _triggered(
            self.name,
            "Latency-hidden uncoalesced global access",
            "%.2f sectors/request exceeds the %.2f configured threshold"
            % (sectors_per_request, threshold),
            "Excess sectors consume cache/DRAM activity without appearing as the speed bottleneck.",
            (
                "Realign and vectorize global accesses where the layout permits.",
                "Change data layout only if measured latency remains speed-equivalent.",
            ),
            {"sectors_per_request": sectors_per_request, "threshold": threshold},
        )


class RedundantBarrierEnergyTool(ExpertSurrogate):
    def __init__(self, policy: EnergyToolPolicy = EnergyToolPolicy()) -> None:
        self._policy = policy
        self.specification = ToolSpecification(
            name="energy_redundant_barrier",
            display_name="RedundantBarrier",
            category=ToolCategory.NCU,
            bottlenecks=ALL_BOTTLENECKS,
            required_metrics=(BARRIERS_EXECUTED, BARRIER_STALL_PCT),
            trigger_description=(
                "Barrier instructions are present while barrier stall remains near zero."
            ),
            source_locator="paper/ifco_arr.tex lines 2494-2523",
            display_order=104,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=20,
            implementation_notes="Energy-only tool; bypasses Stage-1 bottleneck filtering.",
            parameters={
                "near_zero_barrier_stall_pct": policy.near_zero_barrier_stall_pct,
            },
        )

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        barriers = float(metrics[BARRIERS_EXECUTED])
        stall = float(metrics[BARRIER_STALL_PCT])
        if barriers <= 0.0 or stall > self._policy.near_zero_barrier_stall_pct:
            return _not_triggered(
                self.name,
                "requires barriers > 0 and barrier stall <= %.1f%%"
                % self._policy.near_zero_barrier_stall_pct,
            )
        return _triggered(
            self.name,
            "Latency-hidden redundant barriers",
            "%.0f barriers execute with only %.2f%% barrier stall" % (barriers, stall),
            "Barrier instructions consume issue and synchronization activity despite hidden latency.",
            (
                "Remove barriers not required by a cross-thread dependency.",
                "Use warp-scoped synchronization when the dependency is warp-local.",
            ),
            {"barriers": barriers, "barrier_stall_pct": stall},
        )


def build_energy_tool_registry(
    policy: EnergyToolPolicy = EnergyToolPolicy(),
) -> ToolRegistry:
    return ToolRegistry(
        (
            BankConflictEnergyTool(policy),
            SpillTrafficEnergyTool(policy),
            UncoalescedEnergyTool(policy),
            RedundantBarrierEnergyTool(policy),
        )
    )


def _enabled(value: Optional[str]) -> bool:
    if value is None or not value.strip():
        return False
    normalized = value.strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise ValueError("invalid boolean environment value: %r" % value)


def _optional_float(value: Optional[str]) -> Optional[float]:
    if value is None or not value.strip():
        return None
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("energy environment values must be finite")
    return parsed


def _not_triggered(name: str, reason: str) -> ToolExecution:
    return ToolExecution(name, ToolRunStatus.NOT_TRIGGERED, reason)


def _triggered(
    name: str,
    title: str,
    summary: str,
    root_cause: str,
    recommendations: Tuple[str, ...],
    observed_metrics: Mapping[str, float],
) -> ToolExecution:
    finding = ToolFinding(
        tool_name=name,
        severity=Severity.LOW,
        title=title,
        summary=summary,
        root_cause=root_cause,
        recommendations=recommendations,
        observed_metrics=observed_metrics,
    )
    return ToolExecution(name, ToolRunStatus.TRIGGERED, summary, finding)
