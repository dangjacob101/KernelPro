"""Unified expert-surrogate registry and deterministic guidance execution."""

from abc import ABC, abstractmethod
from typing import Callable, Dict, Iterable, Mapping, Optional, Tuple

from .models import (
    BottleneckType,
    EnergyConfiguration,
    ExpertGuidance,
    PreparedCandidate,
    ProfileResult,
    ReferenceAnalysis,
    Severity,
    ToolCategory,
    ToolExecution,
    ToolFinding,
    ToolImplementationLevel,
    ToolRunStatus,
    ToolSpecification,
)


COMPUTE_AFFINITY = frozenset(
    (BottleneckType.COMPUTE_BOUND, BottleneckType.LATENCY_BOUND, BottleneckType.MIXED)
)
MEMORY_AFFINITY = frozenset(
    (BottleneckType.MEMORY_BOUND, BottleneckType.LATENCY_BOUND, BottleneckType.MIXED)
)
LATENCY_AFFINITY = frozenset((BottleneckType.LATENCY_BOUND, BottleneckType.MIXED))
OCCUPANCY_AFFINITY = frozenset(
    (
        BottleneckType.COMPUTE_BOUND,
        BottleneckType.MEMORY_BOUND,
        BottleneckType.LATENCY_BOUND,
        BottleneckType.MIXED,
    )
)
LAUNCH_AFFINITY = frozenset(
    (BottleneckType.LAUNCH_OVERHEAD, BottleneckType.LATENCY_BOUND, BottleneckType.MIXED)
)


class ExpertSurrogate(ABC):
    """One interface for executable and catalog-only expert heuristics."""

    specification: ToolSpecification

    @abstractmethod
    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        """Return an explicit execution status and optional semantic finding."""

    @property
    def name(self) -> str:
        return self.specification.name


class CatalogOnlyExpertSurrogate(ExpertSurrogate):
    """Visible registry entry whose executable analysis is not yet specified."""

    def __init__(self, specification: ToolSpecification) -> None:
        if specification.implementation_level is not ToolImplementationLevel.CATALOG_ONLY:
            raise ValueError("catalog-only surrogate requires a catalog-only specification")
        self.specification = specification

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        return ToolExecution(
            tool_name=self.name,
            status=ToolRunStatus.CATALOG_ONLY,
            reason=self.specification.implementation_notes,
        )


class UserDefinedExpertSurrogate(ExpertSurrogate):
    """Validated wrapper for a trusted in-process user analyzer callback."""

    def __init__(
        self,
        specification: ToolSpecification,
        analyzer: Callable[[str, Mapping[str, float]], ToolExecution],
    ) -> None:
        if specification.implementation_level is not ToolImplementationLevel.DEEP:
            raise ValueError("user-defined executable tools require deep implementation level")
        self.specification = specification
        self._analyzer = analyzer

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        execution = self._analyzer(kernel_name, metrics)
        if not isinstance(execution, ToolExecution):
            raise TypeError("user analyzer must return ToolExecution")
        if execution.tool_name != self.name:
            raise ValueError(
                "user analyzer returned tool_name %r, expected %r"
                % (execution.tool_name, self.name)
            )
        if execution.finding is not None and execution.finding.tool_name != self.name:
            raise ValueError("user analyzer finding tool_name does not match its registry name")
        return execution


class ToolRegistry:
    def __init__(self, tools: Iterable[ExpertSurrogate] = ()) -> None:
        self._tools: Dict[str, ExpertSurrogate] = {}
        for tool in tools:
            self.register(tool)

    @classmethod
    def manuscript_default(cls) -> "ToolRegistry":
        return build_manuscript_tool_registry()

    def register(self, tool: ExpertSurrogate) -> None:
        if not isinstance(tool, ExpertSurrogate):
            raise TypeError("registered tools must implement ExpertSurrogate")
        if tool.name in self._tools:
            raise ValueError("expert surrogate already registered: %s" % tool.name)
        self._tools[tool.name] = tool

    def register_function(
        self,
        specification: ToolSpecification,
    ) -> Callable[
        [Callable[[str, Mapping[str, float]], ToolExecution]],
        Callable[[str, Mapping[str, float]], ToolExecution],
    ]:
        """Return a decorator that adds one trusted user callback to this registry."""

        def decorator(
            analyzer: Callable[[str, Mapping[str, float]], ToolExecution],
        ) -> Callable[[str, Mapping[str, float]], ToolExecution]:
            self.register(UserDefinedExpertSurrogate(specification, analyzer))
            return analyzer

        return decorator

    def unregister(self, name: str) -> ExpertSurrogate:
        try:
            return self._tools.pop(name)
        except KeyError as error:
            raise KeyError("unknown expert surrogate: %s" % name) from error

    def replace(self, tool: ExpertSurrogate) -> None:
        if not isinstance(tool, ExpertSurrogate):
            raise TypeError("replacement tools must implement ExpertSurrogate")
        if tool.name not in self._tools:
            raise KeyError("cannot replace unregistered expert surrogate: %s" % tool.name)
        self._tools[tool.name] = tool

    def get(self, name: str) -> ExpertSurrogate:
        try:
            return self._tools[name]
        except KeyError as error:
            raise KeyError("unknown expert surrogate: %s" % name) from error

    def relevant(self, bottleneck: BottleneckType) -> Tuple[ExpertSurrogate, ...]:
        return tuple(
            tool for tool in self.tools if bottleneck in tool.specification.bottlenecks
        )

    @property
    def tools(self) -> Tuple[ExpertSurrogate, ...]:
        return tuple(
            sorted(
                self._tools.values(),
                key=lambda tool: (
                    tool.specification.display_order,
                    tool.specification.name,
                ),
            )
        )

    @property
    def catalog(self) -> Tuple[ToolSpecification, ...]:
        return tuple(tool.specification for tool in self.tools)

    @property
    def implementation_summary(self) -> Mapping[str, int]:
        return {
            level.value: sum(
                specification.implementation_level is level
                for specification in self.catalog
            )
            for level in ToolImplementationLevel
        }

    def catalog_records(self) -> Tuple[Mapping[str, object], ...]:
        """Return the complete registry as deterministic JSON-compatible records."""

        return tuple(
            {
                "name": specification.name,
                "display_name": specification.display_name,
                "category": specification.category.value,
                "bottlenecks": tuple(
                    sorted(bottleneck.value for bottleneck in specification.bottlenecks)
                ),
                "required_metrics": specification.required_metrics,
                "trigger_description": specification.trigger_description,
                "source_locator": specification.source_locator,
                "display_order": specification.display_order,
                "implementation_level": specification.implementation_level.value,
                "execution_priority": specification.execution_priority,
                "implementation_notes": specification.implementation_notes,
                "parameters": {
                    name: specification.parameters[name]
                    for name in sorted(specification.parameters)
                },
            }
            for specification in self.catalog
        )


class SemanticGuidanceEngine:
    """Evaluate the full registry deterministically and aggregate deep findings."""

    def __init__(
        self,
        registry: ToolRegistry,
        energy_registry: Optional[ToolRegistry] = None,
    ) -> None:
        self._registry = registry
        self._energy_registry = energy_registry

    @property
    def catalog(self) -> Tuple[ToolSpecification, ...]:
        return self._registry.catalog

    @property
    def energy_catalog(self) -> Tuple[ToolSpecification, ...]:
        return self._resolved_energy_registry(EnergyConfiguration()).catalog

    def advise(
        self,
        reference: ReferenceAnalysis,
        candidate: PreparedCandidate,
        profile: ProfileResult,
        energy: EnergyConfiguration = EnergyConfiguration(),
    ) -> ExpertGuidance:
        executions = []
        finding_pairs = []
        skipped: Dict[str, str] = {}

        for tool in self._registry.tools:
            specification = tool.specification
            if reference.bottleneck not in specification.bottlenecks:
                execution = ToolExecution(
                    tool_name=tool.name,
                    status=ToolRunStatus.FILTERED,
                    reason="not relevant to %s" % reference.bottleneck.value,
                )
            elif specification.implementation_level is ToolImplementationLevel.CATALOG_ONLY:
                execution = tool.evaluate(candidate.candidate.candidate_id, profile.metrics)
                skipped[tool.name] = execution.reason
            else:
                missing = tuple(
                    metric
                    for metric in specification.required_metrics
                    if metric not in profile.metrics
                )
                if missing:
                    execution = ToolExecution(
                        tool_name=tool.name,
                        status=ToolRunStatus.MISSING_METRICS,
                        reason="missing required metrics: %s" % ", ".join(missing),
                    )
                    skipped[tool.name] = execution.reason
                else:
                    execution = tool.evaluate(
                        candidate.candidate.candidate_id,
                        profile.metrics,
                    )

            executions.append(execution)
            if execution.finding is not None:
                finding_pairs.append((specification, execution.finding))

        finding_pairs.sort(
            key=lambda item: (
                -(item[0].execution_priority or 0),
                item[0].display_order,
                item[0].name,
            )
        )
        energy_executions = []
        energy_finding_pairs = []
        if energy.switches.run_energy_tools:
            energy_metrics = dict(profile.metrics)
            energy_metrics["energy__reference_memory_bound"] = float(
                reference.bottleneck is BottleneckType.MEMORY_BOUND
            )
            for tool in self._resolved_energy_registry(energy).tools:
                specification = tool.specification
                missing = tuple(
                    metric
                    for metric in specification.required_metrics
                    if metric not in energy_metrics
                )
                if missing:
                    execution = ToolExecution(
                        tool_name=tool.name,
                        status=ToolRunStatus.MISSING_METRICS,
                        reason="missing required metrics: %s" % ", ".join(missing),
                    )
                else:
                    execution = tool.evaluate(
                        candidate.candidate.candidate_id,
                        energy_metrics,
                    )
                energy_executions.append(execution)
                if execution.finding is not None:
                    energy_finding_pairs.append((specification, execution.finding))
            energy_finding_pairs.sort(
                key=lambda item: (
                    -(item[0].execution_priority or 0),
                    item[0].display_order,
                    item[0].name,
                )
            )

        return ExpertGuidance(
            bottleneck=reference.bottleneck,
            findings=tuple(finding for _, finding in finding_pairs),
            skipped_tools=skipped,
            executions=tuple(executions),
            energy_findings=tuple(finding for _, finding in energy_finding_pairs),
            energy_executions=tuple(energy_executions),
        )

    def _resolved_energy_registry(
        self,
        energy: EnergyConfiguration,
    ) -> ToolRegistry:
        if self._energy_registry is not None:
            return self._energy_registry
        # Lazy import avoids coupling the core registry module to optional energy tools.
        from .energy import build_energy_tool_registry

        return build_energy_tool_registry(energy.tool_policy)


class WarpStallTool(ExpertSurrogate):
    stall_high = 40.0
    stall_critical = 60.0
    metric_by_stall = {
        "memory_dependency": "smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct",
        "short_scoreboard": "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
        "long_scoreboard": "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        "barrier": "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
        "branch_resolving": "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct",
    }
    specification = ToolSpecification(
        name="warp_stall_analyzer",
        display_name="WarpStall",
        category=ToolCategory.NCU,
        bottlenecks=LATENCY_AFFINITY,
        required_metrics=tuple(metric_by_stall.values()),
        trigger_description="Dominant warp stall is at least 40%; critical at 60%.",
        source_locator="paper/ifco_arr.tex lines 1068-1076 and 1184-1238",
        display_order=9,
        implementation_level=ToolImplementationLevel.DEEP,
        execution_priority=80,
        implementation_notes="Complete appendix listing adapted to the local contract.",
        parameters={"stall_high_percent": 40.0, "stall_critical_percent": 60.0},
    )

    _root_causes = {
        "memory_dependency": (
            "Warps are waiting for memory operations: global-memory latency, "
            "uncoalesced access, or too little parallel work to hide latency."
        ),
        "short_scoreboard": (
            "Warps are waiting for shared-memory or texture operations, commonly "
            "because of bank conflicts or synchronization overhead."
        ),
        "long_scoreboard": (
            "Warps are waiting for long-latency global loads, texture fetches, or atomics."
        ),
        "barrier": (
            "Warps are waiting at block barriers because of load imbalance, excess "
            "synchronization, or divergent execution time."
        ),
        "branch_resolving": (
            "Warps are waiting for data-dependent or thread-dependent branch conditions."
        ),
    }
    _recommendations = {
        "memory_dependency": (
            "Cache reused data in shared memory.",
            "Use aligned vectorized loads where the layout permits.",
            "Make global-memory accesses coalesced.",
            "Software-pipeline independent memory and compute work.",
        ),
        "short_scoreboard": (
            "Check and pad shared-memory layouts to remove bank conflicts.",
            "Use registers for thread-local values when register pressure permits.",
            "Remove unnecessary shared-memory operations.",
        ),
        "long_scoreboard": (
            "Prefetch independent data with cp.async on supported architectures.",
            "Consider TMA for suitable bulk transfers on Hopper.",
            "Increase independent warp-level work to hide latency.",
        ),
        "barrier": (
            "Remove redundant __syncthreads() calls.",
            "Use warp-level shuffle or ballot primitives for warp-local coordination.",
            "Keep block-wide barriers out of divergent control flow.",
        ),
        "branch_resolving": (
            "Use predication for short conditional regions.",
            "Reorganize data so warps follow uniform paths.",
            "Separate materially different paths into distinct kernels when profitable.",
        ),
    }

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        stalls = {
            stall: float(metrics[metric])
            for stall, metric in self.metric_by_stall.items()
        }
        dominant_stall = max(sorted(stalls), key=lambda stall: stalls[stall])
        dominant_value = stalls[dominant_stall]
        if dominant_value < self.stall_high:
            return ToolExecution(
                tool_name=self.name,
                status=ToolRunStatus.NOT_TRIGGERED,
                reason="dominant stall %.1f%% is below %.1f%%"
                % (dominant_value, self.stall_high),
            )
        severity = Severity.CRITICAL if dominant_value >= self.stall_critical else Severity.HIGH
        finding = ToolFinding(
            tool_name=self.name,
            severity=severity,
            title="High Warp Stalls (%s)" % dominant_stall.replace("_", " ").title(),
            summary="%.1f%% of active-warp cycles stalled on %s"
            % (dominant_value, dominant_stall),
            root_cause=self._root_causes[dominant_stall],
            recommendations=self._recommendations[dominant_stall],
            observed_metrics=stalls,
        )
        return ToolExecution(
            tool_name=self.name,
            status=ToolRunStatus.TRIGGERED,
            reason=finding.summary,
            finding=finding,
        )


class HighRegisterUsageTool(ExpertSurrogate):
    register_warning = 96.0
    register_critical = 128.0
    specification = ToolSpecification(
        name="high_register_usage",
        display_name="HighRegisterUsage",
        category=ToolCategory.NCU,
        bottlenecks=OCCUPANCY_AFFINITY,
        required_metrics=("launch__registers_per_thread",),
        trigger_description="Registers/thread is at least 96; high severity at 128.",
        source_locator="paper/ifco_arr.tex lines 1150-1179",
        display_order=8,
        implementation_level=ToolImplementationLevel.DEEP,
        execution_priority=70,
        implementation_notes="Complete appendix listing adapted to the local contract.",
        parameters={"register_warning": 96.0, "register_critical": 128.0},
    )

    def evaluate(self, kernel_name: str, metrics: Mapping[str, float]) -> ToolExecution:
        registers = float(metrics["launch__registers_per_thread"])
        if registers < self.register_warning:
            return ToolExecution(
                tool_name=self.name,
                status=ToolRunStatus.NOT_TRIGGERED,
                reason="%.0f registers/thread is below %.0f"
                % (registers, self.register_warning),
            )
        severity = Severity.HIGH if registers >= self.register_critical else Severity.MEDIUM
        finding = ToolFinding(
            tool_name=self.name,
            severity=severity,
            title="High Register Usage",
            summary="%.0f registers per thread may limit occupancy or spill" % registers,
            root_cause=(
                "The kernel has a large live register set; this can reduce resident warps "
                "and may force local-memory spill traffic."
            ),
            recommendations=(
                "Reduce simultaneously live values by restructuring loops.",
                "Use __launch_bounds__ to communicate the intended occupancy trade-off.",
                "Evaluate a register cap only with correctness and performance validation.",
                "Split the kernel when the saved occupancy outweighs added launch traffic.",
            ),
            observed_metrics={"registers_per_thread": registers},
        )
        return ToolExecution(
            tool_name=self.name,
            status=ToolRunStatus.TRIGGERED,
            reason=finding.summary,
            finding=finding,
        )


def _catalog_tool(
    name: str,
    display_name: str,
    category: ToolCategory,
    bottlenecks,
    required_metrics: Tuple[str, ...],
    trigger_description: str,
    source_locator: str,
    display_order: int,
    implementation_notes: str,
) -> CatalogOnlyExpertSurrogate:
    return CatalogOnlyExpertSurrogate(
        ToolSpecification(
            name=name,
            display_name=display_name,
            category=category,
            bottlenecks=bottlenecks,
            required_metrics=required_metrics,
            trigger_description=trigger_description,
            source_locator=source_locator,
            display_order=display_order,
            implementation_level=ToolImplementationLevel.CATALOG_ONLY,
            implementation_notes=implementation_notes,
        )
    )


def build_manuscript_tool_registry() -> ToolRegistry:
    """Return all 15 manuscript tools, including explicit catalog-only entries."""

    metric_binding_note = (
        "Catalog only: the manuscript names the trigger but does not supply a complete "
        "collector-key mapping and executable analyzer for this slice."
    )
    tools = (
        _catalog_tool(
            "tensor_core_underutilization",
            "TensorCoreUnderutilization",
            ToolCategory.NCU,
            COMPUTE_AFFINITY,
            ("tensor_core_util",),
            "Tensor-core utilization is below 10%.",
            "paper/ifco_arr.tex lines 1047 and 1119-1128",
            1,
            metric_binding_note,
        ),
        _catalog_tool(
            "tensor_core_moderate_utilization",
            "TensorCoreModerateUtil",
            ToolCategory.NCU,
            COMPUTE_AFFINITY,
            ("tensor_core_util",),
            "Tensor-core utilization is between 10% and 50%.",
            "paper/ifco_arr.tex line 1048",
            2,
            metric_binding_note,
        ),
        _catalog_tool(
            "wgmma_instruction",
            "WGMMAInstruction",
            ToolCategory.SASS,
            COMPUTE_AFFINITY,
            ("sass_analysis",),
            "WGMMA/HMMA instructions or cuBLAS use are detected.",
            "paper/ifco_arr.tex lines 1049 and 1079-1096",
            3,
            "Catalog only: the SASS and dynamic-symbol collectors are not implemented.",
        ),
        _catalog_tool(
            "register_spill_detector",
            "RegisterSpillDetector",
            ToolCategory.SASS,
            LATENCY_AFFINITY,
            (
                "stl_count",
                "ldl_count",
                "long_scoreboard",
                "compute_tput",
                "memory_tput",
                "local_traffic_ratio",
                "occupancy_limit_regs",
                "issue_active",
                "eligible_warps",
            ),
            "STL/LDL instructions exist and one documented latency, memory, or occupancy condition holds.",
            "paper/ifco_arr.tex lines 1050 and 1098-1117",
            4,
            "Catalog only: the manuscript formalizes signals, but no local SASS collector exists.",
        ),
        _catalog_tool(
            "memory_coalescing",
            "MemoryCoalescing",
            ToolCategory.NCU,
            MEMORY_AFFINITY,
            ("l1_hit_rate", "memory_stall_pct"),
            "L1 hit rate is below 30% and memory stalls exceed 40%.",
            "paper/ifco_arr.tex line 1051",
            5,
            metric_binding_note,
        ),
        _catalog_tool(
            "high_dram_throughput",
            "HighDRAMThroughput",
            ToolCategory.NCU,
            MEMORY_AFFINITY,
            ("dram_throughput_pct",),
            "DRAM throughput exceeds 80%.",
            "paper/ifco_arr.tex line 1052",
            6,
            metric_binding_note,
        ),
        _catalog_tool(
            "occupancy_limiter",
            "OccupancyLimiter",
            ToolCategory.NCU,
            OCCUPANCY_AFFINITY,
            ("achieved_occupancy_pct",),
            "Achieved occupancy is below 50%.",
            "paper/ifco_arr.tex line 1053",
            7,
            metric_binding_note,
        ),
        HighRegisterUsageTool(),
        WarpStallTool(),
        _catalog_tool(
            "barrier_stall",
            "BarrierStall",
            ToolCategory.NCU,
            LATENCY_AFFINITY,
            ("smsp__warp_issue_stalled_barrier_per_warp_active.pct",),
            "Barrier stalls exceed 30%.",
            "paper/ifco_arr.tex line 1056",
            10,
            metric_binding_note,
        ),
        _catalog_tool(
            "launch_overhead",
            "LaunchOverhead",
            ToolCategory.NSYS,
            LAUNCH_AFFINITY,
            ("launch_overhead_pct", "avg_launch_ns", "kernel_launches"),
            "Launch overhead exceeds 20%; critical at 40%.",
            "paper/ifco_arr.tex lines 1057 and 1130-1136",
            11,
            "Catalog only: no local nsys collector is implemented.",
        ),
        _catalog_tool(
            "sync_overhead",
            "SyncOverhead",
            ToolCategory.NSYS,
            LAUNCH_AFFINITY,
            ("sync_overhead_pct",),
            "Synchronization overhead exceeds 10%.",
            "paper/ifco_arr.tex line 1058",
            12,
            "Catalog only: no local nsys collector is implemented.",
        ),
        _catalog_tool(
            "small_kernel",
            "SmallKernel",
            ToolCategory.NSYS,
            LAUNCH_AFFINITY,
            ("kernel_duration_us", "kernel_launches"),
            "Kernel duration is below 10 microseconds and launch count exceeds 50.",
            "paper/ifco_arr.tex line 1059",
            13,
            "Catalog only: no local nsys collector is implemented.",
        ),
        _catalog_tool(
            "memory_transfer",
            "MemoryTransfer",
            ToolCategory.NSYS,
            MEMORY_AFFINITY,
            ("memory_transfer_runtime_pct",),
            "Memory transfers exceed 15% of runtime.",
            "paper/ifco_arr.tex line 1060",
            14,
            "Catalog only: no local nsys collector is implemented.",
        ),
        _catalog_tool(
            "inter_kernel_gap",
            "InterKernelGap",
            ToolCategory.NSYS,
            LAUNCH_AFFINITY,
            ("inter_kernel_gap_us", "end_to_end_runtime_us"),
            "An inter-kernel gap exceeds max(1% of runtime, 5 microseconds).",
            "paper/ifco_arr.tex lines 1061 and 363",
            15,
            "Catalog only: no local nsys collector is implemented.",
        ),
    )
    return ToolRegistry(tools)
