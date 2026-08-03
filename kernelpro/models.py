"""Immutable values exchanged by the control-plane interfaces."""

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, FrozenSet, Mapping, Optional, Tuple


class BottleneckType(str, Enum):
    COMPUTE_BOUND = "compute_bound"
    MEMORY_BOUND = "memory_bound"
    LATENCY_BOUND = "latency_bound"
    LAUNCH_OVERHEAD = "launch_overhead"
    MIXED = "mixed"


class GenerationMode(str, Enum):
    INITIAL = "initial"
    DEBUG = "debug"
    OPTIMIZE = "optimize"


class ModelStopReason(str, Enum):
    COMPLETE = "complete"
    MAX_TOKENS = "max_tokens"
    TOOL_USE = "tool_use"
    ERROR = "error"


class RecoveryPhase(str, Enum):
    INITIAL = "initial"
    EXPANDED_BUDGET = "expanded_budget"
    CONCISE_RESTART = "concise_restart"


class SourceLanguage(str, Enum):
    PYTORCH = "pytorch"
    TRITON = "triton"
    CUDA = "cuda"


class ValidationStatus(str, Enum):
    VALID = "valid"
    COMPILE_ERROR = "compile_error"
    INCORRECT = "incorrect"
    CRASHED = "crashed"


class BuildStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ToolCategory(str, Enum):
    NCU = "ncu"
    NSYS = "nsys"
    SASS = "sass"


class ToolImplementationLevel(str, Enum):
    DEEP = "deep"
    CATALOG_ONLY = "catalog_only"


class ToolRunStatus(str, Enum):
    TRIGGERED = "triggered"
    NOT_TRIGGERED = "not_triggered"
    FILTERED = "filtered_by_bottleneck"
    MISSING_METRICS = "missing_required_metrics"
    CATALOG_ONLY = "catalog_only"


class EnergyMode(str, Enum):
    DISABLED = "disabled"
    MEASURE = "measure"
    AWARE = "aware"


class EnergyProfileStatus(str, Enum):
    AVAILABLE = "available"
    MISSING_METRICS = "missing_metrics"


class ProfileSourceOrder(IntEnum):
    NCU = 10
    NSYS = 20
    SASS = 30
    CUSTOM = 100


@dataclass(frozen=True)
class EnergyProxyWeights:
    dram_pj_per_byte: float = 20.0
    uncoalesced_pj_per_excess_sector: float = 100.0
    spill_pj_per_sector: float = 80.0
    instruction_pj: float = 3.0

    def __post_init__(self) -> None:
        values = (
            self.dram_pj_per_byte,
            self.uncoalesced_pj_per_excess_sector,
            self.spill_pj_per_sector,
            self.instruction_pj,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("energy proxy weights must be finite and non-negative")


@dataclass(frozen=True)
class EnergyToolPolicy:
    """Configurable interpretations of manuscript terms such as 'low' and '~0'."""

    low_short_scoreboard_pct: float = 10.0
    low_long_scoreboard_pct: float = 10.0
    uncoalesced_ideal_multiplier: float = 1.2
    near_zero_barrier_stall_pct: float = 1.0

    def __post_init__(self) -> None:
        if self.low_short_scoreboard_pct < 0.0:
            raise ValueError("short-scoreboard threshold cannot be negative")
        if self.low_long_scoreboard_pct < 0.0:
            raise ValueError("long-scoreboard threshold cannot be negative")
        if self.uncoalesced_ideal_multiplier <= 1.0:
            raise ValueError("uncoalesced multiplier must exceed one")
        if self.near_zero_barrier_stall_pct < 0.0:
            raise ValueError("barrier-stall threshold cannot be negative")


@dataclass(frozen=True)
class EnergySwitchState:
    collect_proxy: bool
    record_measurement: bool
    modify_reward: bool
    add_prompt_preferences: bool
    run_energy_tools: bool


@dataclass(frozen=True)
class EnergyConfiguration:
    mode: EnergyMode = EnergyMode.DISABLED
    baseline_proxy_pj: Optional[float] = None
    reward_epsilon: Optional[float] = None
    weights: EnergyProxyWeights = field(default_factory=EnergyProxyWeights)
    tool_policy: EnergyToolPolicy = field(default_factory=EnergyToolPolicy)

    def __post_init__(self) -> None:
        if self.baseline_proxy_pj is not None and (
            not math.isfinite(self.baseline_proxy_pj) or self.baseline_proxy_pj <= 0.0
        ):
            raise ValueError("baseline_proxy_pj must be finite and positive")
        if self.reward_epsilon is not None and (
            not math.isfinite(self.reward_epsilon) or self.reward_epsilon <= 0.0
        ):
            raise ValueError("reward_epsilon must be finite and positive")
        if self.mode is EnergyMode.AWARE:
            if self.baseline_proxy_pj is None:
                raise ValueError("energy-aware mode requires baseline_proxy_pj")
            if self.reward_epsilon is None:
                raise ValueError("energy-aware mode requires an explicit reward_epsilon")
        elif self.reward_epsilon is not None:
            raise ValueError("reward_epsilon is used only in energy-aware mode")

    @property
    def switches(self) -> EnergySwitchState:
        enabled = self.mode is not EnergyMode.DISABLED
        aware = self.mode is EnergyMode.AWARE
        return EnergySwitchState(
            collect_proxy=enabled,
            record_measurement=enabled,
            modify_reward=aware,
            add_prompt_preferences=aware,
            run_energy_tools=aware,
        )


@dataclass(frozen=True)
class KernelProblem:
    problem_id: str
    reference_source: str
    reference_dialect: str
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NormalizedKernelProblem:
    problem_id: str
    source_language: SourceLanguage
    source: str
    description: str = ""
    interface_contract: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.problem_id or not self.source:
            raise ValueError("normalized problems require an id and source")


@dataclass(frozen=True)
class ModelMessage:
    role: str
    content: str
    tool_call_id: str = ""
    tool_calls: Tuple["ModelToolCall", ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant", "tool"):
            raise ValueError("unsupported model message role: %s" % self.role)
        if self.role == "tool" and (not self.content or not self.tool_call_id):
            raise ValueError("tool messages require content and tool_call_id")
        if self.role != "tool" and not self.content and not self.tool_calls:
            raise ValueError("model messages require content or tool calls")
        if self.tool_calls and self.role != "assistant":
            raise ValueError("only assistant messages can carry tool calls")


@dataclass(frozen=True)
class ModelToolDefinition:
    name: str
    description: str
    input_schema: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.name or not self.description:
            raise ValueError("model tools require a name and description")
        if self.input_schema.get("type") != "object":
            raise ValueError("model tool input_schema must describe a JSON object")


@dataclass(frozen=True)
class ModelToolCall:
    call_id: str
    name: str
    arguments: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.call_id or not self.name:
            raise ValueError("model tool calls require an id and name")


@dataclass(frozen=True)
class ModelRequest:
    messages: Tuple[ModelMessage, ...]
    max_output_tokens: int
    response_schema: Mapping[str, Any] = field(default_factory=dict)
    tools: Tuple[ModelToolDefinition, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.messages:
            raise ValueError("model requests require at least one message")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")


@dataclass(frozen=True)
class ModelResponse:
    content: str
    stop_reason: ModelStopReason
    backend_name: str
    model_name: str = ""
    structured_output: Optional[Mapping[str, Any]] = None
    tool_calls: Tuple[ModelToolCall, ...] = ()
    usage: Mapping[str, int] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend_name:
            raise ValueError("model responses require a backend_name")
        if self.stop_reason is ModelStopReason.TOOL_USE and not self.tool_calls:
            raise ValueError("tool-use responses require tool calls")

    def as_assistant_message(self) -> ModelMessage:
        return ModelMessage("assistant", self.content, tool_calls=self.tool_calls)


@dataclass(frozen=True)
class ModelAttempt:
    phase: RecoveryPhase
    request: ModelRequest
    response: ModelResponse


@dataclass(frozen=True)
class ModelRun:
    response: ModelResponse
    attempts: Tuple[ModelAttempt, ...]

    def __post_init__(self) -> None:
        if not self.attempts or self.attempts[-1].response is not self.response:
            raise ValueError("model run response must be the final recorded attempt")


@dataclass(frozen=True)
class ReferenceAnalysis:
    bottleneck: BottleneckType
    operations: Tuple[str, ...] = ()
    rationale: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)
    baseline_runtime_ns: Optional[int] = None

    def __post_init__(self) -> None:
        if self.baseline_runtime_ns is not None and self.baseline_runtime_ns <= 0:
            raise ValueError("baseline_runtime_ns must be positive when provided")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    source: str
    dialect: str
    strategy: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedCandidate:
    candidate: Candidate
    compilation_unit: str
    compiler_flags: Tuple[str, ...] = ()
    include_paths: Tuple[str, ...] = ()
    adapter_metadata: Mapping[str, Any] = field(default_factory=dict)
    cpp_sources: Tuple[str, ...] = ()
    exported_functions: Tuple[str, ...] = ()
    extra_cflags: Tuple[str, ...] = ()
    extra_ldflags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class BuildRequest:
    problem: KernelProblem
    candidate: PreparedCandidate


@dataclass(frozen=True)
class LoadInlinePlan:
    """Deterministic subset of torch.utils.cpp_extension.load_inline inputs."""

    name: str
    cpp_sources: Tuple[str, ...]
    cuda_sources: Tuple[str, ...]
    functions: Tuple[str, ...] = ()
    extra_cflags: Tuple[str, ...] = ()
    extra_cuda_cflags: Tuple[str, ...] = ()
    extra_ldflags: Tuple[str, ...] = ()
    extra_include_paths: Tuple[str, ...] = ()
    build_directory: Optional[str] = None
    verbose: bool = False
    with_cuda: bool = True
    is_python_module: bool = True
    with_pytorch_error_handling: bool = True
    keep_intermediates: bool = True
    no_implicit_headers: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("load_inline plan requires a module name")
        if not self.cuda_sources:
            raise ValueError("load_inline plan requires CUDA source")

    def as_kwargs(self) -> Mapping[str, Any]:
        """Return kwargs without importing or invoking PyTorch."""

        return {
            "name": self.name,
            "cpp_sources": list(self.cpp_sources),
            "cuda_sources": list(self.cuda_sources),
            "functions": list(self.functions) or None,
            "extra_cflags": list(self.extra_cflags),
            "extra_cuda_cflags": list(self.extra_cuda_cflags),
            "extra_ldflags": list(self.extra_ldflags),
            "extra_include_paths": list(self.extra_include_paths),
            "build_directory": self.build_directory,
            "verbose": self.verbose,
            "with_cuda": self.with_cuda,
            "is_python_module": self.is_python_module,
            "with_pytorch_error_handling": self.with_pytorch_error_handling,
            "keep_intermediates": self.keep_intermediates,
            "no_implicit_headers": self.no_implicit_headers,
        }


@dataclass(frozen=True)
class BuildArtifact:
    """Resolved output shared by validation and binary-level profilers."""

    module_name: str
    shared_library_path: str
    build_directory: str
    cubin_paths: Tuple[str, ...] = ()
    kernel_symbols: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.module_name or not self.shared_library_path or not self.build_directory:
            raise ValueError("build artifact requires module, shared-library, and build paths")


@dataclass(frozen=True)
class BuildResult:
    status: BuildStatus
    plan: LoadInlinePlan
    artifact: Optional[BuildArtifact] = None
    message: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status is BuildStatus.SUCCEEDED and self.artifact is None:
            raise ValueError("successful builds require an artifact")
        if self.status is BuildStatus.FAILED and self.artifact is not None:
            raise ValueError("failed builds cannot carry an artifact")

    @property
    def succeeded(self) -> bool:
        return self.status is BuildStatus.SUCCEEDED


@dataclass(frozen=True)
class ValidationResult:
    status: ValidationStatus
    runtime_ns: Optional[int] = None
    message: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status is ValidationStatus.VALID:
            if self.runtime_ns is None or self.runtime_ns <= 0:
                raise ValueError("valid results require a positive runtime_ns")
        elif self.runtime_ns is not None:
            raise ValueError("invalid results cannot carry a trusted runtime_ns")

    @property
    def valid(self) -> bool:
        return self.status is ValidationStatus.VALID


@dataclass(frozen=True)
class ProfileResult:
    profiler_name: str
    metrics: Mapping[str, float]
    artifacts: Tuple[str, ...] = ()
    sources: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnergyProfile:
    status: EnergyProfileStatus
    proxy_cost_pj: Optional[float] = None
    energy_reduction: Optional[float] = None
    term_costs_pj: Mapping[str, float] = field(default_factory=dict)
    missing_metrics: Tuple[str, ...] = ()
    measurement_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status is EnergyProfileStatus.AVAILABLE:
            if self.proxy_cost_pj is None or self.proxy_cost_pj <= 0.0:
                raise ValueError("available energy profiles require positive proxy_cost_pj")
            if self.missing_metrics:
                raise ValueError("available energy profiles cannot list missing metrics")
            if self.energy_reduction is not None and self.energy_reduction <= 0.0:
                raise ValueError("energy_reduction must be positive when available")
        else:
            if not self.missing_metrics:
                raise ValueError("missing energy profiles must name required metrics")
            if self.proxy_cost_pj is not None or self.energy_reduction is not None:
                raise ValueError("missing energy profiles cannot report proxy values")


@dataclass(frozen=True)
class EnergyMeasurement:
    dynamic_energy_mj: float
    repetitions: int
    protocol_name: str
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(self.dynamic_energy_mj) or self.dynamic_energy_mj <= 0.0:
            raise ValueError("measured dynamic energy must be finite and positive")
        if self.repetitions <= 0 or not self.protocol_name:
            raise ValueError("energy measurements require repetitions and protocol name")


@dataclass(frozen=True)
class ToolSpecification:
    name: str
    display_name: str
    category: ToolCategory
    bottlenecks: FrozenSet[BottleneckType]
    required_metrics: Tuple[str, ...]
    trigger_description: str
    source_locator: str
    display_order: int
    implementation_level: ToolImplementationLevel
    execution_priority: Optional[int] = None
    implementation_notes: str = ""
    parameters: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name or not self.display_name:
            raise ValueError("tool specification names must be non-empty")
        if not self.bottlenecks:
            raise ValueError("tool specification requires at least one bottleneck affinity")
        if not self.trigger_description or not self.source_locator:
            raise ValueError("tool trigger and provenance must be explicit")
        if self.display_order <= 0:
            raise ValueError("tool display_order must be positive")
        if (
            self.implementation_level is ToolImplementationLevel.DEEP
            and self.execution_priority is None
        ):
            raise ValueError("deep tools require an execution_priority")
        if (
            self.implementation_level is ToolImplementationLevel.CATALOG_ONLY
            and not self.implementation_notes
        ):
            raise ValueError("catalog-only tools require an implementation limitation note")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in self.parameters.values()
        ):
            raise ValueError("tool parameters must be finite numeric values")


@dataclass(frozen=True)
class ToolFinding:
    tool_name: str
    severity: Severity
    title: str
    summary: str
    root_cause: str
    recommendations: Tuple[str, ...]
    observed_metrics: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolExecution:
    tool_name: str
    status: ToolRunStatus
    reason: str
    finding: Optional[ToolFinding] = None

    def __post_init__(self) -> None:
        if not self.tool_name or not self.reason:
            raise ValueError("tool execution requires a name and reason")
        if self.status is ToolRunStatus.TRIGGERED and self.finding is None:
            raise ValueError("triggered tool execution requires a finding")
        if self.status is not ToolRunStatus.TRIGGERED and self.finding is not None:
            raise ValueError("non-triggered tool execution cannot carry a finding")


@dataclass(frozen=True)
class ExpertGuidance:
    bottleneck: BottleneckType
    findings: Tuple[ToolFinding, ...]
    skipped_tools: Mapping[str, str] = field(default_factory=dict)
    executions: Tuple[ToolExecution, ...] = ()
    energy_findings: Tuple[ToolFinding, ...] = ()
    energy_executions: Tuple[ToolExecution, ...] = ()

    def render(self) -> str:
        if not self.findings:
            return "No registered profiling heuristic triggered for the available metrics."
        sections = []
        for index, finding in enumerate(self.findings, start=1):
            recommendations = "\n".join(
                "   %d. %s" % (position, recommendation)
                for position, recommendation in enumerate(finding.recommendations, start=1)
            )
            sections.append(
                "%d. [%s] %s\n"
                "   Observation: %s\n"
                "   Root cause: %s\n"
                "   Recommended actions:\n%s"
                % (
                    index,
                    finding.severity.value.upper(),
                    finding.title,
                    finding.summary,
                    finding.root_cause,
                    recommendations,
                )
            )
        return "\n".join(sections)

    def render_energy(self) -> str:
        if not self.energy_findings:
            return "No latency-hidden energy heuristic triggered for the available metrics."
        sections = []
        for index, finding in enumerate(self.energy_findings, start=1):
            sections.append(
                "%d. %s: %s Recommendations: %s"
                % (
                    index,
                    finding.title,
                    finding.summary,
                    "; ".join(finding.recommendations),
                )
            )
        return "\n".join(sections)


@dataclass(frozen=True)
class ProgrammerRequest:
    problem: KernelProblem
    reference_analysis: ReferenceAnalysis
    mode: GenerationMode
    candidate_count: int
    parent: Optional[Candidate] = None
    feedback: Optional[ExpertGuidance] = None
    profile_analysis: Optional["ProfileAnalysis"] = None
    failure: Optional[ValidationResult] = None
    search_memory: Tuple["SearchMemoryEntry", ...] = ()
    iteration: int = 0
    energy: EnergyConfiguration = field(default_factory=EnergyConfiguration)

    def __post_init__(self) -> None:
        if self.candidate_count <= 0:
            raise ValueError("candidate_count must be positive")
        if self.iteration < 0:
            raise ValueError("iteration cannot be negative")
        if self.mode is GenerationMode.INITIAL:
            if any(
                item is not None
                for item in (self.parent, self.feedback, self.profile_analysis, self.failure)
            ):
                raise ValueError("initial requests cannot carry parent state or feedback")
        elif self.mode is GenerationMode.DEBUG:
            if self.parent is None:
                raise ValueError("debug requests require a parent")
            if self.failure is None or self.failure.valid:
                raise ValueError("debug requests require a failed validation result")
            if self.feedback is not None or self.profile_analysis is not None:
                raise ValueError("debug requests cannot carry valid-kernel profiler feedback")
        else:
            if self.parent is None:
                raise ValueError("optimize requests require a parent")
            if self.feedback is None or self.profile_analysis is None:
                raise ValueError("optimize requests require complete profiler feedback")
            if self.failure is not None:
                raise ValueError("optimize requests cannot carry failed validation state")


@dataclass(frozen=True)
class ProgrammerOutput:
    candidates: Tuple[Candidate, ...]
    backend_name: str
    request_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.backend_name:
            raise ValueError("programmer output requires a backend_name")
        if not self.candidates:
            raise ValueError("programmer output requires at least one candidate")
        candidate_ids = tuple(candidate.candidate_id for candidate in self.candidates)
        if any(not candidate_id for candidate_id in candidate_ids):
            raise ValueError("programmer candidates require non-empty candidate_id values")
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("programmer output contains duplicate candidate_id values")
        if any(not candidate.strategy for candidate in self.candidates):
            raise ValueError("each programmer candidate requires a strategy annotation")


@dataclass(frozen=True)
class ProfileFragment:
    source_name: str
    metrics: Mapping[str, float]
    artifacts: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_name:
            raise ValueError("profile fragment requires a source_name")


@dataclass(frozen=True)
class ProfilerRequest:
    problem: KernelProblem
    reference_analysis: ReferenceAnalysis
    candidate: PreparedCandidate
    build_artifact: BuildArtifact
    validation: ValidationResult
    energy: EnergyConfiguration = field(default_factory=EnergyConfiguration)

    def __post_init__(self) -> None:
        if not self.validation.valid:
            raise ValueError("profiler requests require a validated candidate")


@dataclass(frozen=True)
class EnergyMeasurementRequest:
    problem: KernelProblem
    candidate: PreparedCandidate
    build_artifact: BuildArtifact
    validation: ValidationResult

    def __post_init__(self) -> None:
        if not self.validation.valid:
            raise ValueError("energy measurement requests require a validated candidate")


@dataclass(frozen=True)
class ProfileAnalysis:
    bottleneck: BottleneckType
    severity: Optional[Severity]
    summary: str
    recommendations: Tuple[str, ...]
    finding_order: Tuple[str, ...]
    source_order: Tuple[str, ...]


@dataclass(frozen=True)
class ProfilerOutput:
    profile: ProfileResult
    guidance: ExpertGuidance
    analysis: ProfileAnalysis
    fragments: Tuple[ProfileFragment, ...]
    energy_profile: Optional[EnergyProfile] = None

    def __post_init__(self) -> None:
        if self.guidance.bottleneck is not self.analysis.bottleneck:
            raise ValueError("profiler guidance and analysis bottlenecks must agree")
        fragment_sources = tuple(fragment.source_name for fragment in self.fragments)
        if len(set(fragment_sources)) != len(fragment_sources):
            raise ValueError("profiler output contains duplicate fragment sources")
        if fragment_sources != self.profile.sources:
            raise ValueError("merged profile sources must match fragment order")
        if fragment_sources != self.analysis.source_order:
            raise ValueError("profiler analysis source_order must match fragment order")


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate: Candidate
    prepared: PreparedCandidate
    build: BuildResult
    validation: ValidationResult
    profile: Optional[ProfileResult] = None
    guidance: Optional[ExpertGuidance] = None
    analysis: Optional[ProfileAnalysis] = None
    iteration: int = 0
    energy_profile: Optional[EnergyProfile] = None

    def __post_init__(self) -> None:
        if self.validation.status is ValidationStatus.COMPILE_ERROR and self.build.succeeded:
            raise ValueError("compile errors require a failed build result")
        if self.validation.status is not ValidationStatus.COMPILE_ERROR and not self.build.succeeded:
            raise ValueError("non-compile validation results require a successful build")
        profiling_fields = (self.profile, self.guidance, self.analysis)
        if self.validation.valid and any(item is None for item in profiling_fields):
            raise ValueError(
                "valid evaluations require profile data, expert guidance, and profile analysis"
            )
        if not self.validation.valid and any(item is not None for item in profiling_fields):
            raise ValueError("invalid evaluations cannot carry profiler output")
        if not self.validation.valid and self.energy_profile is not None:
            raise ValueError("invalid evaluations cannot carry an energy profile")


@dataclass(frozen=True)
class SearchMemoryEntry:
    candidate_id: str
    parent_candidate_id: Optional[str]
    strategy: str
    validation_status: ValidationStatus
    validation_message: str
    runtime_ns: Optional[int]
    speedup: Optional[float]
    tool_statuses: Tuple[Tuple[str, ToolRunStatus], ...]
    recommendations: Tuple[str, ...]


class SearchNodeStatus(str, Enum):
    ROOT = "root"
    SUCCESSFUL = "successful"
    FAILED = "failed"


@dataclass(frozen=True)
class SearchDecision:
    mode: GenerationMode
    parent: Optional[Candidate]
    feedback: Optional[ExpertGuidance]
    reason: str
    profile_analysis: Optional[ProfileAnalysis] = None
    failure: Optional[ValidationResult] = None
    candidate_limit: Optional[int] = None
    search_memory: Tuple[SearchMemoryEntry, ...] = ()


@dataclass(frozen=True)
class OptimizationConfig:
    iterations: int = 1
    candidates_per_iteration: int = 2
    energy: EnergyConfiguration = field(default_factory=EnergyConfiguration)

    def __post_init__(self) -> None:
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.candidates_per_iteration <= 0:
            raise ValueError("candidates_per_iteration must be positive")


@dataclass(frozen=True)
class OptimizationResult:
    reference_analysis: ReferenceAnalysis
    evaluations: Tuple[CandidateEvaluation, ...]
    best: Optional[CandidateEvaluation]
    energy: EnergyConfiguration = field(default_factory=EnergyConfiguration)
    energy_measurement: Optional[EnergyMeasurement] = None

    def __post_init__(self) -> None:
        if self.energy_measurement is not None:
            if self.best is None:
                raise ValueError("energy measurements require a best valid candidate")
            if not self.energy.switches.record_measurement:
                raise ValueError("energy measurement returned while energy mode is disabled")
