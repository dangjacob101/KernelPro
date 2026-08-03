"""Dependency-injection boundaries for hardware and model integrations."""

from typing import Protocol, Tuple

from .models import (
    Candidate,
    CandidateEvaluation,
    BuildArtifact,
    BuildRequest,
    BuildResult,
    ExpertGuidance,
    EnergyConfiguration,
    EnergyMeasurement,
    EnergyMeasurementRequest,
    KernelProblem,
    LoadInlinePlan,
    ModelRequest,
    ModelResponse,
    NormalizedKernelProblem,
    PreparedCandidate,
    ProfileFragment,
    ProfileResult,
    ProfilerOutput,
    ProfilerRequest,
    ProgrammerOutput,
    ProgrammerRequest,
    ReferenceAnalysis,
    SearchDecision,
    ValidationResult,
)


class ReferenceClassifier(Protocol):
    def classify(self, problem: KernelProblem) -> ReferenceAnalysis:
        """Analyze and classify the reference exactly once per optimization run."""


class ProgrammerAgent(Protocol):
    def generate(self, request: ProgrammerRequest) -> ProgrammerOutput:
        """Return a structured batch of strategy-annotated candidates."""


class ModelBackend(Protocol):
    name: str

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Execute one backend-neutral model request."""


class ProgrammerPromptBuilder(Protocol):
    def build(self, request: ProgrammerRequest, max_output_tokens: int) -> ModelRequest:
        """Create one structured-output model request."""


class ProgrammerOutputDecoder(Protocol):
    def decode(
        self,
        request: ProgrammerRequest,
        response: ModelResponse,
    ) -> ProgrammerOutput:
        """Validate and decode one complete model response."""


class InputLanguageAdapter(Protocol):
    dialects: Tuple[str, ...]

    def normalize(self, problem: KernelProblem) -> NormalizedKernelProblem:
        """Place one source language in the common prompt envelope."""


class GeneratedSourceAdapter(Protocol):
    dialect: str
    aliases: Tuple[str, ...]

    def extract(self, source: str) -> str:
        """Extract a buildable candidate source unit from structured model output."""


class SourceAdapter(Protocol):
    dialect: str

    def prepare(self, candidate: Candidate) -> PreparedCandidate:
        """Convert a dialect-specific source candidate into a validation unit."""


class CandidateBuilder(Protocol):
    def build(self, request: BuildRequest) -> BuildResult:
        """Build once and return the exact artifact used downstream."""


class BuildPlanner(Protocol):
    def plan(self, request: BuildRequest) -> LoadInlinePlan:
        """Create a deterministic build plan without invoking a compiler."""


class CandidateValidator(Protocol):
    def validate(
        self,
        candidate: PreparedCandidate,
        artifact: BuildArtifact,
        problem: KernelProblem,
    ) -> ValidationResult:
        """Execute an already-built candidate and compare it with the reference contract."""


class ProfileCollector(Protocol):
    name: str
    order: int

    def collect(self, request: ProfilerRequest) -> ProfileFragment:
        """Collect one deterministic profiler-source fragment."""


class ProfilerAgent(Protocol):
    def profile(self, request: ProfilerRequest) -> ProfilerOutput:
        """Collect, merge, interpret, and analyze one validated candidate."""


class DeviceEnergyMeter(Protocol):
    def measure(self, request: EnergyMeasurementRequest) -> EnergyMeasurement:
        """Run an injected post-hoc device-energy protocol for one winning kernel."""


class GuidanceEngine(Protocol):
    def advise(
        self,
        reference: ReferenceAnalysis,
        candidate: PreparedCandidate,
        profile: ProfileResult,
        energy: EnergyConfiguration = EnergyConfiguration(),
    ) -> ExpertGuidance:
        """Translate profiler data into structured optimization guidance."""


class SearchPolicy(Protocol):
    def reset(
        self,
        reference: ReferenceAnalysis,
        energy: EnergyConfiguration = EnergyConfiguration(),
    ) -> None:
        """Start a new optimization run with no observations from prior runs."""

    def select(self) -> SearchDecision:
        """Select fresh generation, failure repair, or valid-kernel refinement."""

    def observe(self, evaluation: CandidateEvaluation) -> None:
        """Feed a fully evaluated candidate, including guidance, back into search."""
