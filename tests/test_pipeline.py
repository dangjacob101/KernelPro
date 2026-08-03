import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from kernelpro.build import LoadInlineBuildBackend, LoadInlineBuildPlanner
from kernelpro.guidance import (
    HighRegisterUsageTool,
    SemanticGuidanceEngine,
    ToolRegistry,
    WarpStallTool,
    build_manuscript_tool_registry,
)
from kernelpro.energy import (
    BARRIERS_EXECUTED,
    BARRIER_STALL_PCT,
    DRAM_BYTES,
    GLOBAL_LOAD_SECTORS,
    INSTRUCTIONS_EXECUTED,
    LOCAL_MEMORY_SECTORS,
    LONG_SCOREBOARD_STALL_PCT,
    SECTORS_PER_REQUEST,
    SHARED_BANK_CONFLICTS,
    SHORT_SCOREBOARD_STALL_PCT,
    EnergyMetricError,
    build_energy_tool_registry,
    compute_energy_profile,
    energy_configuration_from_environment,
)
from kernelpro.languages import (
    GeneratedSourceAdapterRegistry,
    InputLanguageAdapterRegistry,
)
from kernelpro.model_backends import (
    BedrockClaudeMessagesCodec,
    ModelBackendRegistry,
    OpenAICompatibleChatCodec,
    TranslatedModelBackend,
    TruncatedModelOutputError,
    TwoPhaseLongOutputRecovery,
)
from kernelpro.models import (
    BottleneckType,
    BuildArtifact,
    BuildRequest,
    BuildResult,
    BuildStatus,
    Candidate,
    CandidateEvaluation,
    EnergyConfiguration,
    EnergyMeasurement,
    EnergyMode,
    EnergyProfile,
    EnergyProfileStatus,
    GenerationMode,
    KernelProblem,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelStopReason,
    ModelToolCall,
    ModelToolDefinition,
    NormalizedKernelProblem,
    OptimizationConfig,
    PreparedCandidate,
    ProfileFragment,
    ProfileResult,
    ProfileSourceOrder,
    ProfilerRequest,
    ProgrammerOutput,
    ProgrammerRequest,
    ReferenceAnalysis,
    Severity,
    SourceLanguage,
    ToolCategory,
    ToolExecution,
    ToolFinding,
    ToolImplementationLevel,
    ToolRunStatus,
    ToolSpecification,
    ValidationResult,
    ValidationStatus,
)
from kernelpro.orchestrator import OptimizationAgent
from kernelpro.programmer import (
    DeterministicProgrammerPromptBuilder,
    ModelProgrammerAgent,
    StructuredProgrammerOutputDecoder,
)
from kernelpro.profiler import DeterministicProfilerPipeline, MetricCollisionError
from kernelpro.reference import RooflineReferenceClassifier, RooflineSpecification
from kernelpro.search import BestFirstFeedbackSearch, MCTSSearch
from kernelpro.sources import CuTeSourceAdapter, RawCudaSourceAdapter, SourceAdapterRegistry
from kernelpro.sources import CuTeBuildConfiguration


STALL_METRICS = {
    "smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct": 67.0,
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct": 4.0,
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct": 12.0,
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct": 3.0,
    "smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct": 1.0,
    "launch__registers_per_thread": 132.0,
}

ENERGY_METRICS = {
    DRAM_BYTES: 100.0,
    GLOBAL_LOAD_SECTORS: 20.0,
    SECTORS_PER_REQUEST: 8.0,
    LOCAL_MEMORY_SECTORS: 2.0,
    INSTRUCTIONS_EXECUTED: 10.0,
    SHARED_BANK_CONFLICTS: 5.0,
    SHORT_SCOREBOARD_STALL_PCT: 2.0,
    LONG_SCOREBOARD_STALL_PCT: 3.0,
    BARRIERS_EXECUTED: 4.0,
    BARRIER_STALL_PCT: 0.2,
}


class RecordingClassifier:
    def __init__(self, bottleneck=BottleneckType.LATENCY_BOUND, baseline_runtime_ns=None):
        self.calls = 0
        self.bottleneck = bottleneck
        self.baseline_runtime_ns = baseline_runtime_ns

    def classify(self, problem):
        self.calls += 1
        return ReferenceAnalysis(
            bottleneck=self.bottleneck,
            operations=("reduction",),
            rationale="deterministic test classification",
            baseline_runtime_ns=self.baseline_runtime_ns,
        )


class SequencedGenerator:
    def __init__(self, batches):
        self.batches = list(batches)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return ProgrammerOutput(
            candidates=tuple(self.batches[len(self.requests) - 1]),
            backend_name="fixture-programmer",
            request_id="request-%d" % len(self.requests),
        )


class TableValidator:
    def __init__(self, results):
        self.results = results
        self.calls = []
        self.artifacts = []

    def validate(self, candidate, artifact, problem):
        self.calls.append(candidate.candidate.candidate_id)
        self.artifacts.append(artifact)
        return self.results[candidate.candidate.candidate_id]


class TableBuilder:
    def __init__(self, validation_results=None):
        self.validation_results = validation_results or {}
        self.calls = []
        self.planner = LoadInlineBuildPlanner()

    def build(self, request):
        candidate_id = request.candidate.candidate.candidate_id
        self.calls.append(candidate_id)
        plan = self.planner.plan(request)
        expected = self.validation_results.get(candidate_id)
        if expected is not None and expected.status is ValidationStatus.COMPILE_ERROR:
            return BuildResult(
                BuildStatus.FAILED,
                plan,
                message=expected.message or "fixture compile failure",
                evidence={"kind": "deterministic_fixture"},
            )
        return BuildResult(
            BuildStatus.SUCCEEDED,
            plan,
            artifact=BuildArtifact(
                module_name=plan.name,
                shared_library_path="/fixture/%s.so" % plan.name,
                build_directory="/fixture",
                metadata={"kind": "deterministic_fixture"},
            ),
            evidence={"kind": "deterministic_fixture"},
        )


class TableProfiler:
    name = "ncu"
    order = 10

    def __init__(self, profiles, name="ncu", order=10, trace=None):
        self.profiles = profiles
        self.name = name
        self.order = order
        self.trace = trace
        self.calls = []
        self.build_artifacts = []

    def collect(self, request):
        candidate_id = request.candidate.candidate.candidate_id
        self.calls.append(candidate_id)
        self.build_artifacts.append(request.build_artifact)
        if self.trace is not None:
            self.trace.append(self.name)
        profile = self.profiles[candidate_id]
        return ProfileFragment(
            source_name=self.name,
            metrics=profile.metrics,
            artifacts=profile.artifacts,
            metadata=profile.metadata,
        )


def make_agent(
    classifier,
    generator,
    validator,
    profiler,
    search=None,
    sources=None,
    builder=None,
    energy_meter=None,
):
    registry = build_manuscript_tool_registry()
    collectors = (profiler,) if hasattr(profiler, "collect") else tuple(profiler)
    return OptimizationAgent(
        classifier=classifier,
        programmer=generator,
        builder=builder or TableBuilder(getattr(validator, "results", {})),
        validator=validator,
        profiler=DeterministicProfilerPipeline(
            collectors=collectors,
            guidance=SemanticGuidanceEngine(registry),
        ),
        search=search or BestFirstFeedbackSearch(),
        sources=sources or SourceAdapterRegistry((RawCudaSourceAdapter(), CuTeSourceAdapter())),
        energy_meter=energy_meter,
    )


def make_evaluation(candidate_id, reference, status, runtime_ns=None, strategy="strategy"):
    candidate = Candidate(candidate_id, "source", "raw_cuda", strategy)
    prepared = RawCudaSourceAdapter().prepare(candidate)
    validation = ValidationResult(status, runtime_ns=runtime_ns)
    build = TableBuilder({candidate_id: validation}).build(
        BuildRequest(KernelProblem("problem", "reference", "python"), prepared)
    )
    if not validation.valid:
        return CandidateEvaluation(
            candidate=candidate,
            prepared=prepared,
            build=build,
            validation=validation,
        )

    collector = TableProfiler(
        {candidate_id: ProfileResult("fixture-profiler", STALL_METRICS)},
        name="ncu",
        order=ProfileSourceOrder.NCU,
    )
    output = DeterministicProfilerPipeline(
        collectors=(collector,),
        guidance=SemanticGuidanceEngine(build_manuscript_tool_registry()),
    ).profile(
        ProfilerRequest(
            problem=KernelProblem("problem", "reference", "python"),
            reference_analysis=reference,
            candidate=prepared,
            build_artifact=build.artifact,
            validation=validation,
        )
    )
    return CandidateEvaluation(
        candidate=candidate,
        prepared=prepared,
        build=build,
        validation=validation,
        profile=output.profile,
        guidance=output.guidance,
        analysis=output.analysis,
    )


class SequencedModelBackend:
    name = "fixture-model"

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        item = self.responses[len(self.requests) - 1]
        if isinstance(item, ModelResponse):
            return item
        return ModelResponse(
            content=item[1],
            stop_reason=item[0],
            backend_name=self.name,
            model_name="fixture-model-v1",
        )


class ModelIntegrationTests(unittest.TestCase):
    def request(self, max_output_tokens=100):
        return ModelRequest(
            messages=(ModelMessage("user", "generate"),),
            max_output_tokens=max_output_tokens,
            response_schema={"type": "object"},
        )

    def test_two_phase_long_output_recovery_uses_exact_budget_sequence(self):
        backend = SequencedModelBackend(
            (
                (ModelStopReason.MAX_TOKENS, "partial one"),
                (ModelStopReason.MAX_TOKENS, "partial two"),
                (ModelStopReason.COMPLETE, "complete"),
            )
        )
        run = TwoPhaseLongOutputRecovery(backend).run(self.request())

        self.assertEqual(
            [request.max_output_tokens for request in backend.requests],
            [100, 200, 200],
        )
        self.assertEqual(
            [attempt.phase.value for attempt in run.attempts],
            ["initial", "expanded_budget", "concise_restart"],
        )
        self.assertEqual(len(backend.requests[0].messages), 1)
        self.assertEqual(len(backend.requests[1].messages), 1)
        self.assertEqual(len(backend.requests[2].messages), 2)
        self.assertIn("Restart from the beginning", backend.requests[2].messages[-1].content)
        self.assertEqual(run.response.content, "complete")

    def test_persistent_truncation_fails_after_three_recorded_attempts(self):
        backend = SequencedModelBackend(
            ((ModelStopReason.MAX_TOKENS, "partial"),) * 3
        )
        with self.assertRaises(TruncatedModelOutputError) as context:
            TwoPhaseLongOutputRecovery(backend).run(self.request())

        self.assertEqual(len(context.exception.attempts), 3)
        self.assertEqual(len(backend.requests), 3)

    def test_openai_compatible_codec_preserves_schema_tools_and_tool_calls(self):
        captured = []

        def transport(payload):
            captured.append(payload)
            return {
                "model": "served-model",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_source",
                                        "arguments": '{"query":"wgmma"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }

        request = ModelRequest(
            messages=(ModelMessage("system", "system"), ModelMessage("user", "user")),
            max_output_tokens=256,
            response_schema={"type": "object"},
            tools=(
                ModelToolDefinition(
                    "search_source",
                    "Search source files",
                    {"type": "object", "properties": {"query": {"type": "string"}}},
                ),
            ),
        )
        backend = TranslatedModelBackend(
            "vllm-fixture", transport, OpenAICompatibleChatCodec("model")
        )
        response = backend.complete(request)

        self.assertEqual(captured[0]["max_tokens"], 256)
        self.assertEqual(captured[0]["tools"][0]["function"]["name"], "search_source")
        self.assertEqual(captured[0]["response_format"]["type"], "json_schema")
        self.assertEqual(response.stop_reason, ModelStopReason.TOOL_USE)
        self.assertEqual(response.tool_calls[0].arguments, {"query": "wgmma"})
        self.assertEqual(response.usage["completion_tokens"], 2)

    def test_vllm_structured_output_mode_uses_vllm_request_field(self):
        codec = OpenAICompatibleChatCodec(
            "model", structured_output_mode="vllm_structured_outputs"
        )
        encoded = codec.encode(self.request())

        self.assertNotIn("response_format", encoded)
        self.assertEqual(
            encoded["structured_outputs"],
            {"json": {"type": "object"}},
        )

    def test_bedrock_codec_translates_assistant_tool_use_and_tool_result(self):
        call = ModelToolCall("tool-1", "read_source", {"path": "header.cuh"})
        request = ModelRequest(
            messages=(
                ModelMessage("system", "system"),
                ModelMessage("user", "inspect"),
                ModelMessage("assistant", "", tool_calls=(call,)),
                ModelMessage("tool", "file contents", tool_call_id="tool-1"),
            ),
            max_output_tokens=512,
        )
        codec = BedrockClaudeMessagesCodec()
        encoded = codec.encode(request)

        self.assertEqual(encoded["system"], "system")
        self.assertEqual(encoded["messages"][1]["content"][0]["type"], "tool_use")
        self.assertEqual(encoded["messages"][2]["role"], "user")
        self.assertEqual(encoded["messages"][2]["content"][0]["type"], "tool_result")
        decoded = codec.decode(
            {
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
            "bedrock-fixture",
        )
        self.assertEqual(decoded.content, "done")
        self.assertEqual(decoded.stop_reason, ModelStopReason.COMPLETE)

    def test_bedrock_codec_uses_a_forced_tool_for_final_structured_output(self):
        codec = BedrockClaudeMessagesCodec()
        request = ModelRequest(
            messages=(ModelMessage("user", "return candidates"),),
            max_output_tokens=256,
            response_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        )
        encoded = codec.encode(request)
        tool_name = encoded["tools"][0]["name"]
        self.assertEqual(encoded["tool_choice"]["name"], tool_name)

        decoded = codec.decode(
            {
                "content": [
                    {
                        "type": "tool_use",
                        "id": "structured-1",
                        "name": tool_name,
                        "input": {"answer": "complete"},
                    }
                ],
                "stop_reason": "tool_use",
            },
            "bedrock-fixture",
        )
        self.assertEqual(decoded.stop_reason, ModelStopReason.COMPLETE)
        self.assertEqual(decoded.structured_output, {"answer": "complete"})
        self.assertEqual(decoded.tool_calls, ())

    def test_model_backend_registry_is_explicit_and_rejects_duplicates(self):
        backend = SequencedModelBackend(((ModelStopReason.COMPLETE, "done"),))
        registry = ModelBackendRegistry((backend,))
        self.assertEqual(registry.names, ("fixture-model",))
        self.assertIs(registry.get("fixture-model"), backend)
        with self.assertRaises(ValueError):
            registry.register(backend)

    def test_model_programmer_normalizes_input_and_extracts_cuda_source(self):
        response = {
            "request_id": "model-request",
            "candidates": [
                {
                    "candidate_id": "candidate",
                    "dialect": "cuda",
                    "strategy": "vectorized loads",
                    "source": "explanation\n```cuda\n__global__ void kernel() {}\n```",
                }
            ],
        }
        backend = SequencedModelBackend(
            ((ModelStopReason.COMPLETE, json.dumps(response)),)
        )
        languages = InputLanguageAdapterRegistry.defaults()
        agent = ModelProgrammerAgent(
            backend=backend,
            prompt_builder=DeterministicProgrammerPromptBuilder(languages),
            decoder=StructuredProgrammerOutputDecoder(
                GeneratedSourceAdapterRegistry.defaults()
            ),
            max_output_tokens=1000,
        )
        request = ProgrammerRequest(
            problem=KernelProblem(
                "triton-problem", "@triton.jit\ndef kernel(): pass", "triton"
            ),
            reference_analysis=ReferenceAnalysis(BottleneckType.MEMORY_BOUND),
            mode=GenerationMode.INITIAL,
            candidate_count=1,
        )
        output = agent.generate(request)

        prompt_payload = json.loads(backend.requests[0].messages[1].content)
        self.assertEqual(prompt_payload["problem"]["source_language"], "triton")
        self.assertEqual(output.candidates[0].dialect, "raw_cuda")
        self.assertEqual(output.candidates[0].source, "__global__ void kernel() {}")
        self.assertEqual(output.metadata["attempt_count"], 1)
        self.assertEqual(output.metadata["recovery_phases"], ("initial",))

    def test_default_input_languages_preserve_source_in_common_envelope(self):
        registry = InputLanguageAdapterRegistry.defaults()
        fixtures = (
            ("python", SourceLanguage.PYTORCH),
            ("triton", SourceLanguage.TRITON),
            ("cuda", SourceLanguage.CUDA),
        )
        for dialect, expected in fixtures:
            normalized = registry.normalize(KernelProblem("p", "source", dialect))
            self.assertEqual(normalized.source_language, expected)
            self.assertEqual(normalized.source, "source")
            self.assertEqual(
                normalized.metadata["normalization"],
                "source_preserving_prompt_envelope",
            )

    def test_custom_input_language_adapter_can_be_registered(self):
        class ProjectDslAdapter:
            dialects = ("project_dsl",)

            def normalize(self, problem):
                return NormalizedKernelProblem(
                    problem_id=problem.problem_id,
                    source_language=SourceLanguage.CUDA,
                    source=problem.reference_source,
                    interface_contract="project-owned callable contract",
                    metadata={"adapter": "project"},
                )

        registry = InputLanguageAdapterRegistry((ProjectDslAdapter(),))
        normalized = registry.normalize(
            KernelProblem("project", "project source", "project_dsl")
        )

        self.assertEqual(registry.dialects, ("project_dsl",))
        self.assertEqual(normalized.interface_contract, "project-owned callable contract")
        self.assertEqual(normalized.metadata, {"adapter": "project"})

    def test_generated_source_rejects_ambiguous_matching_blocks(self):
        adapter = GeneratedSourceAdapterRegistry.defaults().resolve("raw_cuda")
        with self.assertRaises(ValueError):
            adapter.extract("```cuda\nfirst\n```\n```cuda\nsecond\n```")

    def test_model_programmer_runs_through_full_cpu_control_loop(self):
        model_response = {
            "request_id": "end-to-end",
            "candidates": [
                {
                    "candidate_id": "generated",
                    "dialect": "raw_cuda",
                    "strategy": "fixture generated strategy",
                    "source": "__global__ void generated() {}",
                }
            ],
        }
        backend = SequencedModelBackend(
            ((ModelStopReason.COMPLETE, json.dumps(model_response)),)
        )
        programmer = ModelProgrammerAgent(
            backend=backend,
            prompt_builder=DeterministicProgrammerPromptBuilder(
                InputLanguageAdapterRegistry.defaults()
            ),
            decoder=StructuredProgrammerOutputDecoder(
                GeneratedSourceAdapterRegistry.defaults()
            ),
            max_output_tokens=1000,
        )
        validator = TableValidator(
            {"generated": ValidationResult(ValidationStatus.VALID, runtime_ns=75)}
        )
        profiler = TableProfiler(
            {"generated": ProfileResult("fixture", STALL_METRICS)}
        )
        result = make_agent(
            RecordingClassifier(), programmer, validator, profiler
        ).run(
            KernelProblem("pytorch", "class Model: pass", "python"),
            OptimizationConfig(iterations=1, candidates_per_iteration=1),
        )

        self.assertEqual(result.best.candidate.candidate_id, "generated")
        self.assertEqual(validator.calls, ["generated"])
        self.assertEqual(profiler.calls, ["generated"])
        self.assertEqual(len(backend.requests), 1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.problem = KernelProblem(
            problem_id="reduce",
            reference_source="return sum(values)",
            reference_dialect="python",
        )

    def test_closed_loop_classifies_once_profiles_only_valid_and_reuses_guidance(self):
        invalid = Candidate("bad", "invalid cuda", "raw_cuda", "first attempt")
        slow = Candidate("slow", "valid cuda", "raw_cuda", "scalar reduction")
        fast = Candidate("fast", "valid cute", "cute", "tiled CuTe reduction")
        classifier = RecordingClassifier()
        generator = SequencedGenerator(((invalid, slow), (fast,)))
        validator = TableValidator(
            {
                "bad": ValidationResult(ValidationStatus.COMPILE_ERROR, message="syntax error"),
                "slow": ValidationResult(ValidationStatus.VALID, runtime_ns=200),
                "fast": ValidationResult(ValidationStatus.VALID, runtime_ns=80),
            }
        )
        profiler = TableProfiler(
            {
                "slow": ProfileResult("fixture-profiler", STALL_METRICS),
                "fast": ProfileResult("fixture-profiler", dict(STALL_METRICS, **{
                    "smsp__warp_issue_stalled_memory_dependency_per_warp_active.pct": 20.0,
                    "launch__registers_per_thread": 64.0,
                })),
            }
        )
        search = BestFirstFeedbackSearch()
        result = make_agent(classifier, generator, validator, profiler, search=search).run(
            self.problem,
            OptimizationConfig(iterations=2, candidates_per_iteration=2),
        )

        self.assertEqual(classifier.calls, 1)
        self.assertEqual(validator.calls, ["slow", "fast"])
        self.assertEqual(profiler.calls, ["slow", "fast"])
        self.assertEqual(generator.requests[0].mode, GenerationMode.INITIAL)
        second = generator.requests[1]
        self.assertEqual(second.mode, GenerationMode.OPTIMIZE)
        self.assertEqual(second.parent.candidate_id, "slow")
        self.assertIs(second.feedback, result.evaluations[1].guidance)
        self.assertIs(second.profile_analysis, result.evaluations[1].analysis)
        self.assertIn("Cache reused data", second.feedback.render())
        self.assertEqual(result.best.candidate.candidate_id, "fast")
        self.assertEqual(len(search.evaluations), 3)
        self.assertEqual(
            profiler.build_artifacts,
            [result.evaluations[1].build.artifact, result.evaluations[2].build.artifact],
        )
        self.assertIs(validator.artifacts[0], profiler.build_artifacts[0])
        self.assertIs(validator.artifacts[1], profiler.build_artifacts[1])

    def test_all_failures_switch_generation_to_debug_mode(self):
        first = Candidate("first", "broken", "raw_cuda", "first")
        repaired = Candidate("repair", "still broken", "raw_cuda", "repair")
        classifier = RecordingClassifier()
        generator = SequencedGenerator(((first,), (repaired,)))
        validator = TableValidator(
            {
                "first": ValidationResult(ValidationStatus.INCORRECT, message="wrong output"),
                "repair": ValidationResult(ValidationStatus.CRASHED, message="runtime failure"),
            }
        )
        profiler = TableProfiler({})

        result = make_agent(classifier, generator, validator, profiler).run(
            self.problem,
            OptimizationConfig(iterations=2, candidates_per_iteration=1),
        )

        self.assertEqual(generator.requests[1].mode, GenerationMode.DEBUG)
        self.assertEqual(generator.requests[1].parent.candidate_id, "first")
        self.assertIsNone(generator.requests[1].feedback)
        self.assertEqual(generator.requests[1].failure.status, ValidationStatus.INCORRECT)
        self.assertEqual(generator.requests[1].failure.message, "wrong output")
        self.assertEqual(profiler.calls, [])
        self.assertIsNone(result.best)

    def test_source_registry_is_open_to_new_dialects(self):
        class DslAdapter:
            dialect = "future_dsl"

            def prepare(self, candidate):
                return PreparedCandidate(candidate, "translated:" + candidate.source)

        sources = SourceAdapterRegistry((RawCudaSourceAdapter(),))
        sources.register(DslAdapter())
        candidate = Candidate("dsl", "kernel", "future_dsl", "custom")
        prepared = sources.get("future_dsl").prepare(candidate)

        self.assertEqual(prepared.compilation_unit, "translated:kernel")
        self.assertEqual(sources.dialects, ("future_dsl", "raw_cuda"))

    def test_reusing_agent_resets_search_between_runs(self):
        first = Candidate("first", "valid", "raw_cuda", "first run")
        second = Candidate("second", "valid", "raw_cuda", "second run")
        classifier = RecordingClassifier()
        generator = SequencedGenerator(((first,), (second,)))
        validator = TableValidator(
            {
                "first": ValidationResult(ValidationStatus.VALID, runtime_ns=100),
                "second": ValidationResult(ValidationStatus.VALID, runtime_ns=90),
            }
        )
        profiles = {
            "first": ProfileResult("fixture-profiler", STALL_METRICS),
            "second": ProfileResult("fixture-profiler", STALL_METRICS),
        }
        search = BestFirstFeedbackSearch()
        agent = make_agent(
            classifier,
            generator,
            validator,
            TableProfiler(profiles),
            search=search,
        )

        agent.run(self.problem, OptimizationConfig(iterations=1, candidates_per_iteration=1))
        agent.run(self.problem, OptimizationConfig(iterations=1, candidates_per_iteration=1))

        self.assertEqual(generator.requests[0].mode, GenerationMode.INITIAL)
        self.assertEqual(generator.requests[1].mode, GenerationMode.INITIAL)
        self.assertEqual(classifier.calls, 2)
        self.assertEqual([item.candidate.candidate_id for item in search.evaluations], ["second"])


class BuildBoundaryAndCuTeTests(unittest.TestCase):
    def setUp(self):
        self.problem = KernelProblem("problem", "reference", "python")

    def test_load_inline_plan_is_content_addressed_and_signature_shaped(self):
        adapter = RawCudaSourceAdapter(
            compiler_flags=("-O3",),
            include_paths=("/headers",),
            cpp_sources=("void launch();",),
            exported_functions=("launch",),
            extra_cflags=("-Wall",),
            extra_ldflags=("-lcuda",),
        )
        prepared = adapter.prepare(
            Candidate("candidate-1", "__global__ void kernel() {}", "raw_cuda", "base")
        )
        planner = LoadInlineBuildPlanner(module_prefix="test kernel")
        request = BuildRequest(self.problem, prepared)

        first = planner.plan(request)
        second = planner.plan(request)
        changed = planner.plan(
            BuildRequest(
                self.problem,
                adapter.prepare(
                    Candidate(
                        "candidate-1",
                        "__global__ void kernel() { return; }",
                        "raw_cuda",
                        "base",
                    )
                ),
            )
        )

        self.assertEqual(first, second)
        self.assertNotEqual(first.name, changed.name)
        self.assertTrue(first.name.startswith("test_kernel_candidate_1_"))
        kwargs = first.as_kwargs()
        self.assertEqual(
            tuple(kwargs),
            (
                "name",
                "cpp_sources",
                "cuda_sources",
                "functions",
                "extra_cflags",
                "extra_cuda_cflags",
                "extra_ldflags",
                "extra_include_paths",
                "build_directory",
                "verbose",
                "with_cuda",
                "is_python_module",
                "with_pytorch_error_handling",
                "keep_intermediates",
                "no_implicit_headers",
            ),
        )
        self.assertEqual(kwargs["cpp_sources"], ["void launch();"])
        self.assertEqual(kwargs["cuda_sources"], [prepared.compilation_unit])
        self.assertEqual(kwargs["functions"], ["launch"])
        self.assertEqual(kwargs["extra_cuda_cflags"], ["-O3"])
        self.assertEqual(kwargs["extra_include_paths"], ["/headers"])
        self.assertTrue(kwargs["keep_intermediates"])

    def test_load_inline_backend_is_injectable_and_captures_module_file(self):
        calls = []

        def fake_load_inline(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(__file__="/fixture/build/extension.so")

        with tempfile.TemporaryDirectory() as build_root:
            planner = LoadInlineBuildPlanner(build_root=build_root)
            backend = LoadInlineBuildBackend(planner, fake_load_inline)
            prepared = RawCudaSourceAdapter().prepare(
                Candidate("kernel", "cuda source", "raw_cuda", "strategy")
            )
            result = backend.build(BuildRequest(self.problem, prepared))

            self.assertTrue(result.succeeded)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], result.plan.as_kwargs())
            self.assertEqual(result.artifact.shared_library_path, "/fixture/build/extension.so")
            self.assertEqual(result.artifact.build_directory, result.plan.build_directory)
            self.assertTrue(Path(result.plan.build_directory).is_dir())
            self.assertEqual(result.artifact.cubin_paths, ())
            self.assertEqual(result.artifact.kernel_symbols, ())

    def test_load_inline_backend_reports_real_exception_without_fabricated_artifact(self):
        def failing_load_inline(**kwargs):
            raise RuntimeError("fixture compiler unavailable")

        prepared = RawCudaSourceAdapter().prepare(
            Candidate("kernel", "cuda source", "raw_cuda", "strategy")
        )
        result = LoadInlineBuildBackend(
            LoadInlineBuildPlanner(), failing_load_inline
        ).build(BuildRequest(self.problem, prepared))

        self.assertEqual(result.status, BuildStatus.FAILED)
        self.assertIsNone(result.artifact)
        self.assertEqual(result.message, "RuntimeError: fixture compiler unavailable")
        self.assertEqual(result.evidence["exception_type"], "RuntimeError")

    def test_cute_configuration_reaches_load_inline_plan_without_arch_inference(self):
        cutlass_root = Path("/opt/cutlass")
        project_include = Path("/project/include")
        config = CuTeBuildConfiguration(
            cutlass_root=str(cutlass_root),
            include_paths=(str(project_include), str(cutlass_root / "include")),
            cuda_flags=("--expt-relaxed-constexpr", "-std=c++17", "-O3"),
            cpp_sources=("torch::Tensor launch(torch::Tensor x);",),
            exported_functions=("launch",),
        )
        prepared = CuTeSourceAdapter(configuration=config).prepare(
            Candidate("cute", "#include <cute/tensor.hpp>", "cute", "CuTe layout")
        )
        plan = LoadInlineBuildPlanner().plan(BuildRequest(self.problem, prepared))

        self.assertEqual(
            plan.extra_include_paths,
            (
                str(cutlass_root / "include"),
                str(cutlass_root / "tools" / "util" / "include"),
                str(project_include),
            ),
        )
        self.assertEqual(
            plan.extra_cuda_cflags,
            ("--expt-relaxed-constexpr", "-std=c++17", "-O3"),
        )
        self.assertFalse(prepared.adapter_metadata["target_architecture_configured"])
        self.assertEqual(plan.functions, ("launch",))
        self.assertEqual(plan.cpp_sources, ("torch::Tensor launch(torch::Tensor x);",))

    def test_cute_architecture_flags_are_explicit_passthrough(self):
        gencode = ("-gencode=arch=compute_80,code=sm_80",)
        prepared = CuTeSourceAdapter(
            configuration=CuTeBuildConfiguration(gencode_flags=gencode)
        ).prepare(Candidate("cute", "source", "cute", "WGMMA"))

        self.assertEqual(prepared.compiler_flags[-1:], gencode)
        self.assertTrue(prepared.adapter_metadata["target_architecture_configured"])


class MCTSSearchTests(unittest.TestCase):
    def setUp(self):
        self.reference = ReferenceAnalysis(
            bottleneck=BottleneckType.LATENCY_BOUND,
            rationale="fixture",
            baseline_runtime_ns=1000,
        )

    def test_reward_backpropagation_and_asymmetric_progressive_widening(self):
        search = MCTSSearch()
        self.assertAlmostEqual(search.config.uct_constant, math.sqrt(2.0))
        self.assertEqual(search.config.progressive_widening_alpha, 0.5)
        self.assertEqual(search.config.root_failed_widening, 2.0)
        self.assertEqual(search.config.successful_widening, 3.0)
        self.assertEqual(search.config.failed_repair_limit, 3)
        search.reset(self.reference)
        decision = search.select()
        self.assertEqual(decision.mode, GenerationMode.INITIAL)
        self.assertEqual(decision.candidate_limit, 2)

        valid = make_evaluation("valid", self.reference, ValidationStatus.VALID, 500)
        incorrect = make_evaluation("incorrect", self.reference, ValidationStatus.INCORRECT)
        search.observe(valid)
        search.observe(incorrect)

        self.assertAlmostEqual(search.reward_for(valid), math.log(2.0))
        self.assertEqual(search.reward_for(incorrect), -2.0)
        self.assertEqual(
            search.reward_for(
                make_evaluation("compile", self.reference, ValidationStatus.COMPILE_ERROR)
            ),
            -3.0,
        )
        root = search.node_view()
        self.assertEqual(root.visits, 3)
        self.assertAlmostEqual(root.total_reward, math.log(2.0) - 2.0)
        self.assertEqual(search.child_limit(), 3)
        self.assertEqual(search.child_limit("valid"), 3)
        self.assertEqual(search.child_limit("incorrect"), 2)
        self.assertEqual(len(search.memory[0].tool_statuses), 15)
        self.assertEqual(search.memory[0].speedup, 2.0)

    def test_uct_selects_successful_node_and_reuses_full_expert_feedback(self):
        search = MCTSSearch()
        search.reset(self.reference)
        search.select()
        fast = make_evaluation("fast", self.reference, ValidationStatus.VALID, 500)
        slow = make_evaluation("slow", self.reference, ValidationStatus.VALID, 800)
        search.observe(fast)
        search.observe(slow)

        decision = search.select()

        self.assertEqual(decision.mode, GenerationMode.OPTIMIZE)
        self.assertEqual(decision.parent.candidate_id, "fast")
        self.assertEqual(decision.candidate_limit, 3)
        self.assertIs(decision.feedback, fast.guidance)
        self.assertIs(decision.profile_analysis, fast.analysis)
        self.assertEqual(len(decision.feedback.executions), 15)
        self.assertEqual(len(decision.search_memory), 2)

    def test_virtual_root_child_reexpands_after_unpromising_seeds(self):
        search = MCTSSearch()
        search.reset(self.reference)
        search.select()
        search.observe(
            make_evaluation("compile", self.reference, ValidationStatus.COMPILE_ERROR)
        )
        search.observe(make_evaluation("crash", self.reference, ValidationStatus.CRASHED))

        decision = search.select()

        self.assertEqual(decision.mode, GenerationMode.INITIAL)
        self.assertIsNone(decision.parent)
        self.assertEqual(decision.reason, "virtual ROOT child won UCT")
        self.assertEqual(decision.candidate_limit, 1)

    def test_three_failed_repairs_mark_a_failed_node_terminal(self):
        search = MCTSSearch()
        search.reset(self.reference)
        next_id = 0

        for _ in range(200):
            decision = search.select()
            count = min(2, decision.candidate_limit)
            for _ in range(count):
                candidate_id = "failure-%d" % next_id
                next_id += 1
                search.observe(
                    make_evaluation(
                        candidate_id,
                        self.reference,
                        ValidationStatus.COMPILE_ERROR,
                    )
                )
            terminal_failed = [
                evaluation.candidate.candidate_id
                for evaluation in search.evaluations
                if search.node_view(evaluation.candidate.candidate_id).terminal
            ]
            if terminal_failed:
                break

        self.assertTrue(terminal_failed)
        terminal = search.node_view(terminal_failed[0])
        self.assertGreaterEqual(len(terminal.child_candidate_ids), 3)

    def test_orchestrator_wires_mcts_feedback_and_memory_into_programmer(self):
        slow = Candidate("slow", "valid cuda", "raw_cuda", "scalar")
        broken = Candidate("broken", "invalid cuda", "raw_cuda", "unrolled")
        fast = Candidate("fast", "valid cute", "cute", "tiled")
        programmer = SequencedGenerator(((slow, broken), (fast,)))
        validator = TableValidator(
            {
                "slow": ValidationResult(ValidationStatus.VALID, runtime_ns=500),
                "broken": ValidationResult(ValidationStatus.COMPILE_ERROR),
                "fast": ValidationResult(ValidationStatus.VALID, runtime_ns=250),
            }
        )
        profiler = TableProfiler(
            {
                "slow": ProfileResult("fixture", STALL_METRICS),
                "fast": ProfileResult("fixture", STALL_METRICS),
            }
        )
        search = MCTSSearch()
        agent = make_agent(
            RecordingClassifier(baseline_runtime_ns=1000),
            programmer,
            validator,
            profiler,
            search=search,
        )

        result = agent.run(
            KernelProblem("problem", "reference", "python"),
            OptimizationConfig(iterations=2, candidates_per_iteration=2),
        )

        second_request = programmer.requests[1]
        self.assertEqual(second_request.mode, GenerationMode.OPTIMIZE)
        self.assertEqual(second_request.parent.candidate_id, "slow")
        self.assertEqual(len(second_request.feedback.executions), 15)
        self.assertEqual(len(second_request.search_memory), 2)
        self.assertEqual(result.best.candidate.candidate_id, "fast")
        self.assertEqual(search.node_view("fast").parent_candidate_id, "slow")


class EnergyContractTests(unittest.TestCase):
    def test_environment_switches_are_mutually_exclusive_and_explicit(self):
        disabled = energy_configuration_from_environment({})
        measure = energy_configuration_from_environment(
            {"IFCO_ENERGY_MEASURE": "1", "IFCO_ENERGY_BASELINE_PROXY_PJ": "8380"}
        )
        aware = energy_configuration_from_environment(
            {
                "IFCO_ENERGY_AWARE": "true",
                "IFCO_ENERGY_BASELINE_PROXY_PJ": "8380",
                "IFCO_ENERGY_EPSILON": "0.001",
            }
        )

        self.assertEqual(disabled.mode, EnergyMode.DISABLED)
        self.assertFalse(any(vars(disabled.switches).values()))
        self.assertEqual(measure.mode, EnergyMode.MEASURE)
        self.assertTrue(measure.switches.collect_proxy)
        self.assertTrue(measure.switches.record_measurement)
        self.assertFalse(measure.switches.modify_reward)
        self.assertFalse(measure.switches.add_prompt_preferences)
        self.assertFalse(measure.switches.run_energy_tools)
        self.assertTrue(all(vars(aware.switches).values()))

        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            energy_configuration_from_environment(
                {"IFCO_ENERGY_AWARE": "1", "IFCO_ENERGY_MEASURE": "1"}
            )
        with self.assertRaisesRegex(ValueError, "requires explicit IFCO_ENERGY_EPSILON"):
            energy_configuration_from_environment(
                {
                    "IFCO_ENERGY_AWARE": "1",
                    "IFCO_ENERGY_BASELINE_PROXY_PJ": "8380",
                }
            )

    def test_proxy_terms_are_deterministic_and_active_missing_metrics_fail(self):
        profile = ProfileResult("fixture", ENERGY_METRICS)
        measure = EnergyConfiguration(
            mode=EnergyMode.MEASURE,
            baseline_proxy_pj=8380.0,
        )
        result = compute_energy_profile(profile, measure)

        self.assertEqual(result.status, EnergyProfileStatus.AVAILABLE)
        self.assertEqual(
            result.term_costs_pj,
            {"dram": 2000.0, "uncoalesced": 2000.0, "spill": 160.0, "instructions": 30.0},
        )
        self.assertEqual(result.proxy_cost_pj, 4190.0)
        self.assertEqual(result.energy_reduction, 2.0)
        missing = compute_energy_profile(ProfileResult("fixture", {}), measure)
        self.assertEqual(missing.status, EnergyProfileStatus.MISSING_METRICS)

        aware = EnergyConfiguration(
            mode=EnergyMode.AWARE,
            baseline_proxy_pj=8380.0,
            reward_epsilon=0.001,
        )
        with self.assertRaises(EnergyMetricError):
            compute_energy_profile(ProfileResult("fixture", {}), aware)

    def test_four_energy_tools_bypass_stage1_only_in_aware_mode(self):
        registry = build_energy_tool_registry()
        self.assertEqual(
            tuple(spec.display_name for spec in registry.catalog),
            ("BankConflict", "SpillTraffic", "Uncoalesced", "RedundantBarrier"),
        )
        engine = SemanticGuidanceEngine(ToolRegistry(), energy_registry=registry)
        candidate = RawCudaSourceAdapter().prepare(
            Candidate("energy-kernel", "source", "raw_cuda", "strategy")
        )
        aware = EnergyConfiguration(
            mode=EnergyMode.AWARE,
            baseline_proxy_pj=8380.0,
            reward_epsilon=0.001,
        )
        guidance = engine.advise(
            ReferenceAnalysis(BottleneckType.COMPUTE_BOUND),
            candidate,
            ProfileResult("fixture", ENERGY_METRICS),
            aware,
        )
        self.assertEqual(len(guidance.energy_executions), 4)
        self.assertTrue(
            all(execution.status is ToolRunStatus.TRIGGERED for execution in guidance.energy_executions)
        )
        self.assertTrue(
            all(finding.severity is Severity.LOW for finding in guidance.energy_findings)
        )

        passive = engine.advise(
            ReferenceAnalysis(BottleneckType.COMPUTE_BOUND),
            candidate,
            ProfileResult("fixture", ENERGY_METRICS),
            EnergyConfiguration(mode=EnergyMode.MEASURE),
        )
        self.assertEqual(passive.energy_executions, ())

        memory_bound = engine.advise(
            ReferenceAnalysis(BottleneckType.MEMORY_BOUND),
            candidate,
            ProfileResult("fixture", ENERGY_METRICS),
            aware,
        )
        statuses = {
            execution.tool_name: execution.status
            for execution in memory_bound.energy_executions
        }
        self.assertEqual(statuses["energy_uncoalesced"], ToolRunStatus.NOT_TRIGGERED)
        self.assertEqual(statuses["energy_bank_conflict"], ToolRunStatus.TRIGGERED)

    def test_measure_prompt_is_byte_identical_and_aware_adds_subordinate_section(self):
        builder = DeterministicProgrammerPromptBuilder(
            InputLanguageAdapterRegistry.defaults()
        )
        base = dict(
            problem=KernelProblem("p", "source", "python"),
            reference_analysis=ReferenceAnalysis(BottleneckType.MEMORY_BOUND),
            mode=GenerationMode.INITIAL,
            candidate_count=1,
        )
        disabled_request = builder.build(ProgrammerRequest(**base), 1000)
        measure_request = builder.build(
            ProgrammerRequest(
                **base,
                energy=EnergyConfiguration(mode=EnergyMode.MEASURE),
            ),
            1000,
        )
        aware_request = builder.build(
            ProgrammerRequest(
                **base,
                energy=EnergyConfiguration(
                    mode=EnergyMode.AWARE,
                    baseline_proxy_pj=8380.0,
                    reward_epsilon=0.001,
                ),
            ),
            1000,
        )

        self.assertEqual(disabled_request, measure_request)
        aware_payload = json.loads(aware_request.messages[1].content)
        self.assertIn("energy_preferences", aware_payload)
        self.assertIn("subordinate to speed", aware_payload["energy_preferences"]["policy"])

    def test_mcts_reward_uses_explicit_energy_weight_only_in_aware_mode(self):
        reference = ReferenceAnalysis(
            BottleneckType.COMPUTE_BOUND,
            baseline_runtime_ns=100,
        )
        evaluation = make_evaluation(
            "energy-reward", reference, ValidationStatus.VALID, runtime_ns=50
        )
        evaluation = replace(
            evaluation,
            energy_profile=EnergyProfile(
                status=EnergyProfileStatus.AVAILABLE,
                proxy_cost_pj=4190.0,
                energy_reduction=2.0,
                term_costs_pj={"instructions": 4190.0},
            ),
        )
        search = MCTSSearch()
        search.reset(reference)
        self.assertAlmostEqual(search.reward_for(evaluation), math.log(2.0))
        search.reset(
            reference,
            EnergyConfiguration(
                mode=EnergyMode.AWARE,
                baseline_proxy_pj=8380.0,
                reward_epsilon=0.01,
            ),
        )
        self.assertAlmostEqual(
            search.reward_for(evaluation),
            math.log(2.0) + 0.01 * math.log(2.0),
        )

    def test_passive_mode_records_proxy_and_calls_only_injected_posthoc_meter(self):
        class FixtureMeter:
            def __init__(self):
                self.requests = []

            def measure(self, request):
                self.requests.append(request)
                return EnergyMeasurement(
                    dynamic_energy_mj=12.5,
                    repetitions=3,
                    protocol_name="deterministic_fixture",
                    evidence={"locally_measured": False},
                )

        meter = FixtureMeter()
        candidate = Candidate("energy-passive", "source", "raw_cuda", "strategy")
        validator = TableValidator(
            {"energy-passive": ValidationResult(ValidationStatus.VALID, runtime_ns=100)}
        )
        agent = make_agent(
            RecordingClassifier(),
            SequencedGenerator(((candidate,),)),
            validator,
            TableProfiler(
                {"energy-passive": ProfileResult("fixture", ENERGY_METRICS)}
            ),
            energy_meter=meter,
        )
        result = agent.run(
            KernelProblem("p", "source", "python"),
            OptimizationConfig(
                iterations=1,
                candidates_per_iteration=1,
                energy=EnergyConfiguration(mode=EnergyMode.MEASURE),
            ),
        )

        self.assertEqual(result.evaluations[0].energy_profile.proxy_cost_pj, 4190.0)
        self.assertEqual(result.evaluations[0].guidance.energy_executions, ())
        self.assertEqual(result.energy_measurement.dynamic_energy_mj, 12.5)
        self.assertEqual(len(meter.requests), 1)


class GuidanceTests(unittest.TestCase):
    def test_user_defined_tool_decorator_joins_proactive_orchestration(self):
        registry = ToolRegistry()
        specification = ToolSpecification(
            name="project_bank_conflict",
            display_name="Project bank-conflict policy",
            category=ToolCategory.NCU,
            bottlenecks=frozenset((BottleneckType.MEMORY_BOUND,)),
            required_metrics=("project__bank_conflicts",),
            trigger_description="Project policy triggers above zero conflicts.",
            source_locator="user:test_pipeline.py",
            display_order=100,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=10,
            implementation_notes="Trusted CPU-only test callback.",
            parameters={"conflicts_above": 0.0},
        )
        calls = []

        @registry.register_function(specification)
        def analyze(kernel_name, metrics):
            calls.append((kernel_name, metrics["project__bank_conflicts"]))
            finding = ToolFinding(
                tool_name="project_bank_conflict",
                severity=Severity.HIGH,
                title="Project bank-conflict rule",
                summary="Fixture conflicts were reported.",
                root_cause="Fixture shared-memory layout.",
                recommendations=("Change the fixture layout.",),
                observed_metrics={"project__bank_conflicts": metrics["project__bank_conflicts"]},
            )
            return ToolExecution(
                tool_name="project_bank_conflict",
                status=ToolRunStatus.TRIGGERED,
                reason="project threshold triggered",
                finding=finding,
            )

        candidate = RawCudaSourceAdapter().prepare(
            Candidate("kernel", "source", "raw_cuda", "strategy")
        )
        engine = SemanticGuidanceEngine(registry)
        guidance = engine.advise(
            ReferenceAnalysis(BottleneckType.MEMORY_BOUND),
            candidate,
            ProfileResult("fixture", {"project__bank_conflicts": 3.0}),
        )

        self.assertEqual(calls, [("kernel", 3.0)])
        self.assertEqual(guidance.findings[0].tool_name, "project_bank_conflict")
        self.assertEqual(registry.catalog[0], specification)
        self.assertEqual(registry.catalog_records()[0]["parameters"], {"conflicts_above": 0.0})
        self.assertEqual(registry.unregister("project_bank_conflict").name, specification.name)
        self.assertEqual(registry.catalog, ())

    def test_user_defined_tool_missing_metrics_is_not_invoked(self):
        registry = ToolRegistry()
        specification = ToolSpecification(
            name="private_policy",
            display_name="Private policy",
            category=ToolCategory.NCU,
            bottlenecks=frozenset((BottleneckType.MIXED,)),
            required_metrics=("private__metric",),
            trigger_description="Private project condition.",
            source_locator="user:private",
            display_order=100,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=10,
            implementation_notes="Trusted test callback.",
        )

        @registry.register_function(specification)
        def must_not_run(kernel_name, metrics):
            raise AssertionError("callback should be filtered before invocation")

        guidance = SemanticGuidanceEngine(registry).advise(
            ReferenceAnalysis(BottleneckType.MIXED),
            RawCudaSourceAdapter().prepare(
                Candidate("kernel", "source", "raw_cuda", "strategy")
            ),
            ProfileResult("fixture", {}),
        )
        self.assertEqual(
            guidance.executions[0].status,
            ToolRunStatus.MISSING_METRICS,
        )

    def test_user_defined_tool_rejects_mismatched_output_identity(self):
        registry = ToolRegistry()
        specification = ToolSpecification(
            name="declared_tool",
            display_name="Declared tool",
            category=ToolCategory.NCU,
            bottlenecks=frozenset((BottleneckType.MIXED,)),
            required_metrics=(),
            trigger_description="Always execute in this contract test.",
            source_locator="user:contract-test",
            display_order=100,
            implementation_level=ToolImplementationLevel.DEEP,
            execution_priority=10,
            implementation_notes="Trusted test callback.",
        )

        @registry.register_function(specification)
        def wrong_identity(kernel_name, metrics):
            return ToolExecution(
                tool_name="different_tool",
                status=ToolRunStatus.NOT_TRIGGERED,
                reason="fixture mismatch",
            )

        with self.assertRaises(ValueError):
            SemanticGuidanceEngine(registry).advise(
                ReferenceAnalysis(BottleneckType.MIXED),
                RawCudaSourceAdapter().prepare(
                    Candidate("kernel", "source", "raw_cuda", "strategy")
                ),
                ProfileResult("fixture", {}),
            )

    def test_full_manuscript_registry_is_visible_with_implementation_levels(self):
        registry = build_manuscript_tool_registry()
        expected_names = (
            "tensor_core_underutilization",
            "tensor_core_moderate_utilization",
            "wgmma_instruction",
            "register_spill_detector",
            "memory_coalescing",
            "high_dram_throughput",
            "occupancy_limiter",
            "high_register_usage",
            "warp_stall_analyzer",
            "barrier_stall",
            "launch_overhead",
            "sync_overhead",
            "small_kernel",
            "memory_transfer",
            "inter_kernel_gap",
        )

        self.assertEqual(tuple(spec.name for spec in registry.catalog), expected_names)
        self.assertEqual(
            registry.implementation_summary,
            {"deep": 2, "catalog_only": 13},
        )
        self.assertEqual(
            tuple(
                spec.name
                for spec in registry.catalog
                if spec.implementation_level is ToolImplementationLevel.DEEP
            ),
            ("high_register_usage", "warp_stall_analyzer"),
        )
        self.assertEqual(
            {category: sum(spec.category is category for spec in registry.catalog)
             for category in ToolCategory},
            {ToolCategory.NCU: 8, ToolCategory.NSYS: 5, ToolCategory.SASS: 2},
        )
        self.assertTrue(all(spec.source_locator for spec in registry.catalog))
        self.assertEqual(
            tuple(record["name"] for record in registry.catalog_records()),
            expected_names,
        )

    def test_full_registry_reports_every_tool_through_one_execution_interface(self):
        engine = SemanticGuidanceEngine(build_manuscript_tool_registry())
        prepared = RawCudaSourceAdapter().prepare(
            Candidate("kernel", "source", "raw_cuda", "strategy")
        )

        guidance = engine.advise(
            ReferenceAnalysis(BottleneckType.LATENCY_BOUND),
            prepared,
            ProfileResult("fixture-profiler", STALL_METRICS),
        )

        self.assertEqual(len(guidance.executions), 15)
        statuses = {execution.tool_name: execution.status for execution in guidance.executions}
        self.assertEqual(statuses["warp_stall_analyzer"], ToolRunStatus.TRIGGERED)
        self.assertEqual(statuses["high_register_usage"], ToolRunStatus.TRIGGERED)
        self.assertEqual(statuses["wgmma_instruction"], ToolRunStatus.CATALOG_ONLY)
        self.assertEqual(
            sum(status is ToolRunStatus.CATALOG_ONLY for status in statuses.values()),
            13,
        )
        self.assertEqual(
            tuple(finding.tool_name for finding in guidance.findings),
            ("warp_stall_analyzer", "high_register_usage"),
        )

    def test_tools_run_in_priority_order_and_emit_ranked_semantic_guidance(self):
        engine = SemanticGuidanceEngine(ToolRegistry((HighRegisterUsageTool(), WarpStallTool())))
        reference = ReferenceAnalysis(BottleneckType.LATENCY_BOUND)
        candidate = Candidate("kernel", "source", "raw_cuda", "strategy")
        prepared = RawCudaSourceAdapter().prepare(candidate)

        guidance = engine.advise(
            reference,
            prepared,
            ProfileResult("fixture-profiler", STALL_METRICS),
        )

        self.assertEqual(
            [finding.tool_name for finding in guidance.findings],
            ["warp_stall_analyzer", "high_register_usage"],
        )
        self.assertEqual(guidance.findings[0].severity, Severity.CRITICAL)
        self.assertIn("Root cause:", guidance.render())
        self.assertIn("Recommended actions:", guidance.render())

    def test_bottleneck_filtering_and_missing_metrics_are_explicit(self):
        registry = ToolRegistry((WarpStallTool(), HighRegisterUsageTool()))
        engine = SemanticGuidanceEngine(registry)
        candidate = RawCudaSourceAdapter().prepare(
            Candidate("kernel", "source", "raw_cuda", "strategy")
        )
        guidance = engine.advise(
            ReferenceAnalysis(BottleneckType.COMPUTE_BOUND),
            candidate,
            ProfileResult("fixture-profiler", {}),
        )

        self.assertEqual(guidance.findings, ())
        self.assertNotIn("warp_stall_analyzer", guidance.skipped_tools)
        self.assertIn("high_register_usage", guidance.skipped_tools)
        statuses = {execution.tool_name: execution.status for execution in guidance.executions}
        self.assertEqual(statuses["warp_stall_analyzer"], ToolRunStatus.FILTERED)
        self.assertEqual(statuses["high_register_usage"], ToolRunStatus.MISSING_METRICS)


class DeterministicProfilerTests(unittest.TestCase):
    def setUp(self):
        self.problem = KernelProblem("kernel", "reference", "python")
        self.reference = ReferenceAnalysis(BottleneckType.LATENCY_BOUND)
        self.candidate = RawCudaSourceAdapter().prepare(
            Candidate("kernel", "source", "raw_cuda", "strategy")
        )
        self.validation = ValidationResult(ValidationStatus.VALID, runtime_ns=100)
        self.artifact = BuildArtifact(
            module_name="fixture_kernel",
            shared_library_path="/fixture/fixture_kernel.so",
            build_directory="/fixture",
        )

    def request(self):
        return ProfilerRequest(
            problem=self.problem,
            reference_analysis=self.reference,
            candidate=self.candidate,
            build_artifact=self.artifact,
            validation=self.validation,
        )

    def test_collection_merge_guidance_and_analysis_have_fixed_order(self):
        trace = []
        ncu = TableProfiler(
            {"kernel": ProfileResult("ncu", STALL_METRICS, artifacts=("ncu.rep",))},
            name="ncu",
            order=ProfileSourceOrder.NCU,
            trace=trace,
        )
        nsys = TableProfiler(
            {
                "kernel": ProfileResult(
                    "nsys",
                    {"launch_overhead_pct": 5.0},
                    artifacts=("timeline.nsys",),
                )
            },
            name="nsys",
            order=ProfileSourceOrder.NSYS,
            trace=trace,
        )
        sass = TableProfiler(
            {
                "kernel": ProfileResult(
                    "sass",
                    {"wgmma_count": 0.0, "hmma_count": 16.0},
                    artifacts=("z.sass", "a.sass", "a.sass"),
                )
            },
            name="sass",
            order=ProfileSourceOrder.SASS,
            trace=trace,
        )
        pipeline = DeterministicProfilerPipeline(
            collectors=(sass, ncu, nsys),
            guidance=SemanticGuidanceEngine(build_manuscript_tool_registry()),
        )

        first = pipeline.profile(self.request())
        second = pipeline.profile(self.request())

        self.assertEqual(pipeline.source_order, ("ncu", "nsys", "sass"))
        self.assertEqual(trace, ["ncu", "nsys", "sass", "ncu", "nsys", "sass"])
        expected_metric_order = (
            tuple(sorted(STALL_METRICS))
            + ("launch_overhead_pct",)
            + ("hmma_count", "wgmma_count")
        )
        self.assertEqual(tuple(first.profile.metrics), expected_metric_order)
        self.assertEqual(
            first.profile.artifacts,
            ("ncu.rep", "timeline.nsys", "a.sass", "z.sass"),
        )
        self.assertEqual(first.profile.sources, ("ncu", "nsys", "sass"))
        self.assertEqual(
            first.analysis.finding_order,
            ("warp_stall_analyzer", "high_register_usage"),
        )
        self.assertEqual(first.analysis.severity, Severity.CRITICAL)
        self.assertEqual(first, second)

    def test_metric_collisions_fail_instead_of_overwriting(self):
        first = TableProfiler(
            {"kernel": ProfileResult("first", {"shared_metric": 1.0})},
            name="first",
            order=10,
        )
        second = TableProfiler(
            {"kernel": ProfileResult("second", {"shared_metric": 2.0})},
            name="second",
            order=20,
        )
        pipeline = DeterministicProfilerPipeline(
            collectors=(second, first),
            guidance=SemanticGuidanceEngine(ToolRegistry()),
        )

        with self.assertRaises(MetricCollisionError):
            pipeline.profile(self.request())

    def test_collector_fragment_source_must_match_contract(self):
        class MismatchedCollector:
            name = "declared"
            order = 10

            def collect(self, request):
                return ProfileFragment("different", {})

        pipeline = DeterministicProfilerPipeline(
            collectors=(MismatchedCollector(),),
            guidance=SemanticGuidanceEngine(ToolRegistry()),
        )
        with self.assertRaises(ValueError):
            pipeline.profile(self.request())


class ModelInvariantTests(unittest.TestCase):
    def test_valid_result_requires_positive_runtime(self):
        with self.assertRaises(ValueError):
            ValidationResult(ValidationStatus.VALID)

    def test_invalid_result_cannot_claim_runtime(self):
        with self.assertRaises(ValueError):
            ValidationResult(ValidationStatus.INCORRECT, runtime_ns=10)

    def test_profiler_request_rejects_invalid_candidate(self):
        candidate = RawCudaSourceAdapter().prepare(
            Candidate("kernel", "source", "raw_cuda", "strategy")
        )
        with self.assertRaises(ValueError):
            ProfilerRequest(
                problem=KernelProblem("kernel", "reference", "python"),
                reference_analysis=ReferenceAnalysis(BottleneckType.MIXED),
                candidate=candidate,
                build_artifact=BuildArtifact(
                    "fixture", "/fixture/fixture.so", "/fixture"
                ),
                validation=ValidationResult(ValidationStatus.INCORRECT),
            )

    def test_programmer_output_requires_strategy_annotations(self):
        with self.assertRaises(ValueError):
            ProgrammerOutput(
                candidates=(Candidate("kernel", "source", "raw_cuda", ""),),
                backend_name="fixture",
            )


class RooflineClassifierTests(unittest.TestCase):
    def test_classifies_memory_compute_and_mixed_from_declared_inputs(self):
        problems = {
            "memory": RooflineSpecification(10, 10, 100, 10),
            "compute": RooflineSpecification(200, 10, 100, 10),
            "mixed": RooflineSpecification(100, 10, 100, 10),
        }
        classifier = RooflineReferenceClassifier(problems, mixed_band_fraction=0.10)

        observed = {
            name: classifier.classify(KernelProblem(name, "source", "python")).bottleneck
            for name in problems
        }

        self.assertEqual(observed["memory"], BottleneckType.MEMORY_BOUND)
        self.assertEqual(observed["compute"], BottleneckType.COMPUTE_BOUND)
        self.assertEqual(observed["mixed"], BottleneckType.MIXED)

    def test_mixed_band_is_rejected_when_out_of_range(self):
        with self.assertRaises(ValueError):
            RooflineReferenceClassifier({}, mixed_band_fraction=1.0)


if __name__ == "__main__":
    unittest.main()
