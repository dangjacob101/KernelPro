"""Model-backed Programmer implementation with structured source decoding."""

import json
from typing import Any, Dict, Mapping, Optional

from .interfaces import (
    ModelBackend,
    ProgrammerOutputDecoder,
    ProgrammerPromptBuilder,
)
from .energy import energy_preferences_prompt
from .languages import GeneratedSourceAdapterRegistry, InputLanguageAdapterRegistry
from .model_backends import TwoPhaseLongOutputRecovery
from .models import (
    Candidate,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelStopReason,
    ProgrammerOutput,
    ProgrammerRequest,
)


class DeterministicProgrammerPromptBuilder:
    """Route PyTorch, Triton, and CUDA inputs through one JSON prompt envelope."""

    def __init__(self, languages: InputLanguageAdapterRegistry) -> None:
        self._languages = languages

    def build(self, request: ProgrammerRequest, max_output_tokens: int) -> ModelRequest:
        normalized = self._languages.normalize(request.problem)
        payload: Dict[str, Any] = {
            "problem": {
                "problem_id": normalized.problem_id,
                "source_language": normalized.source_language.value,
                "source": normalized.source,
                "description": normalized.description,
                "interface_contract": normalized.interface_contract,
            },
            "reference_analysis": {
                "bottleneck": request.reference_analysis.bottleneck.value,
                "operations": list(request.reference_analysis.operations),
                "rationale": request.reference_analysis.rationale,
                "baseline_runtime_ns": request.reference_analysis.baseline_runtime_ns,
            },
            "generation": {
                "mode": request.mode.value,
                "candidate_count": request.candidate_count,
                "iteration": request.iteration,
            },
            "parent": _candidate_record(request.parent),
            "failure": None
            if request.failure is None
            else {
                "status": request.failure.status.value,
                "message": request.failure.message,
            },
            "expert_guidance": None
            if request.feedback is None
            else request.feedback.render(),
            "profile_analysis": None
            if request.profile_analysis is None
            else {
                "bottleneck": request.profile_analysis.bottleneck.value,
                "severity": None
                if request.profile_analysis.severity is None
                else request.profile_analysis.severity.value,
                "summary": request.profile_analysis.summary,
                "recommendations": list(request.profile_analysis.recommendations),
            },
            "search_memory": [
                {
                    "candidate_id": item.candidate_id,
                    "parent_candidate_id": item.parent_candidate_id,
                    "strategy": item.strategy,
                    "validation_status": item.validation_status.value,
                    "validation_message": item.validation_message,
                    "runtime_ns": item.runtime_ns,
                    "speedup": item.speedup,
                    "tool_statuses": [
                        [name, status.value] for name, status in item.tool_statuses
                    ],
                    "recommendations": list(item.recommendations),
                }
                for item in request.search_memory
            ],
        }
        energy_prompt = energy_preferences_prompt(request.energy)
        if energy_prompt is not None:
            payload["energy_preferences"] = {
                "policy": energy_prompt,
                "expert_guidance": None
                if request.feedback is None
                else request.feedback.render_energy(),
                "reward_epsilon": request.energy.reward_epsilon,
            }
        user_prompt = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return ModelRequest(
            messages=(
                ModelMessage(
                    "system",
                    "Generate complete CUDA candidates as the requested JSON object. "
                    "Each source must be self-contained; annotate every strategy.",
                ),
                ModelMessage("user", user_prompt),
            ),
            max_output_tokens=max_output_tokens,
            response_schema=_PROGRAMMER_SCHEMA,
            metadata={
                "problem_id": request.problem.problem_id,
                "mode": request.mode.value,
                "iteration": request.iteration,
            },
        )


class StructuredProgrammerOutputDecoder:
    def __init__(self, sources: GeneratedSourceAdapterRegistry) -> None:
        self._sources = sources

    def decode(
        self,
        request: ProgrammerRequest,
        response: ModelResponse,
    ) -> ProgrammerOutput:
        if response.stop_reason is not ModelStopReason.COMPLETE:
            raise ValueError(
                "Programmer requires a complete response, got %s"
                % response.stop_reason.value
            )
        payload = (
            response.structured_output
            if response.structured_output is not None
            else _json_object(response.content)
        )
        if not isinstance(payload.get("request_id"), str):
            raise ValueError("structured Programmer output requires a string request_id")
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ValueError("structured Programmer output requires a candidates list")
        if len(raw_candidates) > request.candidate_count:
            raise ValueError("model exceeded requested candidate_count")
        candidates = []
        for raw in raw_candidates:
            if not isinstance(raw, Mapping):
                raise ValueError("each structured candidate must be an object")
            required = ("candidate_id", "source", "dialect", "strategy")
            missing = tuple(name for name in required if not isinstance(raw.get(name), str))
            if missing:
                raise ValueError("candidate fields must be strings: %s" % ", ".join(missing))
            source_adapter = self._sources.resolve(raw["dialect"])
            candidates.append(
                Candidate(
                    candidate_id=raw["candidate_id"].strip(),
                    source=source_adapter.extract(raw["source"]),
                    dialect=source_adapter.dialect,
                    strategy=raw["strategy"].strip(),
                )
            )
        return ProgrammerOutput(
            candidates=tuple(candidates),
            backend_name=response.backend_name,
            request_id=str(payload.get("request_id") or ""),
            metadata={"model_name": response.model_name},
        )


class ModelProgrammerAgent:
    """Connect a model backend to the existing Programmer contract."""

    def __init__(
        self,
        backend: ModelBackend,
        prompt_builder: ProgrammerPromptBuilder,
        decoder: ProgrammerOutputDecoder,
        max_output_tokens: int,
    ) -> None:
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive")
        self._prompt_builder = prompt_builder
        self._decoder = decoder
        self._max_output_tokens = max_output_tokens
        self._recovery = TwoPhaseLongOutputRecovery(backend)

    def generate(self, request: ProgrammerRequest) -> ProgrammerOutput:
        model_request = self._prompt_builder.build(request, self._max_output_tokens)
        run = self._recovery.run(model_request)
        decoded = self._decoder.decode(request, run.response)
        metadata = dict(decoded.metadata)
        metadata.update(
            {
                "recovery_phases": tuple(attempt.phase.value for attempt in run.attempts),
                "attempt_count": len(run.attempts),
                "final_max_output_tokens": run.attempts[-1].request.max_output_tokens,
            }
        )
        return ProgrammerOutput(
            candidates=decoded.candidates,
            backend_name=decoded.backend_name,
            request_id=decoded.request_id,
            metadata=metadata,
        )


def _candidate_record(candidate: Optional[Candidate]) -> Optional[Mapping[str, Any]]:
    if candidate is None:
        return None
    return {
        "candidate_id": candidate.candidate_id,
        "source": candidate.source,
        "dialect": candidate.dialect,
        "strategy": candidate.strategy,
    }


def _json_object(content: str) -> Mapping[str, Any]:
    stripped = content.strip()
    if stripped.startswith("```json") and stripped.endswith("```"):
        stripped = stripped[len("```json") : -len("```")].strip()
    payload = json.loads(stripped)
    if not isinstance(payload, Mapping):
        raise ValueError("structured Programmer response must decode to an object")
    return payload


_PROGRAMMER_SCHEMA = {
    "type": "object",
    "properties": {
        "request_id": {"type": "string"},
        "candidates": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "candidate_id": {"type": "string"},
                    "source": {"type": "string"},
                    "dialect": {
                        "type": "string",
                    },
                    "strategy": {"type": "string"},
                },
                "required": ["candidate_id", "source", "dialect", "strategy"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["request_id", "candidates"],
    "additionalProperties": False,
}
