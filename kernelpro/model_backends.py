"""Backend-neutral model transport, codecs, and truncation recovery."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Callable, Dict, Iterable, Mapping, Protocol, Tuple

from .interfaces import ModelBackend
from .models import (
    ModelAttempt,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelRun,
    ModelStopReason,
    ModelToolCall,
    RecoveryPhase,
)


class BackendCodec(Protocol):
    def encode(self, request: ModelRequest) -> Mapping[str, Any]:
        """Translate the common request to one provider payload."""

    def decode(self, payload: Mapping[str, Any], backend_name: str) -> ModelResponse:
        """Translate one provider response to the common response."""


class TranslatedModelBackend:
    """Bind a pure codec to an injected SDK or HTTP transport callable."""

    def __init__(
        self,
        name: str,
        transport: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        codec: BackendCodec,
    ) -> None:
        if not name:
            raise ValueError("model backend name must be non-empty")
        self.name = name
        self._transport = transport
        self._codec = codec

    def complete(self, request: ModelRequest) -> ModelResponse:
        payload = self._transport(self._codec.encode(request))
        return self._codec.decode(payload, self.name)


class ModelBackendRegistry:
    def __init__(self, backends: Iterable[ModelBackend] = ()) -> None:
        self._backends: Dict[str, ModelBackend] = {}
        for backend in backends:
            self.register(backend)

    def register(self, backend: ModelBackend) -> None:
        if not backend.name:
            raise ValueError("model backend name must be non-empty")
        if backend.name in self._backends:
            raise ValueError("model backend already registered: %s" % backend.name)
        self._backends[backend.name] = backend

    def get(self, name: str) -> ModelBackend:
        try:
            return self._backends[name]
        except KeyError as error:
            available = ", ".join(sorted(self._backends)) or "none"
            raise KeyError("unknown model backend %r; registered: %s" % (name, available)) from error

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(sorted(self._backends))


class OpenAICompatibleChatCodec:
    """Pure Chat-Completions dictionary codec suitable for an injected vLLM client."""

    def __init__(
        self,
        model: str,
        structured_output_mode: str = "openai_json_schema",
    ) -> None:
        if not model:
            raise ValueError("model must be non-empty")
        if structured_output_mode not in (
            "openai_json_schema",
            "vllm_structured_outputs",
        ):
            raise ValueError("unsupported structured_output_mode")
        self._model = model
        self._structured_output_mode = structured_output_mode

    def encode(self, request: ModelRequest) -> Mapping[str, Any]:
        messages = []
        for message in request.messages:
            encoded_message: Dict[str, Any] = {
                "role": message.role,
                "content": message.content,
            }
            if message.tool_call_id:
                encoded_message["tool_call_id"] = message.tool_call_id
            if message.tool_calls:
                encoded_message["tool_calls"] = [
                    {
                        "id": call.call_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(
                                dict(call.arguments), sort_keys=True, separators=(",", ":")
                            ),
                        },
                    }
                    for call in message.tool_calls
                ]
            messages.append(encoded_message)
        payload: Dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": request.max_output_tokens,
        }
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": dict(tool.input_schema),
                    },
                }
                for tool in request.tools
            ]
        if request.response_schema:
            if self._structured_output_mode == "openai_json_schema":
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "kernelpro_response",
                        "strict": True,
                        "schema": dict(request.response_schema),
                    },
                }
            else:
                payload["structured_outputs"] = {
                    "json": dict(request.response_schema)
                }
        return payload

    def decode(self, payload: Mapping[str, Any], backend_name: str) -> ModelResponse:
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI-compatible response requires a non-empty choices list")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise ValueError("OpenAI-compatible choice must be an object")
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise ValueError("OpenAI-compatible choice requires a message object")
        calls = tuple(_openai_tool_call(item) for item in message.get("tool_calls", ()))
        reason = _openai_stop_reason(choice.get("finish_reason"), bool(calls))
        parsed = message.get("parsed")
        if parsed is not None and not isinstance(parsed, Mapping):
            raise ValueError("OpenAI-compatible parsed output must be an object")
        usage = payload.get("usage")
        return ModelResponse(
            content=str(message.get("content") or ""),
            stop_reason=reason,
            backend_name=backend_name,
            model_name=str(payload.get("model") or self._model),
            structured_output=None if parsed is None else dict(parsed),
            tool_calls=calls,
            usage=_integer_mapping(usage),
        )


class BedrockClaudeMessagesCodec:
    """Pure Anthropic Messages-on-Bedrock dictionary codec."""

    def __init__(self, anthropic_version: str = "bedrock-2023-05-31") -> None:
        if not anthropic_version:
            raise ValueError("anthropic_version must be non-empty")
        self._anthropic_version = anthropic_version

    def encode(self, request: ModelRequest) -> Mapping[str, Any]:
        if request.tools and request.response_schema:
            raise ValueError(
                "Bedrock codec requires tool-use turns and the final structured-output "
                "turn to be separate requests"
            )
        system = "\n\n".join(
            message.content for message in request.messages if message.role == "system"
        )
        messages = []
        for message in request.messages:
            if message.role == "system":
                continue
            role = "user" if message.role == "tool" else message.role
            blocks = []
            if message.role == "tool":
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id,
                        "content": message.content,
                    }
                )
            else:
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": call.call_id,
                        "name": call.name,
                        "input": dict(call.arguments),
                    }
                    for call in message.tool_calls
                )
            messages.append({"role": role, "content": blocks})
        payload: Dict[str, Any] = {
            "anthropic_version": self._anthropic_version,
            "max_tokens": request.max_output_tokens,
            "messages": messages,
        }
        if system:
            payload["system"] = system
        if request.tools:
            payload["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": dict(tool.input_schema),
                }
                for tool in request.tools
            ]
        elif request.response_schema:
            payload["tools"] = [
                {
                    "name": _BEDROCK_STRUCTURED_TOOL,
                    "description": "Return the final response using the required schema.",
                    "input_schema": dict(request.response_schema),
                }
            ]
            payload["tool_choice"] = {
                "type": "tool",
                "name": _BEDROCK_STRUCTURED_TOOL,
            }
        return payload

    def decode(self, payload: Mapping[str, Any], backend_name: str) -> ModelResponse:
        content = payload.get("content")
        if not isinstance(content, list):
            raise ValueError("Bedrock Claude response requires a content list")
        text_blocks = []
        calls = []
        structured_output = None
        for block in content:
            if not isinstance(block, Mapping):
                raise ValueError("Bedrock Claude content blocks must be objects")
            block_type = block.get("type")
            if block_type == "text":
                text_blocks.append(str(block.get("text") or ""))
            elif block_type == "tool_use":
                arguments = block.get("input")
                if not isinstance(arguments, Mapping):
                    raise ValueError("Bedrock tool_use input must be an object")
                if block.get("name") == _BEDROCK_STRUCTURED_TOOL:
                    structured_output = dict(arguments)
                else:
                    calls.append(
                        ModelToolCall(
                            call_id=str(block.get("id") or ""),
                            name=str(block.get("name") or ""),
                            arguments=dict(arguments),
                        )
                    )
        stop_reason = _bedrock_stop_reason(
            payload.get("stop_reason"), bool(calls), structured_output is not None
        )
        return ModelResponse(
            content="".join(text_blocks),
            stop_reason=stop_reason,
            backend_name=backend_name,
            model_name=str(payload.get("model") or ""),
            structured_output=structured_output,
            tool_calls=tuple(calls),
            usage=_integer_mapping(payload.get("usage")),
        )


class TruncatedModelOutputError(RuntimeError):
    def __init__(self, attempts: Tuple[ModelAttempt, ...]) -> None:
        self.attempts = attempts
        super().__init__("model output remained truncated after two-phase recovery")


class TwoPhaseLongOutputRecovery:
    """Apply the manuscript's double-budget then concise-restart policy exactly."""

    concise_restart_directive = (
        "The prior response was truncated. Restart from the beginning and return the "
        "complete structured response concisely; do not continue the truncated suffix."
    )

    def __init__(self, backend: ModelBackend) -> None:
        self._backend = backend

    def run(self, request: ModelRequest) -> ModelRun:
        attempts = []
        response = self._backend.complete(request)
        attempts.append(ModelAttempt(RecoveryPhase.INITIAL, request, response))
        if response.stop_reason is not ModelStopReason.MAX_TOKENS:
            return ModelRun(response, tuple(attempts))

        expanded = replace(request, max_output_tokens=request.max_output_tokens * 2)
        response = self._backend.complete(expanded)
        attempts.append(ModelAttempt(RecoveryPhase.EXPANDED_BUDGET, expanded, response))
        if response.stop_reason is not ModelStopReason.MAX_TOKENS:
            return ModelRun(response, tuple(attempts))

        concise = replace(
            expanded,
            messages=expanded.messages
            + (ModelMessage("user", self.concise_restart_directive),),
        )
        response = self._backend.complete(concise)
        attempts.append(ModelAttempt(RecoveryPhase.CONCISE_RESTART, concise, response))
        if response.stop_reason is ModelStopReason.MAX_TOKENS:
            raise TruncatedModelOutputError(tuple(attempts))
        return ModelRun(response, tuple(attempts))


def _openai_tool_call(payload: Any) -> ModelToolCall:
    if not isinstance(payload, Mapping):
        raise ValueError("OpenAI-compatible tool calls must be objects")
    function = payload.get("function")
    if not isinstance(function, Mapping):
        raise ValueError("OpenAI-compatible tool call requires a function object")
    arguments = function.get("arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise ValueError("tool-call arguments must decode to an object")
    return ModelToolCall(
        call_id=str(payload.get("id") or ""),
        name=str(function.get("name") or ""),
        arguments=dict(arguments),
    )


def _openai_stop_reason(value: Any, has_calls: bool) -> ModelStopReason:
    if has_calls or value == "tool_calls":
        return ModelStopReason.TOOL_USE
    if value == "length":
        return ModelStopReason.MAX_TOKENS
    if value in ("stop", None):
        return ModelStopReason.COMPLETE
    return ModelStopReason.ERROR


def _bedrock_stop_reason(
    value: Any,
    has_calls: bool,
    has_structured_output: bool,
) -> ModelStopReason:
    if has_structured_output and not has_calls:
        return ModelStopReason.COMPLETE
    if has_calls or value == "tool_use":
        return ModelStopReason.TOOL_USE
    if value == "max_tokens":
        return ModelStopReason.MAX_TOKENS
    if value in ("end_turn", "stop_sequence", None):
        return ModelStopReason.COMPLETE
    return ModelStopReason.ERROR


def _integer_mapping(value: Any) -> Mapping[str, int]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(key): integer
        for key, integer in value.items()
        if isinstance(integer, int) and not isinstance(integer, bool)
    }


_BEDROCK_STRUCTURED_TOOL = "kernelpro_structured_response"
