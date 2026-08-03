"""Source-language normalization and generated-source extraction."""

import re
from typing import Dict, Iterable, Tuple

from .interfaces import GeneratedSourceAdapter, InputLanguageAdapter
from .models import KernelProblem, NormalizedKernelProblem, SourceLanguage


_UNIFIED_INTERFACE = "class Model(nn.Module) + get_inputs() + get_init_inputs()"


class PyTorchInputAdapter:
    dialects = ("python", "pytorch", "torch")

    def normalize(self, problem: KernelProblem) -> NormalizedKernelProblem:
        return _normalized(problem, SourceLanguage.PYTORCH, _UNIFIED_INTERFACE)


class TritonInputAdapter:
    dialects = ("triton", "triton_jit")

    def normalize(self, problem: KernelProblem) -> NormalizedKernelProblem:
        return _normalized(problem, SourceLanguage.TRITON, _UNIFIED_INTERFACE)


class CudaInputAdapter:
    dialects = ("cuda", "raw_cuda", "cute", "cuda_cpp")

    def normalize(self, problem: KernelProblem) -> NormalizedKernelProblem:
        return _normalized(
            problem,
            SourceLanguage.CUDA,
            "existing CUDA/CuTe source plus its callable reference contract",
        )


class InputLanguageAdapterRegistry:
    def __init__(self, adapters: Iterable[InputLanguageAdapter] = ()) -> None:
        self._by_dialect: Dict[str, InputLanguageAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    @classmethod
    def defaults(cls) -> "InputLanguageAdapterRegistry":
        return cls((PyTorchInputAdapter(), TritonInputAdapter(), CudaInputAdapter()))

    def register(self, adapter: InputLanguageAdapter) -> None:
        if not adapter.dialects:
            raise ValueError("input-language adapter requires at least one dialect")
        for dialect in adapter.dialects:
            key = dialect.strip().lower()
            if not key:
                raise ValueError("input-language dialects must be non-empty")
            if key in self._by_dialect:
                raise ValueError("input-language dialect already registered: %s" % key)
            self._by_dialect[key] = adapter

    def normalize(self, problem: KernelProblem) -> NormalizedKernelProblem:
        key = problem.reference_dialect.strip().lower()
        try:
            adapter = self._by_dialect[key]
        except KeyError as error:
            available = ", ".join(sorted(self._by_dialect)) or "none"
            raise ValueError(
                "no input-language adapter for %r; registered: %s" % (key, available)
            ) from error
        return adapter.normalize(problem)

    @property
    def dialects(self) -> Tuple[str, ...]:
        return tuple(sorted(self._by_dialect))


class FencedGeneratedSourceAdapter:
    def __init__(
        self,
        dialect: str,
        fence_aliases: Iterable[str],
        dialect_aliases: Iterable[str] = (),
    ) -> None:
        if not dialect:
            raise ValueError("generated-source dialect must be non-empty")
        self.dialect = dialect
        self.aliases = tuple(alias.lower() for alias in dialect_aliases)
        self._fence_aliases = tuple(alias.lower() for alias in fence_aliases)
        if not self._fence_aliases:
            raise ValueError("generated-source adapter requires fence aliases")

    def extract(self, source: str) -> str:
        stripped = source.strip()
        if not stripped:
            raise ValueError("generated candidate source must be non-empty")
        blocks = tuple(
            (match.group("language").strip().lower(), match.group("body").strip())
            for match in _FENCE.finditer(stripped)
        )
        if not blocks:
            return stripped
        matching = tuple(body for language, body in blocks if language in self._fence_aliases)
        if len(matching) == 1:
            return matching[0]
        if len(matching) > 1:
            raise ValueError("generated response contains multiple matching source blocks")
        if len(blocks) == 1:
            return blocks[0][1]
        raise ValueError("generated response has multiple code blocks but none match %s" % self.dialect)


class GeneratedSourceAdapterRegistry:
    def __init__(self, adapters: Iterable[GeneratedSourceAdapter] = ()) -> None:
        self._by_name: Dict[str, GeneratedSourceAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    @classmethod
    def defaults(cls) -> "GeneratedSourceAdapterRegistry":
        return cls(
            (
                FencedGeneratedSourceAdapter(
                    "raw_cuda",
                    ("cuda", "cu", "cpp", "c++", "raw_cuda"),
                    ("cuda", "cuda_cpp"),
                ),
                FencedGeneratedSourceAdapter(
                    "cute",
                    ("cuda", "cu", "cpp", "c++", "cute", "cutlass"),
                    ("cutlass", "raw_cute"),
                ),
            )
        )

    def register(self, adapter: GeneratedSourceAdapter) -> None:
        names = (adapter.dialect,) + tuple(adapter.aliases)
        for name in names:
            key = name.strip().lower()
            existing = self._by_name.get(key)
            if existing is not None and existing is not adapter:
                raise ValueError("generated-source name already registered: %s" % key)
            self._by_name[key] = adapter

    def resolve(self, dialect: str) -> GeneratedSourceAdapter:
        key = dialect.strip().lower()
        try:
            return self._by_name[key]
        except KeyError as error:
            raise ValueError("no generated-source adapter for dialect %r" % dialect) from error

    @property
    def dialects(self) -> Tuple[str, ...]:
        return tuple(
            sorted({adapter.dialect for adapter in self._by_name.values()})
        )


def _normalized(
    problem: KernelProblem,
    language: SourceLanguage,
    interface_contract: str,
) -> NormalizedKernelProblem:
    if not problem.reference_source.strip():
        raise ValueError("reference source must be non-empty")
    metadata = dict(problem.metadata)
    metadata.update(
        {
            "original_dialect": problem.reference_dialect,
            "normalization": "source_preserving_prompt_envelope",
        }
    )
    return NormalizedKernelProblem(
        problem_id=problem.problem_id,
        source_language=language,
        source=problem.reference_source,
        description=problem.description,
        interface_contract=interface_contract,
        metadata=metadata,
    )


_FENCE = re.compile(
    r"```(?P<language>[^\n`]*)\n(?P<body>.*?)```",
    flags=re.DOTALL,
)
