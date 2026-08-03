"""Dialect adapters that prepare deterministic ``load_inline`` source inputs."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Tuple

from .interfaces import SourceAdapter
from .models import Candidate, PreparedCandidate


_DEFAULT_CUTE_CUDA_FLAGS = ("--expt-relaxed-constexpr", "-std=c++17")


class RawCudaSourceAdapter:
    dialect = "raw_cuda"

    def __init__(
        self,
        compiler_flags: Iterable[str] = (),
        include_paths: Iterable[str] = (),
        cpp_sources: Iterable[str] = (),
        exported_functions: Iterable[str] = (),
        extra_cflags: Iterable[str] = (),
        extra_ldflags: Iterable[str] = (),
    ) -> None:
        self._compiler_flags = tuple(compiler_flags)
        self._include_paths = tuple(include_paths)
        self._cpp_sources = tuple(cpp_sources)
        self._exported_functions = tuple(exported_functions)
        self._extra_cflags = tuple(extra_cflags)
        self._extra_ldflags = tuple(extra_ldflags)

    def prepare(self, candidate: Candidate) -> PreparedCandidate:
        return PreparedCandidate(
            candidate=candidate,
            compilation_unit=candidate.source,
            compiler_flags=self._compiler_flags,
            include_paths=self._include_paths,
            adapter_metadata={"dialect": self.dialect},
            cpp_sources=self._cpp_sources,
            exported_functions=self._exported_functions,
            extra_cflags=self._extra_cflags,
            extra_ldflags=self._extra_ldflags,
        )


@dataclass(frozen=True)
class CuTeBuildConfiguration:
    """Explicit CUTLASS/CuTe inputs; no installation or GPU is inferred.

    ``gencode_flags`` is caller-supplied because the manuscript says the target GPU
    is detected at runtime, while this CPU-testable slice has no target GPU evidence.
    """

    cutlass_root: Optional[str] = None
    include_paths: Tuple[str, ...] = ()
    cuda_flags: Tuple[str, ...] = (
        "--expt-relaxed-constexpr",
        "-std=c++17",
    )
    gencode_flags: Tuple[str, ...] = ()
    cpp_sources: Tuple[str, ...] = ()
    exported_functions: Tuple[str, ...] = ()
    extra_cflags: Tuple[str, ...] = ()
    extra_ldflags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.cutlass_root is not None and not self.cutlass_root.strip():
            raise ValueError("cutlass_root must be non-empty when configured")
        values = (
            self.include_paths
            + self.cuda_flags
            + self.gencode_flags
            + self.exported_functions
        )
        if any(not value for value in values):
            raise ValueError("CuTe paths, flags, and function names must be non-empty")

    @property
    def resolved_include_paths(self) -> Tuple[str, ...]:
        derived = ()
        if self.cutlass_root:
            root = Path(self.cutlass_root)
            derived = (str(root / "include"), str(root / "tools" / "util" / "include"))
        return _deduplicate(derived + self.include_paths)

    @property
    def resolved_cuda_flags(self) -> Tuple[str, ...]:
        return _deduplicate(self.cuda_flags + self.gencode_flags)


class CuTeSourceAdapter(RawCudaSourceAdapter):
    dialect = "cute"

    def __init__(
        self,
        cutlass_include_paths: Iterable[str] = (),
        compiler_flags: Iterable[str] = (),
        configuration: Optional[CuTeBuildConfiguration] = None,
    ) -> None:
        if configuration is not None and (tuple(cutlass_include_paths) or tuple(compiler_flags)):
            raise ValueError(
                "pass either CuTeBuildConfiguration or legacy include/flag arguments"
            )
        config = configuration or CuTeBuildConfiguration(
            include_paths=tuple(cutlass_include_paths),
            cuda_flags=_DEFAULT_CUTE_CUDA_FLAGS + tuple(compiler_flags),
        )
        self.configuration = config
        super().__init__(
            compiler_flags=config.resolved_cuda_flags,
            include_paths=config.resolved_include_paths,
            cpp_sources=config.cpp_sources,
            exported_functions=config.exported_functions,
            extra_cflags=config.extra_cflags,
            extra_ldflags=config.extra_ldflags,
        )

    def prepare(self, candidate: Candidate) -> PreparedCandidate:
        prepared = super().prepare(candidate)
        return PreparedCandidate(
            candidate=prepared.candidate,
            compilation_unit=prepared.compilation_unit,
            compiler_flags=prepared.compiler_flags,
            include_paths=prepared.include_paths,
            adapter_metadata={
                "dialect": self.dialect,
                "library": "CUTLASS/CuTe",
                "cutlass_root_configured": bool(self.configuration.cutlass_root),
                "target_architecture_configured": bool(self.configuration.gencode_flags),
            },
            cpp_sources=prepared.cpp_sources,
            exported_functions=prepared.exported_functions,
            extra_cflags=prepared.extra_cflags,
            extra_ldflags=prepared.extra_ldflags,
        )


class SourceAdapterRegistry:
    def __init__(self, adapters: Iterable[SourceAdapter] = ()) -> None:
        self._adapters: Dict[str, SourceAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: SourceAdapter) -> None:
        if not adapter.dialect:
            raise ValueError("source adapter dialect must be non-empty")
        if adapter.dialect in self._adapters:
            raise ValueError("source adapter already registered: %s" % adapter.dialect)
        self._adapters[adapter.dialect] = adapter

    def get(self, dialect: str) -> SourceAdapter:
        try:
            return self._adapters[dialect]
        except KeyError as error:
            registered = ", ".join(sorted(self._adapters)) or "none"
            raise ValueError(
                "no source adapter for dialect %r; registered: %s" % (dialect, registered)
            ) from error

    @property
    def dialects(self) -> Tuple[str, ...]:
        return tuple(sorted(self._adapters))

    @property
    def adapters(self) -> Mapping[str, SourceAdapter]:
        return dict(self._adapters)


def _deduplicate(values: Tuple[str, ...]) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(values))
