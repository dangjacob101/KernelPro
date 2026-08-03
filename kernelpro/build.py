"""Deterministic planning and injectable execution for ``load_inline`` builds."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Optional

from .interfaces import BuildPlanner
from .models import (
    BuildArtifact,
    BuildRequest,
    BuildResult,
    BuildStatus,
    LoadInlinePlan,
)


ArtifactResolver = Callable[[Any, LoadInlinePlan], BuildArtifact]


class LoadInlineBuildPlanner:
    """Create stable kwargs compatible with PyTorch's ``load_inline`` boundary.

    Planning imports no GPU package and performs no compilation. Callers may pass a
    build root when they want each content-addressed module to use an explicit,
    inspectable directory.
    """

    def __init__(
        self,
        module_prefix: str = "kernelpro",
        build_root: Optional[str] = None,
        verbose: bool = False,
    ) -> None:
        cleaned_prefix = _identifier(module_prefix)
        if not cleaned_prefix:
            raise ValueError("module_prefix must contain an identifier character")
        self._module_prefix = cleaned_prefix
        self._build_root = build_root
        self._verbose = verbose

    def plan(self, request: BuildRequest) -> LoadInlinePlan:
        prepared = request.candidate
        identity = {
            "problem_id": request.problem.problem_id,
            "candidate_id": prepared.candidate.candidate_id,
            "dialect": prepared.candidate.dialect,
            "cuda_sources": [prepared.compilation_unit],
            "cpp_sources": list(prepared.cpp_sources),
            "functions": list(prepared.exported_functions),
            "extra_cflags": list(prepared.extra_cflags),
            "extra_cuda_cflags": list(prepared.compiler_flags),
            "extra_ldflags": list(prepared.extra_ldflags),
            "extra_include_paths": list(prepared.include_paths),
        }
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        candidate_part = _identifier(prepared.candidate.candidate_id)[:40] or "candidate"
        name = "%s_%s_%s" % (self._module_prefix, candidate_part, digest)
        build_directory = None
        if self._build_root is not None:
            build_directory = str(Path(self._build_root) / name)
        return LoadInlinePlan(
            name=name,
            cpp_sources=prepared.cpp_sources,
            cuda_sources=(prepared.compilation_unit,),
            functions=prepared.exported_functions,
            extra_cflags=prepared.extra_cflags,
            extra_cuda_cflags=prepared.compiler_flags,
            extra_ldflags=prepared.extra_ldflags,
            extra_include_paths=prepared.include_paths,
            build_directory=build_directory,
            verbose=self._verbose,
        )


class LoadInlineBuildBackend:
    """Invoke an injected ``load_inline`` callable and resolve its binary artifact."""

    def __init__(
        self,
        planner: BuildPlanner,
        load_inline: Callable[..., Any],
        artifact_resolver: Optional[ArtifactResolver] = None,
    ) -> None:
        self._planner = planner
        self._load_inline = load_inline
        self._artifact_resolver = artifact_resolver or module_file_artifact

    def build(self, request: BuildRequest) -> BuildResult:
        plan = self._planner.plan(request)
        try:
            if plan.build_directory is not None:
                Path(plan.build_directory).mkdir(parents=True, exist_ok=True)
            module = self._load_inline(**plan.as_kwargs())
            artifact = self._artifact_resolver(module, plan)
        except Exception as error:
            return BuildResult(
                status=BuildStatus.FAILED,
                plan=plan,
                message="%s: %s" % (type(error).__name__, error),
                evidence={
                    "backend": "torch.utils.cpp_extension.load_inline",
                    "exception_type": type(error).__name__,
                },
            )
        return BuildResult(
            status=BuildStatus.SUCCEEDED,
            plan=plan,
            artifact=artifact,
            evidence={"backend": "torch.utils.cpp_extension.load_inline"},
        )


def module_file_artifact(module: Any, plan: LoadInlinePlan) -> BuildArtifact:
    """Resolve the extension path reported by the returned Python module.

    This intentionally does not infer cubins or kernel symbols. A GPU-aware build
    integration can add those through a custom resolver after observing real files.
    """

    shared_library_path = getattr(module, "__file__", None)
    if not isinstance(shared_library_path, str) or not shared_library_path:
        raise ValueError("load_inline result did not expose a non-empty module __file__")
    build_directory = plan.build_directory or str(Path(shared_library_path).parent)
    return BuildArtifact(
        module_name=plan.name,
        shared_library_path=shared_library_path,
        build_directory=build_directory,
        metadata={"resolver": "module.__file__"},
    )


def _identifier(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value)
    if cleaned and cleaned[0].isdigit():
        return "k_" + cleaned
    return cleaned
