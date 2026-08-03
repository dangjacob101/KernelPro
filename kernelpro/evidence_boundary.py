"""Integrity checks separating manuscript imports from local GPU measurements."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple


class ClaimBoundaryError(ValueError):
    """Raised when imported evidence could be mistaken for a local measurement."""


@dataclass(frozen=True)
class ClaimBoundaryAudit:
    artifact_count: int
    reported_result_count: int
    locally_measured_value_count: int
    checked_files: Tuple[str, ...]


STANDALONE_RESULT_FILES: Tuple[str, ...] = (
    "full_benchmark_result.json",
    "micro_profiling_ablation.json",
    "tool_attribution_external_validity.json",
    "search_strategy_ablation.json",
    "tool_invocation_ablation.json",
    "search_memory_ablation.json",
)

CASE_STUDY_RESULT_FILES: Tuple[str, ...] = (
    "case_studies/kernelbench_l2_task41.json",
    "case_studies/kernelbench_l3_task46.json",
    "case_studies/veomni_dw1.json",
    "case_studies/veomni_workload_search.json",
    "case_studies/energy_extension.json",
)

ALLOWED_IMPORTED_EVIDENCE_KINDS = {
    "manuscript_reported",
    "manuscript_reported_with_local_derived_audit",
    "manuscript_prose_vs_static_listing_audit",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ClaimBoundaryError(message)


def _locally_measured_values(value: Any, path: str = "$") -> Tuple[str, ...]:
    found = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            if key == "locally_measured":
                _require(isinstance(child, list), f"{child_path} must be a list")
                if child:
                    found.append(child_path)
            found.extend(_locally_measured_values(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_locally_measured_values(child, f"{path}[{index}]"))
    return tuple(found)


def validate_claim_boundary_documents(
    standalone: Mapping[str, Mapping[str, Any]],
    experiments: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> ClaimBoundaryAudit:
    """Validate machine-readable provenance without relying on prose interpretation."""

    _require(
        set(standalone) == set(STANDALONE_RESULT_FILES) | set(CASE_STUDY_RESULT_FILES),
        "standalone result artifact set changed without updating the boundary audit",
    )
    locally_measured_paths = []
    for filename, document in standalone.items():
        _require(
            document.get("evidence_kind") in ALLOWED_IMPORTED_EVIDENCE_KINDS,
            f"{filename} is not labeled as manuscript-reported evidence",
        )
        _require(
            document.get("provenance", {}).get("source") == "paper/ifco_arr.tex"
            or any(
                isinstance(section, Mapping)
                and section.get("provenance", {}).get("source") == "paper/ifco_arr.tex"
                for section in document.values()
            ),
            f"{filename} lacks manuscript provenance",
        )
        boundary = document.get("verification_boundary")
        _require(isinstance(boundary, Mapping), f"{filename} lacks a verification boundary")
        _require(
            boundary.get("locally_measured") == [],
            f"{filename} claims locally measured values",
        )
        _require(
            bool(boundary.get("manuscript_reported")),
            f"{filename} does not enumerate manuscript-reported fields",
        )
        locally_measured_paths.extend(
            f"{filename}:{path}" for path in _locally_measured_values(document)
        )

    _require(
        experiments.get("evidence_kind") == "manuscript_reported",
        "experiments.json is not labeled manuscript-reported",
    )
    reported_results = experiments.get("reported_results", [])
    _require(bool(reported_results), "experiments.json has no reported results")
    for result in reported_results:
        _require(
            result.get("evidence_kind") == "manuscript_reported",
            f"{result.get('result_id')} is not labeled manuscript-reported",
        )
        _require(
            result.get("provenance", {}).get("source") == "paper/ifco_arr.tex",
            f"{result.get('result_id')} lacks manuscript provenance",
        )

    _require(
        protocol.get("evidence_kind") == "manuscript_derived_protocol",
        "protocol.json is not labeled manuscript-derived",
    )
    _require(not locally_measured_paths, f"non-empty local measurement fields: {locally_measured_paths}")
    return ClaimBoundaryAudit(
        artifact_count=len(standalone),
        reported_result_count=len(reported_results),
        locally_measured_value_count=0,
        checked_files=tuple(sorted(standalone)),
    )


def audit_kernelbench_claim_boundary(
    evidence_root: Path,
    report_path: Path,
    verification_path: Path,
) -> ClaimBoundaryAudit:
    """Load all durable records and enforce machine-readable and prose boundaries."""

    standalone = {}
    for filename in STANDALONE_RESULT_FILES:
        with (evidence_root / filename).open("r", encoding="utf-8") as handle:
            standalone[filename] = json.load(handle)
    for relative_name in CASE_STUDY_RESULT_FILES:
        with (evidence_root.parent / relative_name).open("r", encoding="utf-8") as handle:
            standalone[relative_name] = json.load(handle)
    with (evidence_root / "experiments.json").open("r", encoding="utf-8") as handle:
        experiments = json.load(handle)
    with (evidence_root / "protocol.json").open("r", encoding="utf-8") as handle:
        protocol = json.load(handle)

    audit = validate_claim_boundary_documents(standalone, experiments, protocol)
    report = report_path.read_text(encoding="utf-8")
    verification = verification_path.read_text(encoding="utf-8")
    normalized_report = " ".join(report.split())
    normalized_verification = " ".join(verification.split())
    required_report_markers: Sequence[str] = (
        "**Evidence boundary:** Every speedup, coverage value, profiler result, and statistical result in this report is imported from `paper/ifco_arr.tex` unless explicitly labeled as locally derived arithmetic. **Local GPU outputs: none.**",
        "does **not** reproduce the reported GPU measurements",
        "These are transcribed results, not local measurements",
    )
    for marker in required_report_markers:
        _require(marker in normalized_report, f"KernelBench report lost boundary marker: {marker}")
    required_verification_markers: Sequence[str] = (
        "No KernelBench task or reported experiment was run.",
        "The implementation does not treat any manuscript-reported speedup, energy, coverage, or statistical result as a local measurement.",
    )
    for marker in required_verification_markers:
        _require(marker in normalized_verification, f"verification log lost boundary marker: {marker}")
    return audit
