"""Deterministic Stage-2 profiling pipeline."""

from typing import Dict, Iterable, List, Set, Tuple

from .interfaces import GuidanceEngine, ProfileCollector
from .energy import compute_energy_profile
from .models import (
    ExpertGuidance,
    ProfileAnalysis,
    ProfileFragment,
    ProfileResult,
    ProfilerOutput,
    ProfilerRequest,
    Severity,
)


class MetricCollisionError(ValueError):
    """Raised when two profiler sources claim the same un-namespaced metric."""


class DeterministicProfilerPipeline:
    """Collect profiler sources and construct semantic analysis in a fixed order.

    Collector registration order is intentionally ignored. Sources are ordered by
    ``(collector.order, collector.name)``. Metric names are sorted within each source,
    artifact paths are sorted and de-duplicated, and collisions fail rather than being
    resolved by last-writer-wins behavior.
    """

    _severity_rank = {
        Severity.CRITICAL: 0,
        Severity.HIGH: 1,
        Severity.MEDIUM: 2,
        Severity.LOW: 3,
    }

    def __init__(
        self,
        collectors: Iterable[ProfileCollector],
        guidance: GuidanceEngine,
    ) -> None:
        collectors_by_name: Dict[str, ProfileCollector] = {}
        for collector in collectors:
            if not collector.name:
                raise ValueError("profile collector name must be non-empty")
            if collector.name in collectors_by_name:
                raise ValueError("profile collector already registered: %s" % collector.name)
            if not isinstance(collector.order, int):
                raise ValueError("profile collector order must be an integer")
            collectors_by_name[collector.name] = collector
        if not collectors_by_name:
            raise ValueError("deterministic profiler requires at least one collector")
        self._collectors = tuple(
            sorted(collectors_by_name.values(), key=lambda item: (item.order, item.name))
        )
        self._guidance = guidance

    @property
    def source_order(self) -> Tuple[str, ...]:
        return tuple(collector.name for collector in self._collectors)

    def profile(self, request: ProfilerRequest) -> ProfilerOutput:
        fragments: List[ProfileFragment] = []
        metrics: Dict[str, float] = {}
        metric_provenance: Dict[str, str] = {}
        artifacts: List[str] = []
        seen_artifacts: Set[str] = set()

        for collector in self._collectors:
            fragment = collector.collect(request)
            if fragment.source_name != collector.name:
                raise ValueError(
                    "collector %r returned fragment for %r"
                    % (collector.name, fragment.source_name)
                )
            fragments.append(fragment)
            for metric_name in sorted(fragment.metrics):
                if metric_name in metrics:
                    raise MetricCollisionError(
                        "metric %r provided by both %r and %r"
                        % (
                            metric_name,
                            metric_provenance[metric_name],
                            fragment.source_name,
                        )
                    )
                metrics[metric_name] = float(fragment.metrics[metric_name])
                metric_provenance[metric_name] = fragment.source_name
            for artifact in sorted(fragment.artifacts):
                if artifact not in seen_artifacts:
                    artifacts.append(artifact)
                    seen_artifacts.add(artifact)

        source_order = tuple(fragment.source_name for fragment in fragments)
        profile = ProfileResult(
            profiler_name="deterministic[%s]" % ",".join(source_order),
            metrics=metrics,
            artifacts=tuple(artifacts),
            sources=source_order,
            metadata={
                "metric_provenance": metric_provenance,
                "fragment_metadata": tuple(
                    (fragment.source_name, dict(fragment.metadata)) for fragment in fragments
                ),
            },
        )
        guidance = self._guidance.advise(
            request.reference_analysis,
            request.candidate,
            profile,
            request.energy,
        )
        energy_profile = compute_energy_profile(profile, request.energy)
        analysis = self._analyze(guidance, source_order)
        return ProfilerOutput(
            profile=profile,
            guidance=guidance,
            analysis=analysis,
            fragments=tuple(fragments),
            energy_profile=energy_profile,
        )

    def _analyze(
        self,
        guidance: ExpertGuidance,
        source_order: Tuple[str, ...],
    ) -> ProfileAnalysis:
        findings = guidance.findings
        severity = min(
            (finding.severity for finding in findings),
            key=lambda item: self._severity_rank[item],
        ) if findings else None

        recommendations = []
        seen_recommendations = set()
        for finding in findings:
            for recommendation in finding.recommendations:
                if recommendation not in seen_recommendations:
                    recommendations.append(recommendation)
                    seen_recommendations.add(recommendation)

        if findings:
            summary = "%d deterministic profiling finding(s) for a %s reference." % (
                len(findings),
                guidance.bottleneck.value,
            )
        else:
            summary = "No registered profiling heuristic triggered for the available metrics."

        return ProfileAnalysis(
            bottleneck=guidance.bottleneck,
            severity=severity,
            summary=summary,
            recommendations=tuple(recommendations),
            finding_order=tuple(finding.tool_name for finding in findings),
            source_order=source_order,
        )
