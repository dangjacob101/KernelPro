"""Closed-loop control plane for classification, search, and profiling."""

from typing import List, Optional, Set

from .interfaces import (
    CandidateBuilder,
    CandidateValidator,
    DeviceEnergyMeter,
    ProfilerAgent,
    ProgrammerAgent,
    ReferenceClassifier,
    SearchPolicy,
)
from .models import (
    BuildRequest,
    CandidateEvaluation,
    KernelProblem,
    OptimizationConfig,
    OptimizationResult,
    ProfilerRequest,
    ProgrammerRequest,
    ValidationResult,
    ValidationStatus,
    EnergyMode,
    EnergyProfileStatus,
    EnergyMeasurementRequest,
)
from .sources import SourceAdapterRegistry


class OptimizationAgent:
    def __init__(
        self,
        classifier: ReferenceClassifier,
        programmer: ProgrammerAgent,
        builder: CandidateBuilder,
        validator: CandidateValidator,
        profiler: ProfilerAgent,
        search: SearchPolicy,
        sources: SourceAdapterRegistry,
        energy_meter: Optional[DeviceEnergyMeter] = None,
    ) -> None:
        self._classifier = classifier
        self._programmer = programmer
        self._builder = builder
        self._validator = validator
        self._profiler = profiler
        self._search = search
        self._sources = sources
        self._energy_meter = energy_meter

    def run(self, problem: KernelProblem, config: OptimizationConfig) -> OptimizationResult:
        reference = self._classifier.classify(problem)
        self._search.reset(reference, config.energy)
        evaluations: List[CandidateEvaluation] = []
        candidate_ids: Set[str] = set()

        for iteration in range(config.iterations):
            decision = self._search.select()
            candidate_count = config.candidates_per_iteration
            if decision.candidate_limit is not None:
                candidate_count = min(candidate_count, decision.candidate_limit)
            if candidate_count <= 0:
                raise ValueError("search decision did not permit candidate generation")
            request = ProgrammerRequest(
                problem=problem,
                reference_analysis=reference,
                mode=decision.mode,
                candidate_count=candidate_count,
                parent=decision.parent,
                feedback=decision.feedback,
                profile_analysis=decision.profile_analysis,
                failure=decision.failure,
                search_memory=decision.search_memory,
                iteration=iteration,
                energy=config.energy,
            )
            programmer_output = self._programmer.generate(request)
            candidates = programmer_output.candidates
            if len(candidates) > candidate_count:
                raise ValueError("programmer exceeded candidate_count")

            for candidate in candidates:
                if not candidate.candidate_id:
                    raise ValueError("candidate_id must be non-empty")
                if candidate.candidate_id in candidate_ids:
                    raise ValueError("duplicate candidate_id: %s" % candidate.candidate_id)
                candidate_ids.add(candidate.candidate_id)

                adapter = self._sources.get(candidate.dialect)
                prepared = adapter.prepare(candidate)
                build = self._builder.build(BuildRequest(problem=problem, candidate=prepared))
                if build.succeeded:
                    artifact = build.artifact
                    if artifact is None:
                        raise AssertionError("successful build invariant lost its artifact")
                    validation = self._validator.validate(prepared, artifact, problem)
                else:
                    validation = ValidationResult(
                        status=ValidationStatus.COMPILE_ERROR,
                        message=build.message or "candidate build failed",
                        evidence={
                            "build_status": build.status.value,
                            "build_evidence": dict(build.evidence),
                        },
                    )

                if validation.valid:
                    profiler_output = self._profiler.profile(
                        ProfilerRequest(
                            problem=problem,
                            reference_analysis=reference,
                            candidate=prepared,
                            build_artifact=artifact,
                            validation=validation,
                            energy=config.energy,
                        )
                    )
                    evaluation = CandidateEvaluation(
                        candidate=candidate,
                        prepared=prepared,
                        build=build,
                        validation=validation,
                        profile=profiler_output.profile,
                        guidance=profiler_output.guidance,
                        analysis=profiler_output.analysis,
                        iteration=iteration,
                        energy_profile=profiler_output.energy_profile,
                    )
                else:
                    evaluation = CandidateEvaluation(
                        candidate=candidate,
                        prepared=prepared,
                        build=build,
                        validation=validation,
                        iteration=iteration,
                    )

                evaluations.append(evaluation)
                self._search.observe(evaluation)

        valid = [item for item in evaluations if item.validation.valid]
        best = min(
            valid,
            key=lambda item: (
                item.validation.runtime_ns,
                _energy_tie_cost(item, config.energy.mode),
                item.candidate.candidate_id,
            ),
        ) if valid else None
        energy_measurement = None
        if (
            best is not None
            and config.energy.switches.record_measurement
            and self._energy_meter is not None
        ):
            artifact = best.build.artifact
            if artifact is None:
                raise AssertionError("best valid evaluation lost its build artifact")
            energy_measurement = self._energy_meter.measure(
                EnergyMeasurementRequest(
                    problem=problem,
                    candidate=best.prepared,
                    build_artifact=artifact,
                    validation=best.validation,
                )
            )
        return OptimizationResult(
            reference_analysis=reference,
            evaluations=tuple(evaluations),
            best=best,
            energy=config.energy,
            energy_measurement=energy_measurement,
        )


def _energy_tie_cost(evaluation: CandidateEvaluation, mode: EnergyMode) -> float:
    if mode is not EnergyMode.AWARE:
        return 0.0
    profile = evaluation.energy_profile
    if profile is None or profile.status is not EnergyProfileStatus.AVAILABLE:
        return float("inf")
    return profile.proxy_cost_pj
