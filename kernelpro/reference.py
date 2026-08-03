"""CPU-only roofline classification for one-time reference analysis."""

from dataclasses import dataclass
from typing import Mapping, Tuple

from .models import BottleneckType, KernelProblem, ReferenceAnalysis


@dataclass(frozen=True)
class RooflineSpecification:
    floating_point_operations: float
    bytes_accessed: float
    peak_operations_per_second: float
    peak_bytes_per_second: float
    operations: Tuple[str, ...] = ()
    baseline_runtime_ns: int = 0

    def __post_init__(self) -> None:
        values = (
            self.floating_point_operations,
            self.bytes_accessed,
            self.peak_operations_per_second,
            self.peak_bytes_per_second,
        )
        if any(value <= 0 for value in values):
            raise ValueError("roofline inputs must all be positive")
        if self.baseline_runtime_ns < 0:
            raise ValueError("baseline_runtime_ns cannot be negative")


class RooflineReferenceClassifier:
    """Classify from arithmetic intensity relative to the hardware ridge point.

    The manuscript does not document a mixed-band tolerance.  It is therefore an
    explicit policy parameter rather than a hidden claimed threshold.
    """

    def __init__(
        self,
        specifications: Mapping[str, RooflineSpecification],
        mixed_band_fraction: float = 0.10,
    ) -> None:
        if mixed_band_fraction < 0 or mixed_band_fraction >= 1:
            raise ValueError("mixed_band_fraction must be in [0, 1)")
        self._specifications = dict(specifications)
        self._mixed_band_fraction = mixed_band_fraction

    def classify(self, problem: KernelProblem) -> ReferenceAnalysis:
        try:
            specification = self._specifications[problem.problem_id]
        except KeyError as error:
            raise ValueError(
                "no roofline specification for problem %r" % problem.problem_id
            ) from error

        arithmetic_intensity = (
            specification.floating_point_operations / specification.bytes_accessed
        )
        ridge_point = (
            specification.peak_operations_per_second
            / specification.peak_bytes_per_second
        )
        ci_ridge_ratio = arithmetic_intensity / ridge_point
        lower = 1.0 - self._mixed_band_fraction
        upper = 1.0 + self._mixed_band_fraction
        if ci_ridge_ratio < lower:
            bottleneck = BottleneckType.MEMORY_BOUND
        elif ci_ridge_ratio > upper:
            bottleneck = BottleneckType.COMPUTE_BOUND
        else:
            bottleneck = BottleneckType.MIXED

        return ReferenceAnalysis(
            bottleneck=bottleneck,
            operations=specification.operations,
            rationale=(
                "Arithmetic intensity %.6g ops/byte divided by ridge point %.6g "
                "ops/byte gives CI/ridge %.6g; mixed band is [%.6g, %.6g]."
                % (arithmetic_intensity, ridge_point, ci_ridge_ratio, lower, upper)
            ),
            evidence={
                "arithmetic_intensity_ops_per_byte": arithmetic_intensity,
                "ridge_point_ops_per_byte": ridge_point,
                "ci_ridge_ratio": ci_ridge_ratio,
                "mixed_band_fraction_policy": self._mixed_band_fraction,
                "evidence_kind": "declared_roofline_inputs",
            },
            baseline_runtime_ns=(
                specification.baseline_runtime_ns
                if specification.baseline_runtime_ns > 0
                else None
            ),
        )
