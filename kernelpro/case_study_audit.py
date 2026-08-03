"""Static manuscript/listing consistency checks for advanced case studies."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Tuple


class CaseStudyAuditError(ValueError):
    """Raised when a case-study evidence record drifts from the supplied listing."""


@dataclass(frozen=True)
class Task41StaticFacts:
    separate_fp32_to_bf16_kernel_defined: bool
    fp32_forward_calls_separate_cast: bool
    cutlass_uses_bf16_a_and_b: bool
    cutlass_accumulates_fp32: bool
    custom_gelu_relu_epilogue_present: bool
    batchnorm_eval_formula_folded: bool
    batchnorm_fold_is_lazy_not_init: bool
    batchnorm_training_mode_guard_present: bool
    activation_uses_tanh_gelu_approximation: bool
    default_threadblock_tile_128_128_32_present: bool
    big_threadblock_tile_128_256_32_present: bool
    stated_task_dimensions_select_big_path: bool
    claimed_warp_tile_64_128_64_present: bool
    cutlass_call_receives_pytorch_stream: bool
    cutlass_include_paths_are_placeholders: bool
    output_is_fp32: bool


@dataclass(frozen=True)
class Task46StaticFacts:
    first_gemm_tile_128_128_16: bool
    batched_gemm_tile_64_64_16: bool
    first_gemm_row_major_inputs: bool
    batched_gemm_column_major_a_row_major_b: bool
    cutlass_calls_receive_pytorch_stream: bool
    cutlass_status_is_checked: bool
    fused_bn_softmax_slice_present: bool
    softmax_uses_warp_shuffle_reductions: bool
    assignment_sum_kernel_present: bool
    float4_normalization_reads_present: bool
    transpose_tile_32_33_present: bool
    launch_bounds_present: bool
    final_pipeline_calls_two_gemms_and_custom_kernels: bool
    batchnorm_uses_running_stats_cache: bool
    batchnorm_training_mode_guard_present: bool
    optional_mask_is_used: bool
    one_global_inverse_norm_per_batch: bool
    cutlass_include_paths_are_placeholders: bool


@dataclass(frozen=True)
class VeOmniStaticFacts:
    cuda_global_kernel_defined: bool
    explicit_cuda_kernel_launch: bool
    cute_headers_included: bool
    cutlass_numeric_types_header_included: bool
    cutlass_device_gemm_present: bool
    cutlass_gemm_universal_present: bool
    cublas_call_present: bool
    cute_gemm_present: bool
    sm90_wgmma_half_atom_present: bool
    sm90_wgmma_bf16_atom_present: bool
    explicit_warpgroup_protocol_present: bool
    cp_async_copy_atoms_present: bool
    four_stage_pipeline_selected: bool
    sw128_shared_memory_layouts_present: bool
    ragged_k_layout_predication_present: bool
    uint128_predicated_epilogue_present: bool
    pytorch_current_stream_used: bool
    pybind_module_present: bool
    explicit_empty_expert_early_out_present: bool
    cta_tile_128_128_32_selected: bool
    embedded_sass_evidence_present: bool


def extract_task41_listing(manuscript: str) -> str:
    start_marker = "title={\\textbf{\\model\\ -- Level 2 Task 41}"
    section_start = manuscript.find(start_marker)
    if section_start < 0:
        raise CaseStudyAuditError("Task 41 listing start marker not found")
    listing_start = manuscript.find("\\begin{lstlisting}", section_start)
    listing_end = manuscript.find("\\end{lstlisting}", listing_start)
    if listing_start < 0 or listing_end < 0:
        raise CaseStudyAuditError("Task 41 listing boundaries not found")
    return manuscript[listing_start:listing_end]


def extract_task46_listing(manuscript: str) -> str:
    start_marker = "title={\\textbf{\\model\\ -- Level 3 Task 46}"
    section_start = manuscript.find(start_marker)
    if section_start < 0:
        raise CaseStudyAuditError("Task 46 listing start marker not found")
    listing_start = manuscript.find("\\begin{lstlisting}", section_start)
    listing_end = manuscript.find("\\end{lstlisting}", listing_start)
    if listing_start < 0 or listing_end < 0:
        raise CaseStudyAuditError("Task 46 listing boundaries not found")
    return manuscript[listing_start:listing_end]


def extract_veomni_listing(manuscript: str) -> str:
    start_marker = "\\section{VeOmni \\texttt{dW1} Generated Kernel (Full Source)}"
    section_start = manuscript.find(start_marker)
    if section_start < 0:
        raise CaseStudyAuditError("VeOmni dW1 listing start marker not found")
    listing_start = manuscript.find("\\begin{lstlisting}", section_start)
    listing_end = manuscript.find("\\end{lstlisting}", listing_start)
    if listing_start < 0 or listing_end < 0:
        raise CaseStudyAuditError("VeOmni dW1 listing boundaries not found")
    return manuscript[listing_start:listing_end]


def inspect_task41_listing(manuscript: str) -> Task41StaticFacts:
    """Extract deterministic source facts; this does not compile or execute CUDA."""

    listing = extract_task41_listing(manuscript)
    gemm_shape_triples = re.findall(
        r"GemmShape<([^>]+)>,\s*cutlass::gemm::GemmShape<([^>]+)>,\s*"
        r"cutlass::gemm::GemmShape<([^>]+)>",
        listing,
    )
    warp_shapes = {shape.replace(" ", "") for _, shape, _ in gemm_shape_triples}
    return Task41StaticFacts(
        separate_fp32_to_bf16_kernel_defined="void cast_fp32_to_bf16_vec4" in listing,
        fp32_forward_calls_separate_cast=(
            "mod.cast_to_bf16_fast(x.contiguous()) if x.dtype == torch.float32" in listing
        ),
        cutlass_uses_bf16_a_and_b=(
            listing.count("cutlass::bfloat16_t, cutlass::layout::RowMajor") >= 3
            and listing.count("cutlass::bfloat16_t, cutlass::layout::ColumnMajor") >= 3
        ),
        cutlass_accumulates_fp32=(
            "float, cutlass::layout::RowMajor, float," in listing
        ),
        custom_gelu_relu_epilogue_present=(
            "using EpilogueOp" in listing
            and "LinearCombinationGeneric<" in listing
            and "GeluReluAct, float, 4, float, float" in listing
        ),
        batchnorm_eval_formula_folded=(
            "scale = gamma / torch.sqrt(var + self.batch_norm.eps)" in listing
            and "(W * scale.unsqueeze(1)).to(torch.bfloat16)" in listing
            and "((bias - mean) * scale + beta_p)" in listing
        ),
        batchnorm_fold_is_lazy_not_init=(
            "self._fused_W_bf16 = None" in listing
            and "if self._fused_W_bf16 is None" in listing
            and "self._build_fused(x.device)" in listing
        ),
        batchnorm_training_mode_guard_present=(
            "self.training" in listing or "self.batch_norm.training" in listing
        ),
        activation_uses_tanh_gelu_approximation=(
            "0.044715f" in listing and "::tanhf(inner)" in listing
        ),
        default_threadblock_tile_128_128_32_present=(
            "cutlass::gemm::GemmShape<128,128,32>" in listing
        ),
        big_threadblock_tile_128_256_32_present=(
            "cutlass::gemm::GemmShape<128,256,32>" in listing
        ),
        stated_task_dimensions_select_big_path=(
            "bool small_m = (M <= 64), big = (M >= 512) && (N >= 512) && (K >= 512);"
            in listing
            and "else if (big)" in listing
            and "using type = GemmBig" in listing
        ),
        claimed_warp_tile_64_128_64_present="64,128,64" in warp_shapes,
        cutlass_call_receives_pytorch_stream=(
            "gemm_op(args, nullptr, stream)" in listing
            or "gemm_op(args, workspace, stream)" in listing
        ),
        cutlass_include_paths_are_placeholders=(
            "-I/path/to/cutlass/include" in listing
            and "-I/path/to/cutlass/tools/util/include" in listing
        ),
        output_is_fp32=(
            "auto out = torch::empty({M, N}, b.options())" in listing
            and "self._fused_b_fp32" in listing
        ),
    )


def inspect_task46_listing(manuscript: str) -> Task46StaticFacts:
    """Extract Task 46 source facts without compiling or executing the listing."""

    listing = extract_task46_listing(manuscript)
    forward_start = listing.find("def forward(self, x, mask=None):")
    forward_source = listing[forward_start:] if forward_start >= 0 else ""
    return Task46StaticFacts(
        first_gemm_tile_128_128_16=(
            "using GemmTF32" in listing
            and "cutlass::gemm::GemmShape<128, 128, 16>" in listing
        ),
        batched_gemm_tile_64_64_16=(
            "using GemmBatchedTF32" in listing
            and "cutlass::gemm::GemmShape<64, 64, 16>" in listing
        ),
        first_gemm_row_major_inputs=(
            "using GemmTF32" in listing
            and listing.count("float, cutlass::layout::RowMajor,") >= 3
        ),
        batched_gemm_column_major_a_row_major_b=(
            "using GemmBatchedTF32" in listing
            and "float, cutlass::layout::ColumnMajor,\n    float, cutlass::layout::RowMajor"
            in listing
        ),
        cutlass_calls_receive_pytorch_stream=(
            listing.count("gemm(args, nullptr, stream);") == 2
        ),
        cutlass_status_is_checked=(
            "cutlass::Status" in listing or "CUTLASS GEMM failed" in listing
        ),
        fused_bn_softmax_slice_present=(
            "bn_softmax_slice_kernel" in listing
            and "logits[row * K_total + i] * scale[i] + bias[i]" in listing
            and "out[row * K + i] = sdata[i] * inv" in listing
        ),
        softmax_uses_warp_shuffle_reductions=(listing.count("__shfl_xor_sync") >= 4),
        assignment_sum_kernel_present="sum_assignment_kernel_v2" in listing,
        float4_normalization_reads_present=(
            "const float4* vlad4" in listing
            and "const float4* c4" in listing
            and "__ldg(&vlad4" in listing
        ),
        transpose_tile_32_33_present="__shared__ float tile[32][33]" in listing,
        launch_bounds_present=(
            "__launch_bounds__(128, 8)" in listing
            and "__launch_bounds__(256, 6)" in listing
        ),
        final_pipeline_calls_two_gemms_and_custom_kernels=all(
            call in forward_source
            for call in (
                "mod.gemm_rr",
                "mod.bn_softmax_slice",
                "mod.sum_assignment",
                "mod.gemm_batched_cr",
                "mod.finalize",
            )
        ),
        batchnorm_uses_running_stats_cache=(
            "bn.running_var" in listing
            and "bn.running_mean" in listing
            and "self._cached = True" in listing
        ),
        batchnorm_training_mode_guard_present=(
            "self.training" in listing or "self.batch_norm.training" in listing
        ),
        optional_mask_is_used=(
            "mask" in forward_source.replace("def forward(self, x, mask=None):", "")
        ),
        one_global_inverse_norm_per_batch=(
            "if (lane == 0) inv_out[b]" in listing
            and "float inv = inv_arr[b]" in listing
        ),
        cutlass_include_paths_are_placeholders=(
            "-I/path/to/cutlass/include" in listing
            and "-I/path/to/cutlass/tools/util/include" in listing
        ),
    )


def inspect_veomni_listing(manuscript: str) -> VeOmniStaticFacts:
    """Classify the supplied VeOmni source without compiling or disassembling it."""

    listing = extract_veomni_listing(manuscript)
    lowered = listing.lower()
    return VeOmniStaticFacts(
        cuda_global_kernel_defined=(
            "__global__ __launch_bounds__(128, 3)" in listing
            and "void dw1_kernel" in listing
        ),
        explicit_cuda_kernel_launch="kptr<<<grid, block, smem, stream>>>" in listing,
        cute_headers_included=(
            "#include <cute/tensor.hpp>" in listing
            and "#include <cute/algorithm/gemm.hpp>" in listing
        ),
        cutlass_numeric_types_header_included=(
            "#include <cutlass/numeric_types.h>" in listing
        ),
        cutlass_device_gemm_present="cutlass::gemm::device" in listing,
        cutlass_gemm_universal_present="GemmUniversal" in listing,
        cublas_call_present="cublas" in lowered,
        cute_gemm_present="cute::gemm(mma," in listing,
        sm90_wgmma_half_atom_present=(
            "SM90_64x128x16_F32F16F16_SS" in listing
        ),
        sm90_wgmma_bf16_atom_present=(
            "SM90_64x128x16_F32BF16BF16_SS" in listing
        ),
        explicit_warpgroup_protocol_present=all(
            operation in listing
            for operation in (
                "warpgroup_fence_operand",
                "warpgroup_arrive",
                "warpgroup_commit_batch",
                "warpgroup_wait<0>",
            )
        ),
        cp_async_copy_atoms_present=(
            listing.count("SM80_CP_ASYNC_CACHEGLOBAL_ZFILL<uint128_t>") == 2
            and "cp_async_fence" in listing
            and "cp_async_wait<NS - 2>" in listing
        ),
        four_stage_pipeline_selected=(
            "constexpr int BM = 128, BN = 128, BK = 32, NS = 4;" in listing
        ),
        sw128_shared_memory_layouts_present=(
            "GMMA::Layout_MN_SW128_Atom<TA>" in listing
            and "GMMA::Layout_MN_SW128_Atom<TB>" in listing
            and "GMMA::Layout_K_SW128_Atom<TC>" in listing
        ),
        ragged_k_layout_predication_present=(
            "make_identity_tensor(make_shape(M, K))" in listing
            and "make_identity_tensor(make_shape(N, K))" in listing
            and listing.count("copy_if(") >= 3
            and "int K = (int)(k_end - k_start);" in listing
        ),
        uint128_predicated_epilogue_present=(
            "Copy_Atom<UniversalCopy<uint128_t>, TC>" in listing
            and "copy_if(copyC, tCpC, tCsC2, tCgC2)" in listing
        ),
        pytorch_current_stream_used=(
            "auto stream = at::cuda::getCurrentCUDAStream();" in listing
        ),
        pybind_module_present="PYBIND11_MODULE" in listing,
        explicit_empty_expert_early_out_present=(
            bool(re.search(r"if\s*\(\s*K\s*==\s*0\s*\)\s*(?:return|\{\s*return)", listing))
        ),
        cta_tile_128_128_32_selected=(
            "constexpr int BM = 128, BN = 128, BK = 32, NS = 4;" in listing
        ),
        embedded_sass_evidence_present=(
            "/*0000*/" in listing or "WGMMA.MMA_ASYNC" in listing
        ),
    )


def validate_task41_claim_audit(
    audit: Mapping[str, Any], facts: Task41StaticFacts
) -> Tuple[int, Dict[str, int]]:
    """Validate expected static facts, claim provenance, and evidence boundaries."""

    expected = audit.get("static_facts")
    actual = asdict(facts)
    if expected != actual:
        differing = sorted(
            key for key in set(expected or {}) | set(actual) if (expected or {}).get(key) != actual.get(key)
        )
        raise CaseStudyAuditError(f"Task 41 static facts drifted: {differing}")
    claims = audit.get("claims", [])
    if not claims:
        raise CaseStudyAuditError("Task 41 audit contains no claims")
    allowed = {"supported", "partially_supported", "contradicted", "not_statically_verifiable"}
    counts = {status: 0 for status in sorted(allowed)}
    identifiers = set()
    for claim in claims:
        claim_id = claim.get("claim_id")
        if not claim_id or claim_id in identifiers:
            raise CaseStudyAuditError(f"invalid or duplicate Task 41 claim id: {claim_id}")
        identifiers.add(claim_id)
        status = claim.get("status")
        if status not in allowed:
            raise CaseStudyAuditError(f"invalid Task 41 status for {claim_id}: {status}")
        counts[status] += 1
        provenance = claim.get("provenance", {})
        if provenance.get("source") != "paper/ifco_arr.tex" or not provenance.get("prose_lines"):
            raise CaseStudyAuditError(f"Task 41 claim lacks provenance: {claim_id}")
        if not claim.get("assessment") or not claim.get("listing_evidence"):
            raise CaseStudyAuditError(f"Task 41 claim lacks assessment evidence: {claim_id}")
    boundary = audit.get("verification_boundary", {})
    if boundary.get("locally_measured") != []:
        raise CaseStudyAuditError("Task 41 audit claims local measurements")
    if audit.get("evidence_kind") != "manuscript_prose_vs_static_listing_audit":
        raise CaseStudyAuditError("Task 41 audit evidence kind changed")
    return len(claims), counts


def validate_task46_claim_audit(
    audit: Mapping[str, Any], facts: Task46StaticFacts
) -> Tuple[int, Dict[str, int]]:
    """Validate the Task 46 persistence/source claim matrix."""

    expected = audit.get("static_facts")
    actual = asdict(facts)
    if expected != actual:
        differing = sorted(
            key for key in set(expected or {}) | set(actual) if (expected or {}).get(key) != actual.get(key)
        )
        raise CaseStudyAuditError(f"Task 46 static facts drifted: {differing}")
    claims = audit.get("claims", [])
    if not claims:
        raise CaseStudyAuditError("Task 46 audit contains no claims")
    allowed = {"supported", "partially_supported", "contradicted", "not_statically_verifiable"}
    counts = {status: 0 for status in sorted(allowed)}
    identifiers = set()
    for claim in claims:
        claim_id = claim.get("claim_id")
        if not claim_id or claim_id in identifiers:
            raise CaseStudyAuditError(f"invalid or duplicate Task 46 claim id: {claim_id}")
        identifiers.add(claim_id)
        status = claim.get("status")
        if status not in allowed:
            raise CaseStudyAuditError(f"invalid Task 46 status for {claim_id}: {status}")
        counts[status] += 1
        provenance = claim.get("provenance", {})
        if provenance.get("source") != "paper/ifco_arr.tex" or not provenance.get("prose_lines"):
            raise CaseStudyAuditError(f"Task 46 claim lacks provenance: {claim_id}")
        if not claim.get("assessment") or not claim.get("listing_evidence"):
            raise CaseStudyAuditError(f"Task 46 claim lacks assessment evidence: {claim_id}")
    status_by_id = {claim["claim_id"]: claim["status"] for claim in claims}
    required_statuses = {
        "shared_memory_reduction_response": "contradicted",
        "persistence_43_failures": "not_statically_verifiable",
        "failure_types_and_learning": "not_statically_verifiable",
        "profiling_metrics_and_causality": "not_statically_verifiable",
        "speedup_trajectory": "not_statically_verifiable",
        "most_extreme_all_250": "not_statically_verifiable",
        "correctness": "not_statically_verifiable",
    }
    for claim_id, required_status in required_statuses.items():
        if status_by_id.get(claim_id) != required_status:
            raise CaseStudyAuditError(
                f"Task 46 protected status drifted for {claim_id}: "
                f"expected {required_status}, got {status_by_id.get(claim_id)}"
            )
    required_evidence = audit.get("required_evidence_to_verify_persistence", [])
    if len(required_evidence) != 7 or not all(
        isinstance(item, str) and item for item in required_evidence
    ):
        raise CaseStudyAuditError("Task 46 persistence evidence requirements drifted")
    boundary = audit.get("verification_boundary", {})
    if boundary.get("locally_measured") != []:
        raise CaseStudyAuditError("Task 46 audit claims local measurements")
    if audit.get("evidence_kind") != "manuscript_prose_vs_static_listing_audit":
        raise CaseStudyAuditError("Task 46 audit evidence kind changed")
    return len(claims), counts


def validate_veomni_claim_audit(
    audit: Mapping[str, Any], facts: VeOmniStaticFacts
) -> Tuple[int, Dict[str, int]]:
    """Validate the VeOmni abstraction-level and evidence-boundary claim matrix."""

    expected = audit.get("static_facts")
    actual = asdict(facts)
    if expected != actual:
        differing = sorted(
            key
            for key in set(expected or {}) | set(actual)
            if (expected or {}).get(key) != actual.get(key)
        )
        raise CaseStudyAuditError(f"VeOmni static facts drifted: {differing}")
    claims = audit.get("claims", [])
    if not claims:
        raise CaseStudyAuditError("VeOmni audit contains no claims")
    allowed = {
        "supported",
        "partially_supported",
        "contradicted",
        "not_statically_verifiable",
    }
    counts = {status: 0 for status in sorted(allowed)}
    identifiers = set()
    for claim in claims:
        claim_id = claim.get("claim_id")
        if not claim_id or claim_id in identifiers:
            raise CaseStudyAuditError(f"invalid or duplicate VeOmni claim id: {claim_id}")
        identifiers.add(claim_id)
        status = claim.get("status")
        if status not in allowed:
            raise CaseStudyAuditError(f"invalid VeOmni status for {claim_id}: {status}")
        counts[status] += 1
        provenance = claim.get("provenance", {})
        if (
            provenance.get("source") != "paper/ifco_arr.tex"
            or not provenance.get("prose_lines")
        ):
            raise CaseStudyAuditError(f"VeOmni claim lacks provenance: {claim_id}")
        if not claim.get("assessment") or not claim.get("listing_evidence"):
            raise CaseStudyAuditError(f"VeOmni claim lacks assessment evidence: {claim_id}")
    status_by_id = {claim["claim_id"]: claim["status"] for claim in claims}
    required_statuses = {
        "raw_cuda_kernel_boundary": "supported",
        "no_high_level_cutlass_device_gemm": "supported",
        "direct_cute_gemm_composition": "supported",
        "wgmma_source_atoms": "supported",
        "empty_expert_early_out": "contradicted",
        "emitted_wgmma_sass": "not_statically_verifiable",
        "speedup_1_23": "not_statically_verifiable",
        "numerical_correctness": "not_statically_verifiable",
    }
    for claim_id, required_status in required_statuses.items():
        if status_by_id.get(claim_id) != required_status:
            raise CaseStudyAuditError(
                f"VeOmni protected status drifted for {claim_id}: "
                f"expected {required_status}, got {status_by_id.get(claim_id)}"
            )
    boundary = audit.get("verification_boundary", {})
    if boundary.get("locally_measured") != []:
        raise CaseStudyAuditError("VeOmni audit claims local measurements")
    if audit.get("evidence_kind") != "manuscript_prose_vs_static_listing_audit":
        raise CaseStudyAuditError("VeOmni audit evidence kind changed")
    return len(claims), counts


def load_and_validate_task41_audit(
    manuscript_path: Path, audit_path: Path
) -> Tuple[Mapping[str, Any], Task41StaticFacts, Dict[str, int]]:
    manuscript = manuscript_path.read_text(encoding="utf-8")
    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    facts = inspect_task41_listing(manuscript)
    _, counts = validate_task41_claim_audit(audit, facts)
    return audit, facts, counts


def load_and_validate_task46_audit(
    manuscript_path: Path, audit_path: Path
) -> Tuple[Mapping[str, Any], Task46StaticFacts, Dict[str, int]]:
    manuscript = manuscript_path.read_text(encoding="utf-8")
    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    facts = inspect_task46_listing(manuscript)
    _, counts = validate_task46_claim_audit(audit, facts)
    return audit, facts, counts


def load_and_validate_veomni_audit(
    manuscript_path: Path, audit_path: Path
) -> Tuple[Mapping[str, Any], VeOmniStaticFacts, Dict[str, int]]:
    manuscript = manuscript_path.read_text(encoding="utf-8")
    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    facts = inspect_veomni_listing(manuscript)
    _, counts = validate_veomni_claim_audit(audit, facts)
    return audit, facts, counts
