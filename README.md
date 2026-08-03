# KernelPro Reconstruction

An independent, CPU-testable reconstruction and audit of the control plane described in
the [KernelPro manuscript, arXiv v1](https://arxiv.org/abs/2606.26453v1). This
repository is not the paper authors' official implementation and is not affiliated with
them.

## High-level overview

This repository has two roles:

1. **Executable control-plane reconstruction.** It models how a coding agent can
   generate CUDA or CuTe candidates, reject build or correctness failures, convert
   profiler observations into semantic guidance, and use best-first or MCTS search to
   choose the next attempt.
2. **Reproducibility and audit toolkit.** It provides CPU-only arithmetic, evidence-
   schema, static-listing, methodology, and energy helpers for checking caller-supplied
   records without presenting manuscript values as local measurements.

It is an alpha research artifact for developers who want to inspect or extend this
architecture—not a turnkey CUDA optimizer.

The core package coordinates the workflow; it does not supply a production model
service, CUDA compiler, correctness runner, profiler, benchmark, or physical energy
meter. Those systems connect through explicit interfaces.

```mermaid
flowchart LR
    A["Kernel problem"] --> B["Classify reference once per optimization run"]
    B --> C["Search selects parent and generation mode"]
    C --> D["Model generates candidates"]
    D --> E["Adapt source and build"]
    E --> F{"Builds and validates?"}
    F -- "No" --> G["Record failure feedback"]
    F -- "Yes" --> H["Profile and create semantic guidance"]
    G --> I["Search observes result and updates memory"]
    H --> I
    I -- "Next iteration" --> C
    I -- "Budget exhausted" --> J["Return fastest valid candidate"]
    J -. "Optional" .-> K["Measure winner energy"]
```

## What we found

> [!IMPORTANT]
> These are findings from our reconstruction, source audit, and arithmetic checks—not
> reruns of the manuscript's GPU experiments.

### Engineering findings

| Finding | What the repository establishes |
| --- | --- |
| The orchestration layer can be tested without CUDA | 48 self-contained CPU contract tests exercise the full control loop with injected model, builder, validator, profiler, search, and meter fixtures; they require no manuscript files. |
| Correctness gates can be made structural | A candidate must build and return a valid result with positive runtime before profiling; failures become search feedback instead of receiving fabricated artifacts or performance. |
| Profiling feedback can be deterministic | Collector order, metric order, artifact order, tool priority, and recommendation order are stable; duplicate metric ownership fails explicitly instead of silently overwriting data. |
| Provider and source support can remain modular | OpenAI-compatible/vLLM and Bedrock message codecs, PyTorch/Triton/CUDA inputs, raw-CUDA/CuTe outputs, and custom registries share one core orchestrator. |
| Search mechanics are independently testable | CPU fixtures verify MCTS reward propagation, progressive widening, virtual-root re-expansion, failed-branch repair limits and terminalization, and compact search-memory flow. The local controller does not reproduce the manuscript's separate LLM summarizer, five-section append-only store, or full system-prompt injection. |
| Energy behavior can be isolated from measurement | Disabled, measurement, and aware modes are explicit; the counter proxy is deterministic; and a physical meter is optional and called only for the final valid winner. No hardware energy implementation is included. |

### Methodological findings

Our independent review of the values and listings printed in the manuscript found:

| Finding | Our conclusion |
| --- | --- |
| Seed aggregation is unspecified for the full benchmark and MCTS ablation | Both report 15 seeds without stating how seed outcomes become one score per task. Neither result can be called best-of-15. For MCTS, 60 planned slots per seed and 900 across 15 seeds are budget arithmetic—not a reported selection rule, successful-evaluation count, or cost match. |
| The MCTS fast-*p* denominator is ambiguous | The complete nontrivial rate vector resolves to integer counts over 37, not the stated 42-task scope. Thirty-seven equals the 29 + 8 decisive comparisons, but the paper never says the five ties were excluded. This does not by itself overturn the separately reported geometric means or significance test. |
| The six-kernel Triton headline mixes denominators | The displayed treatment means use all six rows, while the control means exclude the failed `fused_moe` row. On the five mutually solved kernels, we calculate 1.8377x versus 1.4886x geometric mean (+23.45%), 4/5 treatment wins, and 5.6 versus 7.2 mean iterations (22.22% fewer). The treatment-only solve should be reported separately. |
| Search memory is candidate-matched, not demonstrated resource-matched, and does not establish a positive final effect | Both arms receive 50 candidate slots, but Memory ON adds 25 background summarizer-call opportunities and memory content to later prompts; prompt-token, model-call, wall-time, and API costs are unreported. The final `p = 0.181` and 90% interval `[0.936, 1.200]` do not establish a benefit, and the task/tie/checkpoint accounting contains unresolved ambiguities. |
| The component results are not additive | Profiling, MCTS, proactive invocation, and memory were tested under different hardware, search, seed, and cap configurations. Per-tool fire tables are observational rather than leave-one-tool-out evidence, so individual tool effects cannot be summed into the aggregate result. |
| Evidence strength differs materially by component | Semantic profiling is the strongest result, but it ablates the complete interpretation pipeline rather than one analyzer. MCTS supports the complete policy under planned candidate slots, not any individual adaptation or cost efficiency. Proactive invocation is suggestive (`p = 0.035`) but changes tool coverage and prompt content together and reports no `W`, non-zero-pair `n`, or multiplicity correction. Search memory is a null final result. |
| Cross-cutting protocol details limit external validity | The 42 tasks are selected as "transformer-relevant" without an executable sampling rule; raw per-task/per-seed observations are absent; several one-sided contrasts and checkpoints are examined without a declared correction family; and warm-up, repetition, synchronization, timing, input-seed, temperature, and software-version details are incomplete. The global `allclose` rule gives pass/fail tolerance but, without outputs, cannot characterize numerical degradation. |
| The Task 41/46 listings do not fully match their narratives | Task 41's FP32-input path uses a separate FP32-to-BF16 cast, its dimensions select the `128x256x32` path rather than the claimed `128x128x32` reversion, and a cited warp shape is absent. Task 46's `32x33` padding plausibly reduces bank conflicts but does not support the stated shared-memory-reduction mechanism; the optional mask is ignored and launch/CUTLASS statuses are unchecked. Final listings support architectural plausibility, not the reported search histories or unconditional correctness. |
| VeOmni supports the source abstraction more strongly than the performance and search-history claims | The listing supports direct CUDA+CuTe code and SM90 WGMMA atom selection, but no standalone binding/build unit, binary, SASS, or full search trace is supplied. The claimed empty-expert early-out is absent; the printed formula `sqrt((E-1)/R)` evaluates to `0.04689`, not the printed `0.011`; the synthetic distribution does not reproduce pooled expert persistence; and only five of 19 search-index positions are shown. |
| The energy example supports arithmetic, not a general causal claim | `2038 -> 1802 mJ` is an 11.58% reduction, but both speedups are shown only after rounding to `2.52x`, and the raw paired repetitions, dispersion, exact latency, candidates, and winner logs are absent. B4 instruction count is the manuscript's attribution, not an isolated causal result: the active arm changes reward, prompts, and tools together. NVML is a post-hoc, device-total winner measurement, and the manuscript says the onboard sensor covers only about 25% of runtime. The fast-reciprocal and IEEE-division outputs are not numerically identical without an error analysis. The reported epsilon-weighted objective is not mathematically strict lexicographic optimization without a reported epsilon, bounds, and speed-equivalence tolerance. |

Our reading is that the manuscript reports its strongest directional result for the
complete semantic-profiling pipeline, a moderate comparison for the full MCTS policy,
and a suggestive result for proactive invocation within the reported configurations. It
does not show a significant final search-memory benefit. The manuscript and its
included appendix/listings do not permit independent recomputation of the GPU statistics
or authentication of the narrated search trajectories.

The source anchors are the default experiment configuration; Appendix tables *Triton
inference kernel ablation* (`tab:ironbench-ablation`), *Search memory ablation:
optimization quality* (`tab:memory-ablation-speedup`), and *Search strategy ablation:
fast_p* (`tab:search-strategy-fastp`); the *Energy-aware matched-speed A/B* table
(`tab:energy-extension`); and the Task 41, Task 46, and VeOmni listings. Our contribution
is the static consistency review and matched-denominator arithmetic. These observations
are not exercised by public CI because the manuscript-derived evidence bundle is not
redistributed.

Audit target: `arXiv:2606.26453v1`, supplied `ifco_arr.tex` SHA-256
`cffa8d0ba08b63cead693d06d8ba4f0ecfc92c52c1281211eebbca53d3015fd3`, reviewed
2026-08-02.

## What this repository independently verifies

Public CI verifies:

- package installation, deterministic control-plane behavior, and 48 standard-library,
  self-contained CPU contract tests;
- Python 3.9--3.13 on Ubuntu and Python 3.13 on macOS and Windows;
- Python syntax/bytecode compile-checks without importing GPU dependencies; and
- wheel construction followed by an isolated package import on Ubuntu/Python 3.11.

The contract-test process calls no external model service, CUDA compiler, profiler,
energy meter, or GPU. It validates software contracts and extension boundaries, not the
manuscript's performance measurements.

## What is implemented

- roofline-style reference classification once per optimization run;
- structured initial, debug, and optimization requests for candidate generation;
- backend-neutral model messages and OpenAI-compatible, vLLM, and Bedrock codecs;
- PyTorch, Triton, and CUDA input normalizers;
- raw-CUDA, CuTe, and custom generated-source/build adapter contracts;
- a `load_inline`-shaped build boundary with injectable execution;
- strict build and correctness gates before profiling;
- deterministic profiler collection, merge, guidance, and analysis ordering;
- a 15-entry profiling-tool registry, with two executable rule-based speed analyzers;
- four executable rule-based energy analyzers and explicit energy modes;
- CUDA-adapted MCTS, failure rewards, progressive widening, repair terminalization, and
  search memory;
- trusted user-defined analyzer registration; and
- CPU-only experiment arithmetic, evidence-boundary, case-study, methodology, energy,
  and VeOmni audit utilities.

## What is not implemented or claimed

This is not an end-to-end reproduction of the paper's GPU results. It does not ship:

- the paper authors' code or generated 250-kernel solution set;
- a KernelBench checkout or benchmark runner;
- concrete CUDA compilation/correctness infrastructure;
- executable NCU, NSYS, or SASS collectors;
- an NVML energy meter or hardware-control protocol;
- CUTLASS/CuTe dependencies or architecture selection;
- generated-symbol targeting, library-kernel fallback, or adaptive NSYS gap parsing;
- live CUTLASS search/navigation, shared-memory-layout preflight, constraint mining, or
  generated-source pre-validation;
- the manuscript's background-LLM memory extractor and five-section prompt store;
- model credentials, weights, or production service configuration; or
- local CUDA speedups, profiler traces, energy measurements, or production outcomes.

Thirteen speed-oriented profiling entries are catalog descriptions rather than full
counter-backed implementations. Hardware and service integrations remain dependency-
injected application boundaries.

## Quick start

The package requires Python 3.9 or newer and has no runtime dependencies.

```bash
python -m pip install -e .
python -m unittest tests.test_pipeline -v
```

Compile-check the public code with:

```bash
python -m compileall -q kernelpro tests
```

## Minimal example

```python
from kernelpro import build_manuscript_tool_registry

registry = build_manuscript_tool_registry()
print(registry.implementation_summary)
# {'deep': 2, 'catalog_only': 13}
```

Application code supplies the model transport, candidate builder, validator, profiler
collectors, and any device meter. Importing this package does not contact a model
service, compile CUDA, or access a GPU.

## Repository layout

- `kernelpro/` — reusable control-plane and audit package.
- `tests/test_pipeline.py` — self-contained CPU contract tests.
- `docs/SCOPE.md` — verification boundary and extension roadmap.
- `docs/PROVENANCE.md` — relationship to the manuscript and excluded materials.
- `.github/workflows/ci.yml` — Python 3.9–3.13 validation.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) for development expectations and
[SECURITY.md](SECURITY.md) for responsible vulnerability reporting. Contributions must
not introduce paper source files, session logs, credentials, generated binaries, or
unattributed third-party code.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) and
[NOTICE](NOTICE).
