# KernelPro Reconstruction

An independent, CPU-testable reconstruction of the control plane described in the
KernelPro manuscript. This repository is not the paper authors' official implementation
and is not affiliated with them.

The project focuses on deterministic orchestration and extension boundaries that can be
tested without CUDA hardware. Results reported in the manuscript are not presented here
as locally reproduced measurements.

## Findings reported by the manuscript

> [!IMPORTANT]
> The results below are reported by the
> [KernelPro manuscript](https://arxiv.org/abs/2606.26453). They have not been
> independently reproduced by this CPU-only repository and are not local benchmark
> measurements.

| Area | Manuscript-reported result | Scope and qualifier |
| --- | --- | --- |
| KernelBench | 2.42x / 4.69x / 5.30x geometric-mean speedup on Levels 1/2/3, with 100/100/50 tasks solved | Full 250-task benchmark on A100; SOTA comparison is as of manuscript submission |
| Micro-profiling tools | 4.00x versus 1.77x with raw metrics (+125%, p < 0.0001) | Controlled 42-task component ablation |
| Raw `ncu` metrics | 1.77x versus 3.35x with no feedback (p = 0.0007) | Raw, uninterpreted counters performed significantly worse than no feedback |
| MCTS search | 4.60x versus 3.65x with greedy search (+26%, p = 0.004) | Same 42-task subset under matched candidate budgets |
| Proactive orchestration | 1.37x versus 1.12x with reactive invocation (+23%, p = 0.035) | Same 42-task subset; deterministic versus model-selected tool invocation |
| Search memory | 1.82x versus 1.72x (+6%, p = 0.181) | Final-speedup difference was not significant; early convergence improved marginally |
| VeOmni MoE | 1.23x over an expert-tuned Triton baseline | One H100 `dW1` ragged grouped-GEMM workload |
| Energy-aware search | 11.6% less measured dynamic energy at the same 2.52x speedup | Preliminary matched-speed result on one Swish kernel |

The full KernelBench configuration used Claude Sonnet 4.6 on A100 GPUs, 15 seeds per
task, 30 iterations, and two candidates per iteration. Component ablations used a fixed
42-task transformer-relevant subset. The manuscript also cautions that cross-system
comparisons use different hardware, task subsets, and metric definitions, so they are
not fully controlled comparisons.

## What this repository independently verifies

Public CI verifies:

- package installation, deterministic control-plane behavior, and 48 standard-library,
  CPU-only contract tests;
- Python 3.9--3.13 on Ubuntu and Python 3.13 on macOS and Windows;
- source compilation without importing GPU dependencies; and
- wheel construction followed by an isolated package import.

These checks make no network, CUDA compiler, profiler, energy-meter, or GPU calls. They
validate software contracts and extension boundaries, not the manuscript's performance
measurements.

## What is implemented

- one-time roofline-style reference classification;
- structured initial, debug, and optimization requests for candidate generation;
- backend-neutral model messages and OpenAI-compatible, vLLM, and Bedrock codecs;
- PyTorch, Triton, raw-CUDA, CuTe, and custom input/source adapter contracts;
- a `load_inline`-shaped build boundary with injectable execution;
- strict build and correctness gates before profiling;
- deterministic profiler collection, merge, guidance, and analysis ordering;
- a 15-entry profiling-tool registry, with two deeply implemented speed tools;
- four deeply implemented energy-oriented analyzers and explicit energy modes;
- CUDA-adapted MCTS, failure rewards, progressive widening, pruning, and search memory;
- trusted user-defined analyzer registration.

## What is not implemented or claimed

This is not an end-to-end reproduction of the paper's GPU results. It does not ship:

- the paper authors' code or generated 250-kernel solution set;
- a KernelBench checkout or benchmark runner;
- concrete CUDA compilation/correctness infrastructure;
- executable NCU, NSYS, or SASS collectors;
- an NVML energy meter or hardware-control protocol;
- CUTLASS/CuTe dependencies or architecture selection;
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

- `kernelpro/` — reusable control-plane package.
- `tests/test_pipeline.py` — paper-independent CPU contract tests.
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
