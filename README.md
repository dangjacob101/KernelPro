# KernelPro Reconstruction

An independent, CPU-testable reconstruction of the control plane described in the
KernelPro manuscript. This repository is not the paper authors' official implementation
and is not affiliated with them.

The project focuses on deterministic orchestration and extension boundaries that can be
tested without CUDA hardware. Results reported in the manuscript are not presented here
as locally reproduced measurements.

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
- trusted user-defined analyzer registration; and
- 48 standard-library, CPU-only tests for the independent control-plane code.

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
