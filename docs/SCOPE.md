# Scope and verification boundary

## Locally testable

The public repository verifies deterministic control-plane behavior: models and
messages, source adapters, build planning, validation gates, profiling order, semantic
guidance, MCTS state transitions, search memory, energy-mode switches, and extension
registries. Tests use standard-library fixtures and make no network, compiler, profiler,
or GPU calls.

## Integration boundaries

Real deployments must supply and validate:

- a model transport and service configuration;
- generated-code isolation and resource limits;
- CUDA compilation and artifact discovery;
- correctness execution against trusted references;
- NCU, NSYS, and SASS collectors and parsers;
- CUTLASS/CuTe locations and architecture flags;
- benchmark inputs, timing synchronization, repetitions, and statistics; and
- optional NVML/external-meter instrumentation.

No hardware performance or production claim follows from passing the CPU suite.

## Roadmap

The most valuable next engineering tier is a separately gated GPU integration package
with a versioned hardware/software matrix, raw observation schema, reproducible commands,
and CI that runs only on controlled GPU workers.
