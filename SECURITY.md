# Security policy

## Supported versions

This project is pre-release. Security fixes are applied only to the latest revision of
the default branch.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability, leaked credential, or unsafe
hardware-execution path. Use the repository's private GitHub security-advisory feature.
Include a minimal reproduction, affected revision, expected impact, and any suggested
mitigation. Please allow maintainers a reasonable period to investigate before public
disclosure.

The package deliberately leaves model transports, compilation, profiling, and energy
meters injectable. Applications are responsible for authenticating external services,
sandboxing untrusted generated code, constraining filesystem access, and isolating GPU
execution.
