# Contributing

Thank you for helping improve this independent reconstruction.

## Development setup

```bash
python -m pip install -e .
python -m unittest tests.test_pipeline -v
python -m compileall -q kernelpro tests
```

The public test suite must remain dependency-free and runnable without a GPU. New
hardware integrations should be optional, dependency-injected, and covered by CPU
fixtures at their control-plane boundary.

## Pull requests

- Keep changes focused and explain the behavior being added or corrected.
- Add or update tests for every behavioral change.
- Separate locally verified behavior from manuscript-reported or externally observed
  claims.
- Do not claim CUDA, profiler, energy, or performance validation without attaching the
  corresponding reproducible evidence.
- Do not commit credentials, absolute personal paths, session logs, model transcripts,
  generated binaries, or third-party manuscript sources.
- Cite the source and license for any third-party code or data.

By contributing, you represent that you have the right to submit the contribution under
the repository's selected license.
