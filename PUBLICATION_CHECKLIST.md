# Public GitHub publication checklist

## Completed locally

- [x] Created a code-only tree with no prior Git history.
- [x] Excluded raw coding-agent captures, stderr logs, prompts, and transcripts.
- [x] Excluded supplied manuscript sources, generated PDFs, and build artifacts.
- [x] Excluded paper-derived experiment/evidence bundles from the initial code release.
- [x] Added a public README with an explicit independent-reconstruction disclaimer.
- [x] Added `.gitignore`, `.gitattributes`, contribution, conduct, security,
  third-party-notice, changelog, and provenance docs.
- [x] Added Python 3.9–3.13 continuous integration.
- [x] Added source-distribution inclusion rules.
- [x] Scanned for credentials, personal paths, symlinks, and oversized files.
- [x] Verified the paper-independent CPU tests and package build from a clean archive.

## Required before the first public push

- [x] Select and add an open-source `LICENSE`, or explicitly retain all rights.
- [x] Choose the final GitHub owner/repository name.
- [x] Add the final repository URL to `pyproject.toml` after creation.
- [x] Review the first commit author name and email before committing.
- [ ] Enable GitHub private vulnerability reporting and branch protection.

## Optional release metadata

- [ ] Add `CITATION.cff` after confirming the preferred author/organization identity.
- [ ] Add a changelog and signed `v0.1.0` tag for a formal release.
- [ ] Publish wheels only after deciding whether PyPI distribution is intended.
