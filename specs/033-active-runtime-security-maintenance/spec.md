# Feature Specification: Active tutorial runtime security maintenance

**Status**: Draft  
**Date**: 2026-12-24

## User need

Learners should start the maintained tutorial on the newest compatible stable
CPython release with a patched dependency set. Existing experiment environments,
protocols, checkpoints, evidence, and claims must remain reproducible at their
recorded revisions.

## Acceptance criteria

- Prefer Python 3.14.11 for fresh tutorial setup; retain supported CPython
  3.11.5–3.14 only where the dependency graph resolves. Explain why 3.15 cannot
  yet use the retained Torch-family versions.
- Preserve torch 2.10.0, torchvision 0.25.0, torchcodec 0.10.0, and the separate
  CUDA 12.8 override. Do not alter existing studies or historical specifications.
- Regenerate the lock with patched dependency floors for the targeted known
  findings. Document remaining advisories and affected application paths.
- Verify lock resolution, isolated CPU installation and tests, retained episode
  evidence, package build and a bounded learner-path smoke. Validate CUDA and
  Windows compatibility before claiming target-device execution.
- Review the constitution amendment, record changed support range, and explicitly
  label unrun checks. No training or new scientific result is in scope.
