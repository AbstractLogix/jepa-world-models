# Implementation Plan: JEPA Identifiability and PRH Research

**Branch**: 030-platonic-identifiability | **Date**: 2026-12-03 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from /specs/030-platonic-identifiability/spec.md

## Summary

Review the primary PRH and JEPA identifiability literature, record the assumptions and evidence boundaries, and define an exact finite-world CPU study that separates same-state non-identifiability from shared-kernel alignment under a spectral gap. Publish the review and align the project roadmap and task inventory. This feature contains no local experimental result.

## Technical Context

**Language/Version**: Not applicable; documentation and research design only

**Primary Dependencies**: Primary papers and proceedings linked in research.md

**Storage**: Markdown in the repository

**Testing**: Manual source and link audit; repository documentation checks may run in GitHub Actions. No model training or code tests are part of this feature.

**Target Platform**: Repository documentation; the proposed follow-up is CPU-sized

**Project Type**: Educational research documentation

**Performance Goals**: Not applicable

**Constraints**: No downloaded datasets or checkpoints; no neural training; preserve preprint status and separate paper claims from local measurements

**Scale/Scope**: Five-source review, one assumption ledger, and a three-condition exact objective design

## Constitution Check

- **Teach from evidence**: Pass. Substantive claims link to primary papers or official proceedings.
- **Label teaching examples honestly**: Pass. The follow-up is called an exact finite-world objective control, not a JEPA training reproduction.
- **Make the learning path usable**: Pass. The review names prerequisites and states that no local model assets are needed.
- **Measure before making performance claims**: Pass. No local result or neural-model performance claim is made.
- **Keep changes small and reviewable**: Pass. The change is documentation-only and does not alter notebooks, dependencies, or the training pipeline.
- **Research snapshot and status**: Pass. The review is dated 2026-12-03 and preprints are labeled as preprints.

## Design Decisions

1. **Keep theorem and critique in the same assumption ledger.** The theorem is conditional; the critique analyzes a particular hard-whitening population objective and its same-state limit. This avoids turning either source into a blanket verdict about PRH.
2. **Make the first experiment exact and finite.** Use a 64-state uniform world and rank two. Construct shared kernels from the normalized Walsh-Hadamard basis with eigenvalues lambda_j = 1/(20j), j = 1,...,63; cyclically reassign the spectrum for a same-marginal mismatch condition. Solve the population spectral objective directly; this can test identifiability without CUDA, data downloads, or stochastic training.
3. **Treat subspace and frame alignment separately.** The primary outcome compares projectors, which quotient out rotations inside the selected subspace. Procrustes, CKA, and mKNN remain secondary because they measure different relations.
4. **Preserve a chance baseline per metric.** Randomly permute state correspondence while preserving each modality's marginal representation and recompute each declared statistic.
5. **Do not include lossy observation channels in the primary test.** They violate the theorem's injective-rendering premise and require a separate observation-operator design. Record them as a later extension rather than mixing them into the first control.

## Project Structure

### Documentation (this feature)

~~~text
specs/030-platonic-identifiability/
  spec.md
  plan.md
  research.md
  data-model.md
  quickstart.md
  tasks.md
  converge.md
  checklists/
    requirements.md
    research-evidence.md

docs/research/
  platonic-representation-hypothesis.md
~~~

### Source Code

No source-code, notebook, data, model, or dependency changes are in scope. The exact CPU experiment is a separately tracked follow-up in specs/001-project-vision/tasks.md.

**Structure Decision**: Keep the literature synthesis in docs/research and the user needs, assumptions, and follow-up design in the feature Spec Kit packet. Align docs/ROADMAP.md and the project-level task and remaining-work records. Do not create a contract directory because this feature exposes no software interface.

## Complexity Tracking

No constitution violations or additional architectural components.
