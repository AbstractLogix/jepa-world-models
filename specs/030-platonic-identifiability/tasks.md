# Tasks: JEPA Identifiability and PRH Research

**Input**: Design documents in specs/030-platonic-identifiability/

**Prerequisites**: plan.md, spec.md, research.md, data-model.md

**Organization**: Uses project-wide task IDs so the project task list and feature packet remain aligned. This feature delivers the review and bounded experiment design; it does not run the experiment.

## Phase 1 — Review and bound the evidence (P1)

**Goal**: Separate the original hypothesis, conditional theorem, critique, and metric-dependent empirical evidence.

**Independent Test**: All cited claims link to primary sources and the review states their status and scope.

- [X] T094 Review the primary PRH, JEPA theorem, same-state critique, alignment-criteria, and objective/data sources; add a dated claim and assumption ledger in research.md and docs/research/platonic-representation-hypothesis.md.

## Phase 2 — Specify an exact identifiability control (P2)

**Goal**: Define a finite CPU-sized objective control that tests the theorem's uniqueness boundary without making claims about neural training.

**Independent Test**: The protocol fixes three pair-kernel conditions, a projector-level primary outcome, secondary metrics, permutation nulls, and failure handling before execution.

- [X] T095 Define the 64-state rank-two same-state, shared-kernel-with-gap, and controlled-mismatch design; specify metric invariances, evaluation scale, permutation baseline, and interpretation limits in data-model.md.

## Phase 3 — Align project records (P3)

**Goal**: Keep the research map, task list, and remaining-work inventory consistent with the new review.

**Independent Test**: Every project record points to the same feature and says the exact experiment has not been run.

- [X] T096 Update the roadmap, project research review, alignment review, index, and remaining-work records; run the Spec Kit cross-artifact analysis and scoped convergence review.

## Out of Scope

- Neural JEPA training, CUDA workarounds, datasets, checkpoints, or a reproduction claim.
- Executing the finite-state control or publishing a numerical local result. Those steps are T097-T098 in the project task list.
- Establishing or rejecting a universal PRH statement.
