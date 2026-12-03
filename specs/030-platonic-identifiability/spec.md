# Feature Specification: JEPA Identifiability and the Platonic Representation Hypothesis

**Feature Branch**: 030-platonic-identifiability  
**Created**: 2026-12-03  
**Status**: Ready for review  
**Input**: Review the current primary research on the Platonic Representation Hypothesis (PRH), especially the JEPA theorem and its identifiability assumptions, and define a bounded follow-up study for this project.

## User Scenarios & Testing

### User Story 1 — Understand what the current claims establish (Priority: P1)

A research reader wants to distinguish the original PRH position, a conditional JEPA theorem, a recent critique of the theorem's assumptions, and empirical claims measured under different alignment criteria.

**Why this priority**: Without these distinctions, a conditional theorem or an alignment score could be mistaken for a general proof that independently trained models share one world representation.

**Independent Test**: A source ledger links each claim to its primary paper, identifies its publication status, and states the assumption and evidence boundary.

**Acceptance Scenarios**:

1. **Given** a claim about shared representations, **When** the reader checks the ledger, **Then** it is labeled as a position, theorem, critique, or empirical result.
2. **Given** the JEPA theorem, **When** the reader checks its assumptions, **Then** the finite-world, rendering, positive-pair, whitening, and uniqueness conditions are stated separately from its empirical evaluation.

### User Story 2 — Plan a small identifiability study (Priority: P2)

A project contributor wants a low-cost study that distinguishes alignment caused by an identifiable shared objective from alignment that can be an artifact of arbitrary minimizer selection.

**Why this priority**: The current neural-training work has a separate deterministic CUDA backward blocker; an exact CPU population control can test the mathematical boundary without implying anything about learned models.

**Independent Test**: A preregistered design names the finite state space, positive-pair conditions, eigengap, metrics, permutation null, outcomes, and stopping rules before any run.

**Acceptance Scenarios**:

1. **Given** same-state positive pairs under hard whitening, **When** the exact control enumerates valid minimizers, **Then** it can exhibit distinct global minimizers with different subspaces.
2. **Given** a shared nontrivial positive-pair kernel with an eigengap, **When** the exact control solves both modality objectives, **Then** it compares the recovered subspaces after quotienting out arbitrary orthogonal frames.
3. **Given** metrics with different meanings, **When** they are reported, **Then** the primary subspace criterion and secondary geometry and neighborhood criteria are named in advance and compared with a permutation baseline.

### User Story 3 — Keep project tracking honest (Priority: P3)

A learner or maintainer wants the roadmap and remaining-work list to show what has been researched, what has not been measured locally, and what the next empirical step is.

**Why this priority**: The project must keep paper evidence separate from local evidence and keep future work actionable.

**Independent Test**: The project roadmap, research review, project task list, and remaining-work inventory point to the same feature and report no local PRH experiment as completed.

**Acceptance Scenarios**:

1. **Given** the new review, **When** the project docs are checked, **Then** the same sources, scope, and open CPU follow-up appear consistently.
2. **Given** the existing neural CUDA issue, **When** the follow-up is read, **Then** it is not described as evidence for or against neural JEPA training.

### Edge Cases

- If a source is an arXiv preprint, the review labels it as a preprint and does not present it as settled consensus.
- If an eigengap is zero or below numerical tolerance, the condition is reported as non-identifying for the selected dimension, not as a failed implementation.
- If two metrics disagree, the report preserves both results and explains which relation each measures.
- If a document link or paper artifact is unavailable, the project records the access limit instead of inferring the missing content.
- If the exact control behaves as expected, the result remains a finite objective demonstration and is not generalized to neural JEPA models.

## Requirements

### Functional Requirements

- **FR-001**: The research review MUST link every substantive paper claim to a primary paper or official proceedings source and identify publication status.
- **FR-002**: The review MUST distinguish the 2024 PRH position paper, the conditional 2026 JEPA theorem, the 2026 same-state critique, and research on alignment criteria and data/objective effects.
- **FR-003**: The assumption ledger MUST record finite-world, modality rendering, positive-pair distribution, whitening/objective, eigengap or minimizer-uniqueness, and finite-sample/training boundaries.
- **FR-004**: The proposed exact control MUST include same-state pairs, a shared informative pair kernel with an eigengap, and a controlled mismatch between modality kernels while preserving the state marginal.
- **FR-005**: The proposed exact control MUST use a subspace-level primary outcome that is invariant to within-subspace orthogonal rotations.
- **FR-006**: Secondary alignment outcomes MUST include orthogonal Procrustes residual, centered kernel geometry, and mutual nearest-neighbor overlap at a declared k/m ratio, each with its own permutation baseline.
- **FR-007**: The design MUST state what it does not test: neural optimization, real-world modality learning, universal PRH, and any existing project's CUDA-gated training result.
- **FR-008**: The project roadmap and remaining-work records MUST link the review and identify the future local experiment as not yet run.
- **FR-009**: The feature MUST contain no downloaded data, model checkpoints, or unverified local measurement.

### Key Entities

- **SourceClaim**: A paper claim, its source and publication status, required assumptions, evidence type, and boundary.
- **PairKernelCondition**: A finite-state world, state marginal, modality-specific positive-pair kernel, selected representation rank, and eigengap.
- **AlignmentMetric**: A declared relation, statistic, invariance, sample scale, and permutation-null protocol.
- **FollowUpTask**: The future implementation and reporting steps that remain open after this research-design feature.

## Success Criteria

### Measurable Outcomes

- **SC-001**: The source ledger contains at least five primary research sources and explicitly marks preprints.
- **SC-002**: The review states the JEPA theorem's conditions and the same-state critique's scope without presenting either as a universal conclusion.
- **SC-003**: The exact control includes three primary pair-kernel conditions, a primary metric, three secondary metrics, and condition-preserving permutation baselines.
- **SC-004**: Every locally measured result is either supported by a retained local artifact or explicitly marked “not run”; this feature reports no new local measurement.
- **SC-005**: Project-level tasks and roadmap agree on the open empirical follow-up.

## Assumptions

- The reader can access the linked public papers or their abstracts.
- The immediate deliverable is a source-backed review and a preregistered experiment design; executing that study is a separate task.
- The first exact control is finite, synthetic, and CPU-sized. It is not a neural training run or paper reproduction.
- The existing CUDA deterministic-pooling blocker applies to the learned-model study in stacked JEPA PR #7; it does not prevent a future exact finite-state CPU control.
