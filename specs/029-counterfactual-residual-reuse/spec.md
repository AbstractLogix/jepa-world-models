# Feature Specification: One-Step Counterfactual Residual Reuse

**Feature Branch**: 029-counterfactual-residual-reuse  
**Created**: 2026-12-01  
**Status**: Draft  
**Input**: T089 and the project’s Notebook 22 result; research on residual reuse and counterfactual action evaluation.

## Summary

Test whether one observed outcome and a factual-only action-conditioned JEPA predictor can estimate the outcome of a different action under the same hidden disturbance. This is a bounded simulator experiment and local analogue, not a reproduction of arXiv:2611.24778.

Notebook 22’s MountainCar transition is deterministic once state and action are fixed. Its existing random seeds select data and starts; they do not supply a per-transition hidden disturbance shared across alternative-action branches. The experiment must add the smallest explicit disturbance mechanism needed to test the paper’s claim, then pass the same recorded disturbance value to each branch from a source state.

## User Scenarios & Testing

### User Story 1 — Verify that a branch is a same-event counterfactual (Priority: P1)

A learner wants to distinguish an alternative action under the same disturbance from a fresh stochastic rollout.

**Independent Test**: A fixed source-state record and explicit disturbance tape reproduce the same factual branch and alternative branches exactly when replayed. The record proves equality of all simulator state fields and disturbance inputs at the branch point.

**Acceptance Scenarios**:

1. Given one source state and a recorded disturbance, when the factual and alternative actions are executed, then the branches receive identical state and disturbance values and differ only in the action.
2. Given a changed disturbance tape or source state, when the branch is replayed, then the event identifier changes and it is not counted as a matched pair.
3. Given a boundary, clipping, contact, or termination event, when the branch is evaluated, then it is marked as a stress case and not pooled with the interior additive-condition estimate.

### User Story 2 — Test one-step residual reuse in a visual JEPA (Priority: P1)

A learner wants to know whether the observed factual outcome improves an alternative-action prediction over the factual predictor alone.

**Independent Test**: A held-out paired-branch table reports, for each event and alternative action, the factual predictor, residual-reuse estimate, simulator conditional-mean oracle, and realized branch outcome in physical readout coordinates.

**Acceptance Scenarios**:

1. Given a factual transition and alternative action, when residual reuse is computed, then it uses the observed factual outcome plus the predictor’s alternative-versus-factual action contrast.
2. Given paired branch outcomes, when prediction errors are scored, then factual-only predictor fitting and all model selection exclude held-out alternative-branch outcomes.
3. Given an oracle comparator, when its prediction is formed, then it knows the simulator dynamics and source state but not the realized held-out disturbance. The realized branch outcome is only the scoring target.
4. Given an image or latent residual, when the result is interpreted, then raw-pixel addition is excluded and the physical readout or another empirically justified coordinate is named.

### User Story 3 — Locate failure along the observation path (Priority: P2)

A learner wants to know whether a weak correction comes from physical effects, rendering, representation, or action under-use by the predictor.

**Independent Test**: The same paired intervention is measured at simulator state, rendered image, target embedding, and predictor output. The report states which stage attenuates or loses the action contrast.

**Acceptance Scenarios**:

1. Given an action replacement, when its effect is measured, then the report includes physical-state change and whether the rendered frames differ.
2. Given a visible image change, when the target encoder and predictor are evaluated, then their action-conditioned response is measured separately.
3. Given low latent prediction error or embedding rank, when the learner interprets it, then neither is treated as evidence of counterfactual fidelity by itself.

### User Story 4 — Check the assumptions and failure controls (Priority: P2)

A learner wants to see where residual reuse stops helping.

**Independent Test**: The report separates an additive, action-independent disturbance condition from a gain-scaled disturbance condition and contact or clipping stress cases.

**Acceptance Scenarios**:

1. Given the main interior condition, when the disturbance is sampled, then it enters through a separate additive force channel independent of the chosen action.
2. Given a gain-scaled control, when the disturbance is applied, then it scales the command and is reported as an assumption-violating negative control.
3. Given a contact or clipping event, when the outcome is scored, then it is reported separately as a discontinuity or boundary stress test.
4. Given a successful one-step comparison, when the report discusses planning, then it makes no multi-step rollout claim and does not chain residuals.

## Requirements

- **FR-001**: The simulator extension MUST accept an explicit, replayable disturbance tape separate from the action input.
- **FR-002**: Matched branches MUST restore the complete recorded source state and reuse the identical disturbance tape; interface-level reset equality alone is insufficient.
- **FR-003**: The main disturbance MUST be action-independent and additive. Gain-scaled disturbances and contacts or clipping MUST be separate controls.
- **FR-004**: The JEPA predictor MUST be fit using factual transitions only. Held-out alternative branches MUST be reserved for evaluation.
- **FR-005**: The comparison MUST include a factual predictor, one-step residual reuse, a simulator conditional-mean oracle without realized disturbance access, and the realized matched branch as the reference outcome.
- **FR-006**: The primary error MUST be reported in a named physical-state readout. Any readout MUST be fit or selected without held-out alternative outcomes. Raw-pixel residual addition MUST NOT be used as the primary method.
- **FR-007**: The evaluation MUST trace each intervention through physical state, rendered observation, target embedding, and predictor response.
- **FR-008**: The protocol MUST report action support, source-state identity, disturbance identity, training-seed variation, event variation, failures, and missing rows.
- **FR-009**: The report MUST state that this is a local simulator analogue, not a reproduction, general physical guarantee, or multi-step result.

## Out of Scope

- Multi-step residual chaining, long-horizon planning, hindsight policy search, and claims of real-robot transfer.
- Training on held-out alternative-action branches or tuning on their outcomes.
- Adopting PhyLatent’s training losses or treating action distance as proof that outcomes differ.
- Raw-pixel residual correction, a broad representation-objective sweep, or a new model family.
- A paper reproduction or a claim that one local MountainCar experiment validates the preprint.

## Success Criteria

- **SC-001**: Every scored branch has a verified common source state and identical disturbance input within its event.
- **SC-002**: Factual fitting, validation, and held-out paired evaluation splits are disjoint and documented.
- **SC-003**: Factual-predictor, residual-reuse, oracle, and realized-outcome rows are complete for the predeclared cases; failures and missing cases remain visible.
- **SC-004**: The observation-path audit distinguishes physical effect, raster visibility, target-embedding response, and predictor response.
- **SC-005**: The report can conclude that residual reuse helps, fails, or is inconclusive without changing the predeclared protocol or hiding a failed condition.

## Assumptions

- The project’s existing compact visual JEPA and MountainCar data path can be reused with a controlled simulator wrapper.
- A separately recorded disturbance tape provides exact branch replay more reliably than resetting an environment’s internal random generator.
- Position and velocity are the primary physical readout. Latent-space correction is secondary unless its coordinate behavior is measured.
- The feature remains small enough for the existing project environment and available GPU, with a CPU-capable data-generation and analysis path.
