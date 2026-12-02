# Tasks: One-Step Counterfactual Residual Reuse

**Input**: spec.md, plan.md, research.md, data-model.md, and quickstart.md.

**Organization**: Use the project-wide T### task IDs so feature and project tracking stay aligned.

## Phase 1 — Establish valid paired branches

- [ ] T090 Implement explicit action-independent disturbance tapes and complete source-state capture for factual and alternative branches. Add focused checks for exact source-state and disturbance equality, deterministic replay, action-only differences, and separate contact/gain-scaled labels.

## Phase 2 — Fit and evaluate the factual-only predictor

- [ ] T091 Generate disjoint factual training/development data and held-out source-state/disturbance events; record hashes and seeds before training. Fit five independent runs of the existing compact visual JEPA configuration using factual data only, preserving every run including collapse or failure.
- [ ] T092 Evaluate the factual predictor, one-step residual reuse, and no-outcome simulator conditional-mean oracle against the held-out matched alternative outcomes. Trace action response through simulator state, raster, target embedding, and predictor output; report action support, physical-readout checks, event variation, and model-seed variation.

## Phase 3 — Report and align the result

- [ ] T093 Create Notebook 23 and the local report with complete event records, stress controls, missing-run accounting, and one-step claim limits. Align roadmap, reproduction matrix, curriculum coverage, project alignment, and remaining-work records; run Spec Kit analysis/convergence after implementation.
