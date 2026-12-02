# Requirements Checklist: One-Step Counterfactual Residual Reuse

## Research and scope

- [x] Primary residual-reuse paper reviewed.
- [x] Related intervention-evaluation and representation papers reviewed.
- [x] Local prior evidence and its deterministic simulator limitation recorded.
- [x] Scope excludes multi-step chaining, raw-pixel residuals, and paper-reproduction claims.

## Functional design

- [x] Factual-only predictor fitting and held-out paired-branch evaluation specified.
- [x] Exact source-state and exogenous disturbance replay required.
- [x] Factual predictor, residual-reuse estimate, no-outcome simulator oracle, and realized branch reference distinguished.
- [x] Physical-state readout and action support checks specified.
- [x] State-to-raster-to-embedding-to-predictor diagnostic specified.
- [x] Additive main condition and gain/contact failure controls specified.

## Implementation readiness

- [x] Existing dependencies and local MountainCar path identified.
- [x] Evaluation budget and record types specified.
- [ ] Implementation, branch-integrity checks, and experiment execution remain open.
- [ ] Results and project-wide convergence remain open.
