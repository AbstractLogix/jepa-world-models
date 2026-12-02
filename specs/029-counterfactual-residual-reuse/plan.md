# Implementation Plan: One-Step Counterfactual Residual Reuse

**Branch**: 029-counterfactual-residual-reuse | **Date**: 2026-12-01 | **Spec**: spec.md

## Summary

Extend the existing synthetic MountainCar decision-usefulness path with an explicit replayable disturbance channel. Fit the existing compact visual JEPA family on factual-only transitions. Evaluate one-step alternative-action outcomes on held-out matched branches and diagnose action effects from simulator state through raster, target embedding, and predictor response. Keep this separate from Notebook 22’s completed report.

## Technical Context

**Language/Version**: Existing supported Python 3.10–3.13 environments.  
**Primary dependencies**: Existing PyTorch, NumPy, Gymnasium, Pillow, and notebook dependencies. No new package.  
**Data**: Generate all transitions locally. The simulator passes a separately seeded disturbance tape into each one-step branch; no downloaded data or model weights.  
**Training budget**: Five independent model seeds using the existing compact JEPA configuration. Record the exact new data seeds and configuration hash before fitting.  
**Evaluation budget**: Twenty held-out source states and five held-out disturbance realizations per state, yielding 100 event anchors. Evaluate every supported alternative action except the factual action, with the same event list for each model seed. Use a predeclared action set consistent with the existing MountainCar task.  
**Storage**: Preserve compact event-level CSV evidence under docs/evidence; keep larger model outputs and checkpoints in the project’s existing external asset location.  
**Target platform**: Existing CPU data and report path; CUDA may accelerate training if the current protocol-hash and device gates pass.  
**Constraints**: No counterfactual branches in training or model selection. No pixel-space residual addition. Main additive-noise estimate excludes contact and clipping events; controls are reported separately. One step only.

## Design Decisions

1. Add a transition wrapper with an explicit disturbance argument instead of relying on resetting hidden PRNG state. This makes disturbance identity auditable across branches.
2. Keep two disjoint evidence roles: factual transitions for model fitting and development; matched held-out branches for evaluation only.
3. Use a physical position/velocity readout for the primary error. A fixed encoder and a readout trained only on factual data may be used to trace latent response, but latent correction is not the primary estimate unless coordinate transport is separately supported.
4. For the oracle baseline, compute the expected next state under the known simulator from source state and action without passing the realized disturbance. Score against the held-out branch output.
5. Keep the additive independent-force condition, gain-scaled control, and contact/clipping stress cases separately labeled.
6. Count an event only after exact source-state and disturbance-tape equality checks pass. Retain any rejected, failed, or missing branches in the accounting.

## Constitution Check

- Teach from measured evidence and name the primary claim: PASS.
- Keep paper results separate from local measurements: PASS.
- Check physical branch validity before interpreting JEPA behavior: PASS.
- Separate factual prediction, action intervention, and individual counterfactual evidence: PASS.
- Limit claims to one-step controlled MountainCar outcomes: PASS.
- Keep implementation small and use existing dependencies: PASS.

## Project Structure

```text
specs/029-counterfactual-residual-reuse/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── tasks.md
└── checklists/requirements.md
notebooks/23_counterfactual_residual_reuse.ipynb
src/jepa_tutorial/counterfactual_reuse.py
docs/evidence/counterfactual-reuse-events.csv
docs/reproductions/counterfactual-residual-reuse.md
```

Notebook 23 is a future implementation target; it does not exist in this specification-only change.
