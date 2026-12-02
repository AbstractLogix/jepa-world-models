# Quickstart: One-Step Counterfactual Residual Reuse

This feature is specified but not implemented. Do not report experiment results from this document.

## Before implementation

1. Read the project setup and environment instructions in the repository README.
2. Confirm the supported Python environment and existing MountainCar helper used by Notebook 22.
3. Implement a deterministic disturbance-tape wrapper that can restore the complete source state and replay identical exogenous values under different actions.
4. Run focused branch-integrity checks before fitting any model. A common environment reset alone does not qualify a pair.
5. Freeze the split and model configuration before generating held-out branch outcomes. Fit only on factual transitions.
6. Run the predeclared five-model-seed, 100-event evaluation. Preserve failed and missing rows.
7. Produce the physical-state comparison and the four-stage observation-path diagnostics.
8. Update the report and project indexes. Label the result as a local analogue.

## Expected records

- Model-run manifest with code revision, configuration hash, data and model seeds, device, precision, time, and memory.
- Event table with complete source-state identity and matched disturbance-tape hashes.
- Prediction table for factual predictor, residual reuse, and no-outcome simulator conditional-mean oracle.
- Diagnostic table for physical effect, raster visibility, target-embedding response, and predictor response.
- Separate counts and metrics for additive interior cases, gain-scaled controls, contacts/clipping, failed branches, and missing rows.

No command is listed yet because the implementation and data schema need to be added under the project’s Spec Kit workflow.
