# Data Model: One-Step Counterfactual Residual Reuse

## Event

One held-out evaluation event with one source state, a factual action, an action-independent disturbance tape, and one or more alternatives.

| Field | Meaning |
| --- | --- |
| event_id | Stable key for source state and disturbance realization |
| source_state | Position and velocity at the branch point |
| disturbance_id | Seeded tape identity, independent of action and hidden from the predictor |
| factual_action | Action used to produce the observed anchor outcome |
| alternative_action | Action replaced for a paired branch |
| branch_role | factual, alternative, gain-scaled control, or contact/clipping stress |
| state_hash | Hash of complete branch-point simulator state |
| tape_hash | Hash of the exogenous disturbance values supplied to the branch |
| branch_status | complete, rejected mismatch, failed, or missing |
| terminal_flags | Contact, velocity clipping, position clipping, goal, or timeout |

## ModelRun

One fitted predictor with model seed, factual-data seed, configuration hash, code revision, environment versions, device, precision, elapsed time, and peak memory when available. A failed or collapsed run remains in the record and is not counted as a valid model.

## PredictionRecord

One method prediction for one event and alternative action. Methods are factual predictor, residual reuse, or simulator conditional-mean oracle. Keep predicted position and velocity, observed matched-branch outcome, per-coordinate error, branch hashes, and prediction status. The realized alternative outcome is reference data, not a fitted method.

## DiagnosticRecord

One measurement at a stage of the action-effect path: simulator state, rendered raster, target embedding, or predictor output. Record the intervention contrast and its normalization reference. Do not pool native-space errors into one scale.

## Aggregation

Pair comparisons by event and alternative action. Report event variation and model-seed variation separately. Report main additive cases apart from gain-scaled and contact/clipping stress cases. Do not treat frames or alternatives from the same event as independent events.
