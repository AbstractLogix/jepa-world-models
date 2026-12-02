# Research: One-Step Counterfactual Residual Reuse

**Reviewed**: 2026-12-01

## Primary sources

### Counterfactual World Models

[Balestriero, LeCun, and Varaku, Counterfactual World Models: JEPAs That Reason About “What If”](https://arxiv.org/abs/2611.24778), v1 submitted 2026-11-18.

The paper studies an individual counterfactual: replace the action while holding the hidden disturbance for that event fixed. Factual data alone do not identify this coupling in general. Under a short-step physical model where action and disturbance enter through separate force channels, the proposed one-step estimate is the observed outcome plus the factual predictor’s change from the taken action to the alternative action. It derives an error bound controlled by action–disturbance interaction, and describes failure cases including contacts, folded coordinates, and disturbances that scale the command.

The paper’s results are author-reported on rendered simulators and frozen encoders. They motivate this experiment but do not establish that Notebook 22’s learned representation meets the required assumptions. The paper also reports that raw pixel residuals do not transport reliably; therefore the primary metric here is in physical position/velocity coordinates, with the path from pixels to latent response diagnosed separately.

### Counterfactual action evaluation and observation bottlenecks

[Subramanian, Counterfactual Action Evaluation, Observation Bottlenecks, and Representation Geometry in Joint-Embedding Predictive World Models](https://arxiv.org/abs/2610.02860), submitted 2026-10-02 and presented at a NeurIPS 2026 workshop.

This study traces a matched intervention through simulator state, raster observations, target embeddings, and predictor outputs. Its controlled deformable-physics case shows that physical action effects can disappear during rasterization; visible effects can also be weakly reflected in action-conditioned predictor outputs. It cautions that low latent prediction error or a non-collapsed representation does not show that action consequences are represented faithfully.

**Design decision**: Add this four-stage diagnostic to the experiment. Do not infer that its percentages transfer to MountainCar or to Notebook 22’s model.

### FIRM-WM common-reset branches

[Wu et al., FIRM-WM: State-factorized factual-interventional recurrent modeling for reward-free visual planning](https://arxiv.org/abs/2609.22816), submitted 2026-09-19.

FIRM-WM uses branches collected after restoring common environment-interface state. The paper explicitly says this does not prove identity of the complete simulator state or internal solver memory. Its branch trajectories supervise alternative-action outcomes directly; that is different from residual reuse, which must infer the individual alternative from the observed factual outcome and an action contrast.

**Design decision**: A reset call is not sufficient evidence of a matched event. Persist the full source-state record and supply the same exogenous disturbance tape explicitly to every branch.

### PhyLatent

[Zeng et al., PhyLatent: Learning Dynamics-Relevant Representations for JEPA World Models](https://arxiv.org/abs/2608.05720), v2 dated 2026-09-27.

PhyLatent addresses physical invariance, state distinguishability, and counterfactual-dynamics collapse through representation-training losses. Its counterfactual branch-separation term uses action difference as a proxy and the authors note that it does not identify outcome-equivalent action pairs. It is a complementary training intervention, not evidence for residual-reuse correctness.

**Design decision**: Keep PhyLatent out of the primary comparison. If this experiment finds weak target-embedding or predictor action response, report that as a diagnostic; a separate future feature could then test representation objectives.

## Project-specific evidence and implications

Notebook 22’s existing report is a local synthetic MountainCar study with a compact learned visual predictor. Its fitted predictor is trained on generated transitions. Its current action-intervention records do not branch under a shared hidden disturbance. The existing MountainCar transition helper matches Gymnasium on fixed states, and the simulator dynamics are deterministic after the state and action are fixed. The recorded random seeds therefore do not create same-event disturbance pairs.

The follow-up needs a minimal simulator wrapper with an explicit disturbance value. The main condition should add a force disturbance independently of action, with identical values replayed across a factual branch and each alternative-action branch. Keep eligible main cases away from velocity and position clipping; measure contact/clipping cases separately. Add a gain-scaled disturbance condition as a deliberately invalid assumption control.

## Protocol decisions

1. Fit the same compact visual JEPA family using only factual transitions. Keep held-out source states and disturbance tapes outside fitting, validation, model selection, and readout selection.
2. For each held-out event, record exact source position, velocity, action, alternative actions, disturbance-tape identifier and values, and terminal/clipping state.
3. Use the actual factual branch output as the residual-reuse anchor. Score predictions against independently executed alternative branches that reuse the same tape.
4. Compare the factual predictor, residual-reuse estimate, and simulator conditional-mean oracle. The oracle receives the source state and candidate action but not the held-out disturbance value; it is a no-outcome reference, not an oracle with hindsight.
5. Measure action effect at four stages: simulator state, rendered raster, target embedding, and predictor output. Report identical-raster frequency and normalized target-versus-predictor action response alongside physical-state error.
6. Report the event-level pairing and model-seed variation separately. Do not chain residuals or use the counterfactual correction inside a multi-step planner.

## Limits

The papers are recent preprints or workshop work, and their tasks and methods differ. The MountainCar study is intentionally small. Its controlled disturbance and exact branch tape make the local counterfactual target measurable; they do not prove a real-world hidden disturbance has the same structure. A successful result would support only this one-step local analogue.
