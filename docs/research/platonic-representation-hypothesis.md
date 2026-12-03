# The Platonic Representation Hypothesis and JEPA Identifiability

**Research review**: 2026-12-03  
**Project status**: Source review and experiment design only; no local PRH experiment has been run.

## Question

When do positive pairs make independently learned representations identifiable as one shared geometry, and how much of an apparent alignment depends on the metric used to measure it?

## Findings

The original PRH paper is a position paper arguing that representation spaces from models trained on different data and objectives appear to converge toward common structure. It makes a useful research hypothesis, but it is not a theorem that every sufficiently capable model recovers one universal coordinate system. See Huh et al., [ICML 2024](https://proceedings.mlr.press/v235/huh24a.html).

A 2026 JEPA preprint proves a conditional population result: when separately trained JEPAs use shared positive-pair structure and their minimizers are unique up to rotation, the learned representations agree up to rotation. The paper derives sufficient uniqueness conditions using a spectral gap in an idealized finite-world setting. Its stated limits matter: the theory uses injective renderings and matched marginals, while real modalities can be lossy and neural training is finite-sample. See Balestriero and LeCun, [arXiv:2610.39302](https://arxiv.org/abs/2610.39302).

A later preprint focuses on the same-state limit of one hard-whitening population objective. It argues that identity positive-pair kernels make every centered, whitened state function a minimizer; for ranks below the full centered state dimension, the uniqueness premise can fail. This is a targeted critique of a theorem's applicability under that condition, not a disproof of all JEPA alignment results or PRH. See Li, [arXiv:2611.16182](https://arxiv.org/abs/2611.16182).

A separate 2026 preprint shows why alignment measurements need their own interpretation. Neighbor-set overlap, tree structure, and global distance agreement occupy different strengths; calibrated CKA trends and mKNN outcomes can change with random-pair calibration, evaluation-set size, and whether k is held fixed or scaled with the set. See Shi et al., [arXiv:2610.20286](https://arxiv.org/abs/2610.20286). ICML 2025 work also finds that training objective affects how consistently pairwise similarity structure transfers across datasets. See Ciernik et al., [PMLR 267](https://proceedings.mlr.press/v267/ciernik25a.html).

Taken together, these sources support a bounded question: identify when the positive-pair objective selects a shared subspace, then measure several explicitly different alignment relations against metric-specific chance baselines. They do not settle a universal PRH verdict.

## Assumption ledger

| Question | Why it matters |
| --- | --- |
| Are modality renderings injective with respect to the finite state? | If not, a modality may discard world-state information and the theorem's stated rendering premise does not apply. |
| Do modalities use the same state marginal and positive-pair kernel? | Different pair distributions can make separately trained objectives target different relations. |
| Is the rank-k centered spectral solution separated by a nonzero eigengap? | Without a gap, multiple optimal subspaces can exist and “same up to rotation” may be underidentified. |
| Is the argument about a population optimum or a finite trained network? | Exact objective identifiability does not guarantee optimization or finite-sample convergence. |
| Which observable defines alignment? | Coordinate residual, subspace agreement, CKA, and neighbor overlap answer different questions. |

## Bounded follow-up design

Feature [030](../../specs/030-platonic-identifiability/spec.md) defines an exact CPU-sized finite-world study:

1. Use 64 equally likely states and rank-two centered, whitened representations.
2. Compare same-state positive pairs, represented by the identity transition kernel. Retain multiple exact global minimizers; measure their subspace separation.
3. Compare two modalities with the same nontrivial positive kernel and a positive eigengap at rank two. Compare their projectors, not raw eigenvector coordinates.
4. Perturb one modality's valid kernel while preserving the uniform state marginal. Record the perturbation and both eigengaps.
5. Use normalized rank-two projector distance as the primary measure; report orthogonal Procrustes residual, centered Gram CKA, and mKNN at fixed k/m as secondary measures.
6. For each statistic, compare with 10,000 deterministic state-correspondence permutations using seed 20261203 that preserve each modality's marginal embedding distribution. The identity-kernel condition should include two disjoint Hadamard rank-two minimizers with projector distance 1; the shared-kernel condition should yield projector distance 0 up to numerical tolerance. Do not assume mismatch distance changes monotonically when eigenspaces cross.

Use the normalized 64-state Walsh-Hadamard basis with its constant column removed. Assign lambda_j = 1/(20j), j = 1,...,63, to form W = 11ᵀ/64 + U diag(lambda) Uᵀ; the eigenvalue sum below one makes every entry positive. A second kernel uses the same spectrum cyclically reassigned so its top rank-two subspace is different. Sweep convex mixtures at alpha = 0, 0.1, ..., 1.0. Freeze tolerances and permutation seed before implementation. A zero or numerically unresolved eigengap is reported as non-identifiability for that condition. The first study excludes lossy observation channels because those need a separate observation-level operator design.

## What this work does not establish

- No local finite-state experiment or neural JEPA fit has been run.
- This is not a reproduction of the 2026 JEPA paper.
- It does not prove or disprove universal PRH or tell us that any learned model has a Platonic representation.
- It does not address whether the current visual JEPA in Notebook 22 learns or uses better action-relevant features.
- The deterministic CUDA backward failure documented by stacked PR #7 is a separate learned-model execution blocker.

## Sources

- Huh, Cheung, Wang, Isola (2024), [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html).
- Balestriero, LeCun (2026), [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302), arXiv preprint.
- Li (2026), [Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous](https://arxiv.org/abs/2611.16182), arXiv preprint.
- Shi, Han, Li, Thompson, Hernández-Lobato (2026), [From Plato to Aristotle: Toward a General Theory of Representation Hypotheses](https://arxiv.org/abs/2610.20286), arXiv preprint.
- Ciernik et al. (2025), [Objective drives the consistency of representational similarity across datasets](https://proceedings.mlr.press/v267/ciernik25a.html), ICML 2025.
