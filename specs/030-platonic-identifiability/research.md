# Research: JEPA Identifiability and the Platonic Representation Hypothesis

**Reviewed**: 2026-12-03  
**Feature**: [030-platonic-identifiability](spec.md)

## Source ledger

| Source | Status | Relevant result | Boundary |
| --- | --- | --- | --- |
| Huh, Cheung, Wang, and Isola, [Position: The Platonic Representation Hypothesis](https://proceedings.mlr.press/v235/huh24a.html), ICML 2024 | Peer-reviewed position paper | Argues that representations across models and modalities appear to converge toward a shared statistical model of reality; surveys empirical evidence and proposed explanations. | A position paper and empirical synthesis, not a universal representation theorem. |
| Balestriero and LeCun, [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302), posted 2026-10-29 | arXiv preprint | Proves a conditional population theorem for separately trained JEPAs: shared positive-pair distributions and minimizers unique up to rotation imply shared representations up to rotation. Its analysis identifies injective finite-world renderings and a spectral gap as sufficient idealized conditions for the uniqueness premise. | The paper states that the theorem is a population result over a finite world with injective renderings and matched marginals; real modalities are lossy and finite-sample training depends on model inductive bias. It does not by itself prove that arbitrary neural JEPA training converges to one representation. |
| Li, [Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous](https://arxiv.org/abs/2611.16182), posted 2026-11-12 | arXiv preprint critique | For the hard-whitening population objective, the note argues that same-state positive pairs induce an identity world kernel. In the stated rank range this leaves many centered, whitened global minimizers, so the uniqueness or eigengap premise fails. | A targeted mathematical critique of one objective and its same-state limit, not a general disproof of the JEPA theorem or PRH. It also notes that some motivating experiments use lossy captions and therefore leave the theorem's injective-rendering premise. |
| Shi, Han, Li, Thompson, and Hernández-Lobato, [From Plato to Aristotle: Toward a General Theory of Representation Hypotheses](https://arxiv.org/abs/2610.20286), posted 2026-10-14 | arXiv preprint | Formalizes a hierarchy of alignment criteria and shows that neighbor overlap, spanning-tree structure, and distance or CKA agreement can support different conclusions. Its analysis highlights sensitivity to calibration, evaluation-set size, layer aggregation, and whether mKNN holds k fixed or scales k with sample count. | Some results concern idealized models; the authors say their learning results are tested in the theoretical models and CIFAR-5m networks, while tests on pretrained models remain future work. The conclusions are about studied metrics and protocols, not a final universal verdict on PRH. |
| Ciernik et al., [Objective drives the consistency of representational similarity across datasets](https://proceedings.mlr.press/v267/ciernik25a.html), ICML 2025 | Peer-reviewed conference paper | Finds that training objective affects how consistently visual representations preserve pairwise similarity structure across datasets. | This is evidence that objective and dataset matter to similarity measurements; it does not test the JEPA theorem or establish shared world geometry across every model family. |

## Synthesis

The original PRH is a useful hypothesis about convergence, but evidence for one observable relation is not evidence for every stronger notion of shared representation. In particular, nearest-neighbor agreement, distance-matrix agreement, and coordinate-level equality are different claims.

The JEPA theorem supplies a precise conditional result. Its positive pairs must encode common world structure across modalities, and its minimizer-uniqueness premise needs structure such as a spectral gap in the analyzed population objective. The theorem's stated idealization does not match arbitrary real modalities or finite optimization.

Li's preprint identifies a sharp boundary worth testing: when positives are exactly same-state pairs in the hard-whitening population limit, the induced kernel is the identity and the objective need not select one rank-k state subspace. This does not show that all JEPA objectives are non-identifying. It does show that “same state” alone is not sufficient evidence for a unique common geometry under that objective.

The broader alignment-criteria analysis adds a measurement caution. A global metric, a local-neighborhood metric, and their calibrated versions can disagree; neighborhood overlap also depends on the scale k/m. Therefore, an experiment should name a primary mathematical target, report secondary metrics separately, and calibrate each statistic against a null that preserves the individual representation marginals.

The 2025 objective comparison reinforces that representation similarity depends on training objectives and datasets. The project should treat shared geometry as a question with explicit conditions, rather than assume it follows automatically from model scale or capability.

## Assumption ledger for the JEPA theorem

| Assumption | Role in the claim | What the proposed control can test | What it cannot establish |
| --- | --- | --- | --- |
| Finite latent world with a declared state distribution | Defines the population objective | Exact state and pair-kernel algebra | Adequacy of a finite world for natural data |
| Modality renderings are injective in the theorem setting | Lets an observation preserve state identity | Keep state-level tests separate from lossy-channel extensions | That text, images, video, or sensors are injective in practice |
| Modalities share the relevant positive-pair distribution | Makes their population objectives target the same relation | Shared-kernel and deliberately mismatched-kernel conditions | That collected web or video positives really share the intended state relation |
| Centering and whitening prevent collapse | Constrains the candidate solution class | Exact population constraints | That a neural optimizer reaches the constrained global optimum |
| A nonzero eigengap or uniqueness-up-to-rotation condition | Identifies a top-k subspace or representation orbit | Compare identity-kernel degeneracy to a shared kernel with a gap | Finite-sample generalization or robustness in trained models |
| Alignment is evaluated under a declared criterion | Determines what “same representation” means operationally | Compare subspace, frame, global-geometry, and local-neighborhood outcomes | A criterion-independent notion of semantic equivalence |

## Research decision

Proceed with the exact 64-state, rank-two CPU objective control described in [data-model.md](data-model.md). First compare an identity same-state kernel with one shared informative kernel having a declared eigengap; then introduce a same-marginal kernel mismatch. The primary result is the distance between rank-two projectors of exact global solutions. Report Procrustes residual, centered Gram CKA, and mKNN at fixed k/m as secondary diagnostics, each with a correspondence-permutation null.

This is a mathematical control for identifiability assumptions. It is not a learned JEPA experiment, a reproduction, or evidence that neural models either do or do not converge. Its execution and result report remain open under project tasks T097-T098.
