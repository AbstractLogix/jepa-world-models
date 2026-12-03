# Data Model: Finite-World JEPA Identifiability Study

## World

- **State count**: 64 finite states.
- **State marginal**: uniform over the states.
- **Representation rank**: k = 2.
- **Pair kernel**: a symmetric, row-stochastic 64-by-64 matrix W; positive-pair joint distribution is uniform state mass times W.
- **Centered state basis**: an orthonormal basis for the 63-dimensional space orthogonal to the constant vector.

## Pair-kernel conditions

1. **Same-state**: W is the identity. This is the non-identifiability control for hard whitening.
2. **Shared informative kernel**: use the same W for both modalities, with positive decreasing centered eigenvalues and a positive gap between the second and third eigenvalues. Construct W as the uniform kernel plus a centered spectral perturbation whose eigenvalue sum is less than one, preserving nonnegative entries.
3. **Kernel mismatch**: preserve the uniform state marginal and perturb one modality's valid kernel toward a second valid kernel with a different top-k eigenspace. Record the perturbation fraction and both eigengaps.

The exact matrix values, basis convention, tolerances, and deterministic seed must be frozen before implementation. If a proposed matrix has negative transition entries or a nonpositive gap where a gap is required, reject that condition and record the reason.

## Solution record

For each condition and modality, record:

- condition identifier and matrix digest;
- selected rank and sorted centered eigenvalues;
- eigengap at rank k;
- the selected rank-k projector;
- exact optimum or minimized objective value;
- numerical tolerance and solver/version metadata.

The same-state condition must retain at least two distinct exact global minimizers. The shared-kernel condition must compare projectors rather than arbitrary eigenvector frames.

## Metric record

- **Primary**: normalized projector distance, ||P_A - P_B||_F / sqrt(2k), in [0, 1].
- **Secondary frame metric**: orthogonal Procrustes residual over the paired finite states.
- **Secondary global geometry**: linear CKA of centered Gram matrices.
- **Secondary local geometry**: mutual k-nearest-neighbor overlap on nested evaluation subsets, with k divided by subset size fixed at 1/8.
- **Chance baseline**: deterministic permutations of state correspondence that preserve each modality's marginal embedding distribution; recompute each metric under the same sample-size and preprocessing settings.

Report exact population values separately from finite-subset metrics. A chance baseline is metric-specific; do not compare raw values across different metrics as if they shared one scale.

## Observation-channel extension

Lossy views, modality-specific nuisance, and a second observation-level kernel are outside the primary condition set. A later extension may define finite channels and their conditional-expectation operators after the state-kernel control is verified. It must not reuse the injective-rendering theorem labels for a lossy channel.
