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

Use the normalized 64-state Walsh-Hadamard basis and remove its constant column to obtain U with 63 centered orthonormal columns. In the shared condition assign lambda_j = 1/(20j), j = 1,...,63, and set W = 11ᵀ/64 + U diag(lambda) Uᵀ. The eigenvalue sum is below one, so every entry is positive because each Walsh basis product has magnitude 1/64. The rank-two gap is lambda_2 - lambda_3. For the second valid kernel, cyclically reassign the same spectrum so its two largest centered eigenvalues belong to columns 3 and 4 instead of columns 1 and 2. Sweep the mismatch mixture alpha over {0, 0.1, ..., 1.0}. Reject any matrix that fails symmetry, row-sum, nonnegativity, marginal, or declared-gap checks. Freeze numerical tolerances and the deterministic seed before implementation.

## Solution record

For each condition and modality, record:

- condition identifier and matrix digest;
- selected rank and sorted centered eigenvalues;
- eigengap at rank k;
- the selected rank-k projector;
- exact optimum or minimized objective value;
- numerical tolerance and solver/version metadata.

For the same-state condition, use two disjoint pairs of centered Walsh columns as rank-two minimizers; they are exact global minimizers with normalized projector distance 1. For the shared-kernel condition, the two modalities must recover the same rank-two projector, with distance zero up to the frozen numerical tolerance. The mismatch sweep reports distances and gaps without assuming monotonicity across eigenspace crossings.

## Metric record

- **Primary**: normalized projector distance, ||P_A - P_B||_F / sqrt(2k), in [0, 1].
- **Secondary frame metric**: orthogonal Procrustes residual over the paired finite states.
- **Secondary global geometry**: linear CKA of centered Gram matrices.
- **Secondary local geometry**: mutual k-nearest-neighbor overlap on nested evaluation subsets, with k divided by subset size fixed at 1/8 on nested subsets of size 16, 32, and 64. Use a fixed deterministic state order and break distance ties by state ID.
- **Chance baseline**: 10,000 deterministic permutations of state correspondence using seed 20261203, that preserve each modality's marginal embedding distribution; recompute each metric under the same sample-size and preprocessing settings.

Report exact population values separately from finite-subset metrics. A chance baseline is metric-specific; do not compare raw values across different metrics as if they shared one scale.

## Observation-channel extension

Lossy views, modality-specific nuisance, and a second observation-level kernel are outside the primary condition set. A later extension may define finite channels and their conditional-expectation operators after the state-kernel control is verified. It must not reuse the injective-rendering theorem labels for a lossy channel.
