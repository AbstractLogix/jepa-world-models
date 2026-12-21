# Deterministic visual amendment v4

## Purpose

Allow the supervised visual positive-control study to execute with deterministic CUDA algorithms. The v3 run stopped in adaptive average pooling backward before completing an optimizer update. The v3 record remains frozen.

## Acceptance criteria

1. The fixed 6 by 16 feature map is reduced to 3 by 8 using non-overlapping 2 by 2 averages. CPU tests compare forward values and gradients against the v3 operation.
2. Both neural model types pass a deterministic forward/backward preflight on the selected CUDA device before study data or evidence is created. The preflight performs no optimizer updates and enforces the existing memory limit.
3. Validation and held-out stages require CUDA. A CPU preflight is available for development tests only.
4. The v3 seeds, data splits, model heads, losses, gates, budgets and held-out restrictions remain unchanged. Versioned v4 evidence and hashes are separate.
5. No study outcome is claimed until the amended protocol is reviewed and run on CUDA.
