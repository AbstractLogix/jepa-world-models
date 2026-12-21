# Amendment review

## Findings

- The recorded v3 failure occurred in adaptive average pooling during CUDA backward. The original v3 protocol and source hashes were checked against the frozen lock and matched.
- For a 6 × 16 feature map and a 3 × 8 output, adaptive pooling uses disjoint 2 × 2 windows. The new reshape and mean use the same windows. CPU tests compare both outputs and input gradients. Full-model tests also compare initial weights, outputs and parameter gradients.
- The v4 model subclasses preserve the v3 parameter names, shapes and initialization. The original seed key is retained for matched contexts, training order and action shuffling.
- The runner requires a CUDA forward/backward preflight before generating study data. The synthetic batch uses the training batch size and checks repeatability, finite gradients and allocated memory. CPU fallback is rejected for study stages.
- The new runner, validator, protocol and lock use a separate v4 namespace. The held-out gate and resource limits are retained.

## Verification and limits

CPU equivalence and preflight tests passed. Ruff checks passed. The CUDA test was skipped because this environment has no CUDA device. The amended CUDA operation, GPU memory usage and full study remain unverified. The amendment reports no new study outcome. Review the CUDA preflight on the target device before starting the bounded study.
