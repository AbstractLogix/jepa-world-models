# Supervised visual positive control v4

## Amendment and evidence boundary

The v3 validation stopped at CUDA backward because `adaptive_avg_pool2d_backward_cuda` has no deterministic implementation in the recorded environment. The data-path checks passed for all three seeds. No optimizer update completed, one fit failed and fourteen were not run. The frozen v3 protocol, lock and evidence remain unchanged.

This amendment replaces the encoder's 6 × 16 to 3 × 8 adaptive average pooling with a fixed non-overlapping 2 × 2 mean. The input is always resized to 48 × 128 and the three stride-two convolutions produce the required feature map. Each output averages the same four values as v3. Parameter names, initialization and model heads are preserved. Floating-point reduction order may differ.

## Study controls

The [v3 protocol](visual-jepa-supervised-positive-control-v3.md) supplies the unchanged data and model seeds, episode splits, objectives, baselines, validation contexts, thresholds, resource limits and held-out gate. Seed derivation retains the v3 version key so the same contexts, action permutation and training orders are used. All evidence and checkpoints use the v4 namespace.

Before creating study data or evidence, the runner requires CUDA and checks repeatable, finite forward and backward passes for both neural model types using a synthetic batch of 256. It enables deterministic algorithms, disables cuDNN benchmarking and checks the 2 GiB allocated-memory limit. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before starting. No optimizer update occurs during preflight. A CPU preflight is available only for development checks. A failed preflight stops the study.

The protocol and implementation are hashed before fitting. The original v3 gate remains in force. No held-out data is generated unless the v4 validation gate opens. Existing output and evidence are never overwritten. Transient study files remain under `/mnt/e/` and within the 5 GiB limit.

## Commands

From the repository root, with the CUDA environment installed as described in `requirements-torch.txt`:

```sh
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/run_visual_jepa_supervised_positive_control_v4.py preflight
python scripts/run_visual_jepa_supervised_positive_control_v4.py lock
python scripts/run_visual_jepa_supervised_positive_control_v4.py validation
```

Run `heldout` only if validation opens the gate. Use `preflight --cpu` for development checks. The CUDA preflight and full study still require verification on a CUDA host. No v4 result is reported by this amendment.
