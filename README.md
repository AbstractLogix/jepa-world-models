# JEPA World Models Tutorial

**From predictive representations to action selection.** This course uses runnable notebooks to teach JEPA ideas, explore recent research, and measure what a model can and cannot do.

[Start learning](CURRICULUM_GUIDE.md) · [Browse lessons](docs/CURRICULUM_COVERAGE.md) · [Read the research case study](docs/portfolio/CASE_STUDY.md) · [Explore the research roadmap](docs/ROADMAP.md) · [Read the reproduction matrix](docs/REPRODUCTION_MATRIX.md)

This repository has 22 notebooks. It separates paper-reported results from local measurements and teaching analogies. A toy result is never presented as a paper reproduction.

## Learning path

The core path moves from representation learning to planning, then asks whether those predictions help a policy choose actions.

```mermaid
flowchart LR
    A["01 · Intuition"] --> B["02–03 · Representation learning"]
    B --> C["05–06 · Latent planning"]
    C --> D["14, 16, 17, 20, 21 · Decision evaluation"]
    E["Optional research lessons · 09–22"] -. "extend the path" .-> B
    E -.-> C
```

| Step | Notebook | What you will learn |
| --- | --- | --- |
| 1 | [01 · Intuition](notebooks/01_intuition.ipynb) | See how predictive learning works and how collapse can occur. |
| 2 | [02 · LeJEPA](notebooks/02_lejepa_from_scratch.ipynb) and [03 · Rectified LpJEPA](notebooks/03_rectified_lpjepa.ipynb) | Train small models and compare representation objectives. |
| 3 | [05 · Value-guided planning](notebooks/05_value_guided_planning.ipynb) and [06 · Gradient-based planning](notebooks/06_gradient_based_planning.ipynb) | Use learned representations to plan actions in a small control task. |
| 4 | [14 · Decision usefulness](notebooks/14_decision_usefulness.ipynb), [16 · Action-conditioned planning](notebooks/16_action_conditioned_video_planning.ipynb), [17 · Uncertainty](notebooks/17_model_uncertainty_planning.ipynb), [20 · Policy-noise planning](notebooks/20_policy_noise_planning.ipynb), [21 · Sampling-based planning](notebooks/21_sampling_based_planning.ipynb), and [22 · Visual JEPA decisions](notebooks/22_visual_jepa_decision_usefulness.ipynb) | Measure prediction, action ranking, uncertainty, and decision outcomes. Notebook 22 completed a five-seed CUDA study after its validation gate passed. Uniform-start JEPA CEM succeeded on 0/100 starts; momentum-prior JEPA CEM and its direct visual-momentum baseline succeeded on all tested starts. The result shows that the prior matters; it does not establish an added JEPA benefit. |

The [curriculum guide](CURRICULUM_GUIDE.md) gives a teaching sequence. The [coverage map](docs/CURRICULUM_COVERAGE.md) lists every notebook, its evidence, and its limits.

## A result worth studying

In Notebook 14's MountainCar study, learned-model MPC reached the goal on 0 of 20 starts. A direct policy reached it on all 20. This is a local state-based result, not a JEPA or paper result. It shows why a good prediction score alone does not prove that a model helps with decisions. Read the [full report](docs/reproductions/decision-usefulness.md).

## Install and run

The active tutorial recommends Python 3.14.11 (the newest stable release compatible with the pinned PyTorch family) and [uv](https://docs.astral.sh/uv/). The dependency range is CPython 3.11.5–3.14; the minimum patch release allows the patched Soup Sieve dependency. Python 3.15 is not yet supported by the retained Torch-family wheels. Historical experiment environments remain pinned to their recorded revisions; do not use this updated tutorial lock to rerun a frozen protocol without a reviewed amendment.

```bash
uv python install 3.14.11
uv sync --locked
uv pip install -r requirements-torch.txt  # optional CUDA 12.8 on Linux/WSL
uv run --no-sync jupyter lab
```

See the [active runtime validation guide](docs/ACTIVE_RUNTIME_VALIDATION.md) for CPU checks, verified Linux/WSL CUDA setup (including shared FFmpeg and NPP libraries), and the boundary between runtime smoke tests and frozen research environments.

The lock uses CPU PyTorch wheels by default. For the complete CUDA 12.8 override, use Linux or WSL: the pinned torchcodec CUDA wheel is not distributed for native Windows. Install the matching CUDA wheels after `uv sync --locked`. For native Windows, use the CPU wheel setup; target-device CPU tests and a real kernel passed on the December 24 candidate, as documented in the guide. Open `notebooks/01_intuition.ipynb` first. Notebook 11 needs optional text-embedding dependencies. Select the extra before installing or replacing PyTorch:

```bash
uv sync --locked --extra vljepa
uv pip install -r requirements-torch.txt  # optional CUDA 12.8 override (Linux/WSL)
```

For CPU-only setup, use the locked CPU wheels and omit the CUDA install command. `uv sync --locked` restores those CPU wheels; on a GPU host, reapply the CUDA override after each sync; launch through `uv run --no-sync` to avoid an automatic CPU-wheel resync.

This project uses `uv` for Python environments and installs. If the system drive is low on space, set `UV_CACHE_DIR`, `UV_PROJECT_ENVIRONMENT`, and `JEPA_ASSETS_DIR` to folders on E: or D: before setup. Set `HF_HUB_CACHE`, `HF_ASSETS_CACHE`, and `TORCH_HOME` too if model downloads must stay on that drive. In WSL, for example:

```bash
export UV_CACHE_DIR=/mnt/e/codex-research/uv-cache
export UV_PROJECT_ENVIRONMENT=/mnt/e/codex-research/jepa-world-models-tutorial/.venv
export JEPA_ASSETS_DIR=/mnt/e/codex-research/jepa-world-models-assets
export HF_HUB_CACHE=/mnt/e/codex-research/huggingface/hub
export HF_ASSETS_CACHE=/mnt/e/codex-research/huggingface/assets
export TORCH_HOME=/mnt/e/codex-research/torch
mkdir -p "$JEPA_ASSETS_DIR" "$HF_HUB_CACHE" "$HF_ASSETS_CACHE" "$TORCH_HOME"
uv sync --locked
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" -r requirements-torch.txt
```

Replace `/mnt/e` with `/mnt/d` to use D:. For Windows PowerShell commands and path checks, see the [external-storage quickstart](specs/024-external-asset-storage/quickstart.md). The quickstart does not move existing files. Check the [coverage map](docs/CURRICULUM_COVERAGE.md) before a lesson that downloads assets.

Keep Jupyter local and only open trusted inputs and checkpoints; the current maintenance review records remaining upstream advisories and validation limits in the [runtime security convergence report](specs/033-active-runtime-security-maintenance/converge.md).

Some optional lessons download data or model weights. Notebook 09 uses an approximately 1.66 GB checkpoint, Notebook 11 uses about 300 MB of first-run assets, and Notebook 13 uses about 800 MB of dataset files. Check the [coverage map](docs/CURRICULUM_COVERAGE.md) before starting a lesson.

## Evidence and research

Each result has an explicit status:

- **Paper-reported** — stated by a cited source.
- **Locally measured** — produced by this repository under recorded conditions.
- **Illustrative** — a teaching example, not a paper result.
- **Not run** — no local execution evidence is available.

Use the [evaluation protocol](docs/EVALUATION_PROTOCOL.md) before making a comparison. The [research case study](docs/portfolio/CASE_STUDY.md) summarizes the strongest local findings and their limits. The [research roadmap](docs/ROADMAP.md) and [reproduction matrix](docs/REPRODUCTION_MATRIX.md) track current sources, planned lessons, resource needs, and open reproduction work. The full [documentation index](docs/index.md) links to reports and evidence records.

## Contribute

Contributions that improve a lesson, add a careful evaluation, or make the course easier to follow are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md). For a new lesson or research reproduction, use the project's [Spec Kit quickstart](specs/001-project-vision/quickstart.md).
