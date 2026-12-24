# Active tutorial runtime security maintenance — convergence

**Date**: 2026-12-24  
**Status**: Draft; CPU verification complete, target-device and interactive
kernel checks pending.

## Constitution review

The maintainer approved using the latest compatible stable active Python while
preserving frozen research. The constitution update changes only the current
runtime constraint (CPython 3.11.5–3.14 and historical revision boundary) and
version/date, from 2.0.0 to 3.0.0. This is a backwards-incompatible support
change, not a wording correction; the five core principles and original
ratification date are retained. The repository's constitution-template resolver
succeeded, there are no registered constitution extension hooks, and the
temporary Sync Impact Report was reviewed and removed before commit. No prior
research spec, notebook, protocol, evidence, or checkpoint reference was edited.

## Locked security findings

Targeted resolution keeps the recorded PyTorch trio exactly at torch 2.10.0,
torchvision 0.25.0 and torchcodec 0.10.0; CPU and CUDA index choices remain
unchanged. It resolves certifi 2026.11.20, filelock 4.7.0, Pillow 13.0.0,
setuptools 84.2.1, Soup Sieve 4.1.6, Tornado 6.6.2, and optional Transformers
5.27.1. The Transformers update also resolved the required kernels 0.19.3,
Hugging Face Hub 2.8.0, hf-xet 1.8.2, and tomlkit 0.15.3.

The updated universal lock has 158 package entries. An [OSV](https://osv.dev/)
batch query across 155 distinct registry package/version combinations (normalizing
the Torch CPU wheel local suffix for advisory matching) matched only three
records in two packages:

| Package | Advisory | Treatment |
| --- | --- | --- |
| Pillow 13.0.0 | [CVE-2026-137940](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) | Moderate ImageMath integer divide/modulo crash; no released fix confirmed. No direct ImageMath use found in tutorial code search. Retain patched Pillow 13 for the earlier critical memory corruption fixes; use trusted image input. |
| Torch 2.10.0 | [CVE-2025-3000](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) | Local TorchScript issue; fixed in 2.13.0. Separate reviewed compatible Torch-family/runtime upgrade. |
| Torch 2.10.0 | [CVE-2026-4538](https://osv.dev/vulnerability/PYSEC-2026-139) | Local PT2 deserialization; OSV/PyPA record rates high, while [GitHub](https://github.com/advisories/GHSA-33x2-ppm4-v46v) labels it unreviewed moderate. No confirmed patched release in that advisory. Do not load untrusted models or checkpoints. |

The prior critical Certifi and Pillow, Filelock, and remaining fixable
[setuptools](https://github.com/advisories/GHSA-xmj3-9gf7-h52w),
[Soup Sieve](https://github.com/advisories/GHSA-mmhr-3c5m-f64f),
[Tornado](https://github.com/advisories/GHSA-5cjw-f85j-cv6r), and optional
[Transformers](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) version matches
no longer appear in this lock scan. It is not a security-clean or exhaustive
runtime audit; keep the notebook server on loopback and do not expose the optional
Transformers serving command to untrusted clients.

## Verification evidence

- Actual isolated Linux x86_64 CPython 3.14.11, uv 0.13.15: `uv lock --check`
  and `uv sync --locked --all-extras --python 3.14.11` passed (147 installed).
  `uv pip check` reported all 147 packages compatible.
- Native Windows x64 wheel plan: `uv sync --locked --all-extras --python
  3.14.11 --python-platform x86_64-pc-windows-msvc --no-install-project
  --no-build --dry-run` resolved 146 dependencies without building. This is
  not execution on Windows.
- `python -m unittest discover -s tests -q`: 24/24 passed.
- `python scripts/validate_episode_evidence.py`: both retained 300-row Notebook
  20/21 datasets passed integrity, grouping and pairing checks; this does not
  regenerate scientific outcomes.
- Wheel and sdist successfully built. JupyterLab CLI version 4.6.4 ran.
- Torch, torchvision and torchcodec imported; offline randomly initialized
  tiny BERT AutoModel forward returned finite expected-shaped output,
  AutoTokenizer import succeeded. Pillow PNG round-trip, cv2 and einops passed.
  No external model, dataset or checkpoint download.
- All 14 Notebook 01 code cells executed directly on CPU, including the default
  1500-epoch tiny teaching demonstration; no notebook file or scientific
  result was changed. This is execution evidence only, not a research result.
- Actual Jupyter kernel startup over both TCP and IPC failed in this cloud
  environment due to sandbox interface/socket restrictions. Interactive lab
  execution and authenticated HTTP path are pending; the direct code-cell
  smoke is not a substitute for those checks.
- Ruff reported the same two pre-existing import-sort findings in
  `src/jepa_tutorial/__init__.py` and
  `src/planning/demo_planning_cartpole.py`; neither file changed.
- Git diff confirms the unchanged Torch trio, CUDA override, historical
  specifications, notebooks, protocols and evidence; diff whitespace passed.

## Remaining gates

Do not merge this draft before the target Windows CPU and WSL/Linux CUDA
3.14 runtime and bounded synthetic smoke are checked. Native Windows CUDA
torchcodec 0.10.0+cu128 wheels are absent, so do not claim native Windows CUDA
compatibility for the complete trio. Do not run frozen v1–v4 experiments
against this active tutorial lock. A future study requires a separately
reviewed protocol and compatible Torch-family/CUDA/CPython environment.
