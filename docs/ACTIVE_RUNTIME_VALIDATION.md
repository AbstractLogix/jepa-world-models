# Active tutorial CPU and CUDA setup

This guide describes the **active tutorial** based on security remediation PR #12. It is not the frozen environment of any retained scientific result. For archived runs, check out the recorded revision, use its pinned requirements and protocol, and do not silently substitute this newer environment. Do not load untrusted checkpoints. Keep Jupyter local.

## CPU (Linux, WSL, native Windows)

The active stable default is CPython 3.14.11 (pinned Torch-family wheels do not yet support 3.15). With uv installed:

```sh
uv python install 3.14.11
uv sync --locked --python 3.14.11 --extra dev
uv run --no-sync python -m unittest discover -s tests -q
uv run --no-sync python scripts/smoke_notebooks.py
uv run --no-sync jupyter lab
```

These commands work in Bash and PowerShell. The smoke runner starts a real fresh Jupyter kernel for each of lessons 01, 15, and 18 in a temporary directory. Lesson 01 uses a one-epoch in-memory copy (not a changed notebook). No dataset/model downloads or new scientific claims; all source notebooks remain untouched.

## CUDA on Linux / Windows with WSL2

Native Windows is supported for the locked **CPU** runtime, but the complete CUDA trio requires Linux/WSL: the retained TorchCodec CUDA wheel is not distributed for native Windows. On Windows use WSL2 with Ubuntu 24.04 and an NVIDIA Windows driver supporting CUDA in WSL. Verify `nvidia-smi` inside WSL before proceeding. Do not install a Linux NVIDIA display driver into WSL. Use a disposable checkout and project virtual environment; the multi-GB wheel/cache downloads need sufficient disk space.

From the repository root in Linux/WSL Bash:

```sh
uv python install 3.14.11
uv sync --locked --python 3.14.11 --extra dev
uv pip install -r requirements-torch.txt
# The CUDA override needs native NPP; this exact PyPI wheel was verified.
uv pip install --index-url https://pypi.org/simple nvidia-npp-cu12==12.4.1.87
```

`requirements-torch.txt` specifies Torch 2.10.0+cu128, TorchVision 0.25.0+cu128 and TorchCodec 0.10.0+cu128. The PyPI NPP 12.4.1.87 Linux x86-64 wheel (`nvidia_npp_cu12-12.4.1.87-py3-none-manylinux_2_27_x86_64.whl`) had SHA-256 `a586435420f08a804ebe83c09f2757d53fdee65364f2129e36d7476ab66c6197`. Verify using that hash for an exact-artifact install; NPP is an additional CUDA-runtime dependency, not part of the CPU lock. A compatible native NPP installation may already provide these libraries. The TorchCodec wheel does **not** bundle all FFmpeg and NPP native libraries.

For Ubuntu 24.04, use the distro's shared FFmpeg 6.1 libraries (`libavcodec60`, `libavformat60`, `libavutil58`, `libavdevice60`, `libavfilter9`, `libswscale7`, `libswresample4` and dependencies). The December 24 verification used FFmpeg 6.1.1-3ubuntu5; prefer supported distro security patch releases when available. On a machine you administer, install FFmpeg through the distro package manager; this needs administrator consent and should not be done automatically by CI. An isolated alternative is to extract signed distro packages plus dependency closure into a scratch prefix (not install globally), then add its library directories to the path; ensure the version/ABI matches the distro. Do not copy system libraries from random sources.

```sh
# Include NVIDIA wheel library directories so TorchCodec can load NPP and peers.
SITE=$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
NVIDIA_LIBS=$(find "$SITE/nvidia" -type d -name lib -print | paste -sd: -)
export LD_LIBRARY_PATH="$SITE/torch/lib:$NVIDIA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# On WSL also include /usr/lib/wsl/lib if not already found by ldconfig.
# If using isolated FFmpeg, prepend its actual shared-library directories.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Fail closed on missing native libraries, wrong wheels, or CPU fallback. Check the actual entrypoints:

```sh
uv run --no-sync python - <<'PY'
import torch, torchvision, torchcodec
from torchcodec.encoders import VideoEncoder
from torchcodec.decoders import VideoDecoder
assert torch.__version__ == "2.10.0+cu128"
assert torchvision.__version__ == "0.25.0+cu128"
assert torchcodec.__version__ == "0.10.0+cu128"
assert torch.cuda.is_available() and torch.version.cuda == "12.8"
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
x = torch.randn(8, 8, device="cuda", requires_grad=True)
x.square().mean().backward()
assert torch.isfinite(x.grad).all()
frames = torch.zeros(4, 3, 128, 128, dtype=torch.uint8)
video = VideoDecoder(VideoEncoder(frames, frame_rate=4).to_tensor("mp4", codec="libx264"), device="cuda")
assert video[0].device.type == "cuda"
assert video.cpu_fallback.status_known and not bool(video.cpu_fallback)
print("CUDA smoke: actual device and hardware decode (no CPU fallback)")
PY
uv run --no-sync jupyter lab
```

If loading fails with `libnppicc.so.12`, check NPP discovery; if the FFmpeg core cannot load, inspect its shared-library dependencies with `ldd` and resolve missing distro libraries. `uv sync --locked` restores CPU wheels; after any sync reapply the CUDA override and NPP if necessary. Use `uv run --no-sync` in this CUDA environment.

## Recorded target checks and scope

On December 24, exact PR #12 head `691c3c4a4028a99f9fd14926d89fe8b7f120f0b7` passed a bounded smoke on Windows/WSL2 Ubuntu 24.04, CPython 3.14.11, RTX 5070 (SM 12.0), CUDA 12.8, with the above Torch-family versions and isolated NPP/FFmpeg dependency closure: project-model forward/backward, deterministic fixed-window mean backward, torchvision CUDA NMS, and TorchCodec H.264 hardware decode with no CPU fallback. Native Windows CPU tests and a real Jupyter kernel also passed. This is **active-runtime compatibility evidence only**, not the v4 research preflight, benchmark reproduction or an amendment to the evidence lock. No historical scientific result was rerun.

The retained Pillow and Torch advisories in the [runtime security convergence report](../specs/033-active-runtime-security-maintenance/converge.md) still need their separate review; neither this guide nor CPU checks indicate a clean audit.

## Research next gate (not run)

[PR #11](https://github.com/AbstractLogix/jepa-world-models/pull/11) merged the reviewed v4 amendment into the stacked #7 branch, not main. Do not run that study on this active-tutorial branch. In the exact [v4 protocol](https://github.com/AbstractLogix/jepa-world-models/blob/1021d87f663131790ac4b8f1a3927442a1227e3f/docs/reproductions/protocols/visual-jepa-supervised-positive-control-v4.md) checkout, restore its recorded environment, verify locks/source hashes, then obtain owner-reviewed CUDA preflight using its actual runner and synthetic batch 256 under its deterministic and 2 GiB allocated-memory gates (no optimizer update). Only then lock and run bounded validation, keeping held-out closed until the frozen gate opens. If validation fails, publish failure/no result without threshold changes. Do not add a prior-only CEM or learned direct policy to the frozen study; preregister those controls and matched compute in a separate protocol before claiming planning value.

The external [paper reproduction matrix](REPRODUCTION_MATRIX.md) identifies a narrow official LpWM Push-T grid point as an existing candidate. Its prior CPU attempt was OOM-killed before an epoch, data-archive license metadata was absent, and no planner result exists. Before any restart, confirm artifact license/redistribution restrictions and source revision, dataset hash, budget, safe GPU memory plan, and exact per-arm seeds/configuration; preserve the matrix's current incomplete status. Do not start a new reproduction in this maintenance change.

Licensing: the metadata declares MIT, but the repository has no root LICENSE file. Obtain rights-holder confirmation and review third-party artifact terms before adding license text or redistributing assets.
