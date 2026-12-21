"""Fixed spatial averaging and device preflight for the v4 visual study."""

from __future__ import annotations

import os

import torch
from torch import nn

from .action_conditioned_visual import EMBEDDING_DIM
from .supervised_visual_v3 import SupervisedVisualDynamics, VisualStateEstimator

V4_VERSION = "visual-jepa-supervised-positive-control-v4"
GPU_MEMORY_LIMIT_MIB = 2048.0


class FixedSpatialAverage(nn.Module):
    """Average each non-overlapping 2 by 2 region of the 6 by 16 feature map."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4 or features.shape[-2:] != (6, 16):
            raise ValueError("expected a [batch, channels, 6, 16] feature map")
        batch, channels = features.shape[:2]
        return features.reshape(batch, channels, 3, 2, 8, 2).mean(dim=(3, 5))


class DeterministicVisualStateEstimator(VisualStateEstimator):
    def __init__(self, embedding_dim: int = EMBEDDING_DIM) -> None:
        super().__init__(embedding_dim)
        self.encoder.features[6] = FixedSpatialAverage()


class DeterministicSupervisedVisualDynamics(SupervisedVisualDynamics):
    def __init__(self, embedding_dim: int = EMBEDDING_DIM) -> None:
        super().__init__(embedding_dim)
        self.encoder.features[6] = FixedSpatialAverage()


def require_study_cuda(*, prefer_cuda: bool = True) -> torch.device:
    """Reject CPU fallback for actual study stages."""
    if not prefer_cuda or not torch.cuda.is_available():
        raise RuntimeError("the v4 study requires CUDA; use CPU only for preflight tests")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("set CUBLAS_WORKSPACE_CONFIG before starting the study")
    return torch.device("cuda")


def deterministic_preflight(device: torch.device) -> dict[str, object]:
    """Check repeatable forward/backward passes without fitting or opening study data."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    batch = 256 if device.type == "cuda" else 2
    if device.type == "cuda":
        require_study_cuda()
        torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator(device="cpu").manual_seed(1234)
    context = torch.rand((batch, 6, 48, 128), generator=generator).to(device)
    actions = torch.rand((batch, 1), generator=generator).to(device)
    checked = []
    for model_type in (DeterministicVisualStateEstimator, DeterministicSupervisedVisualDynamics):
        torch.manual_seed(1234)
        model = model_type().to(device)
        previous = None
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            output = (
                model(context)
                if model_type is DeterministicVisualStateEstimator
                else model(context, actions)
            )
            output.square().mean().backward()
            values = [output.detach().cpu().clone()]
            for parameter in model.parameters():
                if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                    raise RuntimeError("preflight produced a missing or non-finite gradient")
                values.append(parameter.grad.detach().cpu().clone())
            if not all(bool(torch.isfinite(value).all()) for value in values):
                raise RuntimeError("preflight produced non-finite output")
            if previous is not None and not all(
                torch.equal(a, b) for a, b in zip(previous, values, strict=True)
            ):
                raise RuntimeError("preflight forward/backward was not repeatable")
            previous = values
        checked.append(model_type.__name__)
        del model
    peak = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / (1024**2)
        if peak > GPU_MEMORY_LIMIT_MIB:
            raise RuntimeError(f"preflight exceeded GPU memory limit: {peak:.1f} MiB")
    return {
        "device": str(device),
        "batch_size": batch,
        "models": checked,
        "peak_memory_mib": peak,
        "optimizer_updates": 0,
    }
