"""CPU equivalence and device-gate tests for the v4 amendment."""

import os
import unittest
from unittest.mock import patch

import torch

from jepa_tutorial.deterministic_visual_v4 import (
    DeterministicSupervisedVisualDynamics,
    DeterministicVisualStateEstimator,
    FixedSpatialAverage,
    deterministic_preflight,
    require_study_cuda,
)
from jepa_tutorial.supervised_visual_v3 import SupervisedVisualDynamics, VisualStateEstimator


class FixedSpatialAverageTests(unittest.TestCase):
    def test_matches_adaptive_pool_forward_and_backward(self) -> None:
        torch.manual_seed(11)
        x = torch.randn(2, 64, 6, 16, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        original = torch.nn.functional.adaptive_avg_pool2d(x, (3, 8))
        amended = FixedSpatialAverage()(y)
        torch.testing.assert_close(original, amended, rtol=1e-6, atol=1e-6)
        weights = torch.randn_like(original)
        original.backward(weights)
        amended.backward(weights)
        torch.testing.assert_close(x.grad, y.grad, rtol=1e-6, atol=1e-6)

    def test_rejects_unexpected_shape(self) -> None:
        with self.assertRaises(ValueError):
            FixedSpatialAverage()(torch.zeros(1, 64, 7, 16))

    def test_model_initialization_and_outputs_match_v3(self) -> None:
        for original_type, amended_type in (
            (VisualStateEstimator, DeterministicVisualStateEstimator),
            (SupervisedVisualDynamics, DeterministicSupervisedVisualDynamics),
        ):
            with self.subTest(model=original_type.__name__):
                torch.manual_seed(12)
                original = original_type()
                torch.manual_seed(12)
                amended = amended_type()
                for name, value in original.state_dict().items():
                    self.assertTrue(torch.equal(value, amended.state_dict()[name]), name)
                context = torch.rand(2, 6, 48, 128)
                actions = torch.rand(2, 1)
                a = (
                    original(context)
                    if original_type is VisualStateEstimator
                    else original(context, actions)
                )
                b = (
                    amended(context)
                    if original_type is VisualStateEstimator
                    else amended(context, actions)
                )
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
                a.sum().backward()
                b.sum().backward()
                for p, q in zip(original.parameters(), amended.parameters(), strict=True):
                    torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6)

    def test_cpu_preflight_has_no_optimizer_updates(self) -> None:
        result = deterministic_preflight(torch.device("cpu"))
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(len(result["models"]), 2)

    def test_study_rejects_cpu_and_missing_cuda(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
            require_study_cuda(prefer_cuda=False)
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                require_study_cuda()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device unavailable")
    def test_cuda_preflight(self) -> None:
        with patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
            result = deterministic_preflight(require_study_cuda())
        self.assertEqual(result["optimizer_updates"], 0)


if __name__ == "__main__":
    unittest.main()
