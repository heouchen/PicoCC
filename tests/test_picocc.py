"""Smoke tests verifying migrated PicoCC-Micro (38,142 params, 28.72M FLOPs) and PicoCC-Full (252,966) checkpoints."""

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from picocc import load_picocc_model


@pytest.mark.parametrize(
    "variant,expected_params",
    [
        ("picocc_micro", 38142),
        ("picocc_full", 252966),
    ],
)
def test_migrated_checkpoints_load_with_exact_param_count(variant, expected_params):
    for task in ("cube_plus", "nus8", "gehler_shi"):
        runner = load_picocc_model(variant=variant, task=task)
        assert runner.num_parameters == expected_params
        assert (runner.checkpoint_dir / "predictions.csv").exists()
        assert (runner.checkpoint_dir / "result.json").exists()


def test_picocc_micro_flops_under_30m():
    from colornet.models import build_model
    from colornet.models.tiny_compression import compress_duplicate_edge

    runner = load_picocc_model(variant="picocc_micro", task="cube_plus")
    m = compress_duplicate_edge(build_model("tinyunet", device="cpu", **runner.config.model_kwargs)).eval()
    N = torch.zeros(1, 5, 64, 64)
    mN = torch.zeros(1, 1, 8, 64, 64)
    cm1 = torch.eye(3).reshape(1, 9)
    cm2 = torch.eye(3).reshape(1, 9)
    img = torch.rand(1, 3, 384, 384)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            m(N, mN, cm1, cm2, image_rgb=img)
    total_flops_m = fc.get_total_flops() / 1e6
    assert total_flops_m < 30.0, f"Expected <30M FLOPs, got {total_flops_m:.2f}M"
