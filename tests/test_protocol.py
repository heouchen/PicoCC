from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from colornet.artifacts import read_json, write_json
from colornet.augmentation.calibration_pool import (
    CALIBRATION_SCOPE,
    require_same_calibration_resume,
)
from colornet.augmentation.cross_camera import (
    AUGMENTATION_CONTRACT,
    CrossCameraAugmentor,
)
from colornet.config import Config
from colornet.data.execution import EpochOrder, loader
from colornet import ops
from colornet.training.losses import illuminant_heatmap_loss


def test_held_camera_config_requires_named_frozen_task(tmp_path):
    cfg = read_json(Path(__file__).resolve().parents[1] / "configs/baseline.json")
    cfg.update(task="nus8_cs_Canon1DsMkIII", data_cache=str(tmp_path))
    write_json(tmp_path / "held.json", cfg)
    parsed = Config.load(tmp_path / "held.json")
    write_json(tmp_path / "membership.json", {"seed": 42, "tasks": []})
    with pytest.raises(ValueError, match="Frozen membership does not include task"):
        parsed.plan()
    cfg["task"] = "nus8_cs_unknown"
    write_json(tmp_path / "unknown.json", cfg)
    with pytest.raises(ValueError, match="Unknown baseline architecture or task"):
        Config.load(tmp_path / "unknown.json")


def test_heatmap_supervision_matches_tinyunet_readout_coordinates():
    size = 64
    bins = [(18, 42), (41, 13)]
    u, v = ops.from_coord_to_uv(size, *ops.get_uv_coord(size, device="cpu"))
    uv = torch.stack([torch.stack([u[0, i, j], v[0, i, j]]) for i, j in bins])
    truth = ops.uv_to_rgb(uv, tensor=True)
    logits = torch.zeros(len(bins), size, size, requires_grad=True)
    illuminant_heatmap_loss(logits, truth).backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.flatten(1).argmin(1).tolist() == [i * size + j for i, j in bins]


def test_epoch_order_retains_tail_and_uses_every_identity():
    members = [10, 20, 30, 40, 50]
    store = SimpleNamespace(tasks={"example": {"train_indices": members}})
    order = EpochOrder(store, "example")
    first = list(order)
    assert sorted(x[0] for x in first) == members
    assert sum(x[3] for x in first) == round(0.5 * len(members))
    assert first == list(order)
    order.epoch = 1
    assert list(order) != first
    batches = loader(members, 2, workers=0)
    assert [len(batch) for batch in batches] == [2, 2, 1]


def test_public_matrices_include_modules_without_source_images():
    cams = {
        c: {k: np.eye(3) * v for k in ("cm1", "cm2", "fm1", "fm2")}
        for c, v in (("source", 1), ("held", 2), ("calibration_only", 3))
    }
    aug = CrossCameraAugmentor(cams, ["source"])
    scene = {
        **cams["source"],
        "cm": np.eye(3),
        "fm": np.eye(3),
        "illuminant_color_raw": [1, 1, 1],
        "cct": 4000,
    }
    partners = set()
    for i in range(32):
        p = aug.parameters("x_sensorname_source.png", scene, epoch=0, presentation=i)
        for k in ("cm2", "fm1", "fm2"):
            np.testing.assert_array_equal(p["target_" + k], p["target_cm1"])
        partners.add(p["target_cm1"][0, 0])
    assert partners == {2, 3}
    with pytest.raises(ValueError):
        CrossCameraAugmentor({**cams, "held": {"cm1": np.eye(3)}}, ["source"])


def test_resume_requires_the_actual_full_calibration_list():
    modules = ["A", "B"]
    ok = dict(
        augmentation_contract=AUGMENTATION_CONTRACT,
        augmentation_calibration_scope=CALIBRATION_SCOPE,
        augmentation_calibration_modules=modules,
    )
    require_same_calibration_resume(ok, AUGMENTATION_CONTRACT, modules)
    for change in [
        {"augmentation_calibration_scope": "source_train_modules_only"},
        {"augmentation_calibration_modules": ["A"]},
    ]:
        with pytest.raises(ValueError):
            require_same_calibration_resume({**ok, **change}, AUGMENTATION_CONTRACT, modules)


def test_same_light_scene_pairs_transport_rgb_without_changing_the_anchor_light():
    from colornet.training.primary_views import same_light_scene_views

    truth = torch.tensor([[1.0, 1.0, 1.0], [1.5, 1.0, 0.8], [0.8, 1.0, 1.2], [1.0, 1.0, 1.0]])
    level = torch.tensor([0.1, 0.3, 0.15, 0.2])
    images = (truth * level[:, None])[:, :, None, None]
    rows = [{"camera": c} for c in ("a", "a", "b", "a")]
    batch = {"index": torch.arange(4), "virtual": torch.tensor([False, False, False, True])}
    output = same_light_scene_views(images, truth, batch, rows)
    torch.testing.assert_close(output / output[:, 1:2], truth[:, :, None, None])
    assert output[0, 1] > images[0, 1] and output[1, 1] < images[1, 1]
    torch.testing.assert_close(output[2:], images[2:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="virtual camera rendering requires CUDA")
def test_distinct_scenes_share_the_same_virtual_illuminant_and_preserve_tail():
    from colornet.training.virtual_pairs import SameLightVirtualPairs

    cams = {
        c: {k: np.diag(rgb).astype(np.float32) for k in ("cm1", "cm2", "fm1", "fm2")}
        for c, rgb in [("a", [1, 1, 1]), ("b", [1.1, 1, 0.9])]
    }
    t = torch.eye(3).repeat(3, 1, 1)
    batch = dict(
        image_rgb=torch.rand(3, 3, 12, 16),
        cm1=t,
        cm2=t,
        scene_fm=t,
        scene_cct=torch.tensor([3000.0, 5500.0, 6000.0]),
        gt=torch.tensor([[0.8, 1.0, 0.4], [1.0, 1.0, 0.9], [0.6, 1.0, 0.7]]),
    )
    transform = SameLightVirtualPairs(cams, "cuda")
    rgb, lights, m1, m2 = transform(batch, np.random.default_rng(42))
    assert len(rgb) == len(lights) == 3 and not torch.equal(rgb[0], rgb[1])
    for x in (lights, m1, m2):
        torch.testing.assert_close(x[0], x[1], rtol=0, atol=0)
