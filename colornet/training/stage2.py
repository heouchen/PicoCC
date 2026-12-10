"""Training-only single-image capture perturbations and matched-light scene donors."""

import numpy as np
import torch

from colornet.augmentation.gpu import _render_scene
from colornet.training.primary_views import render_diagonal_relight


def capture_offset(images, amplitude, rng):
    """Apply one signed linear sensor offset per view; keep chart masks and clipped channels."""
    offset = images.new_tensor(rng.uniform(-amplitude, amplitude, len(images)))[:, None, None, None]
    valid = (images != 0).any(dim=1, keepdim=True) & (images <= 0.95)
    return torch.where(valid, (images + offset).clamp(0, 1), images)


def donor_positions(count, selected, rng):
    """Uniform anchors plus distinct donors in the current without-replacement train batch."""
    if count < 2 or selected == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    anchors = rng.choice(count, size=selected, replace=False)
    donors = (anchors + rng.integers(1, count)) % count
    return anchors, donors


@torch.no_grad()
def donor_crop_sources(clean, truth, batch, views, anchors, donors, physical_endpoints):
    """Render a different scene through the exact two branches of the anchor's mixed sensor."""
    if not len(anchors):
        return clean
    device = clean.device

    def take(key, ids):
        return batch[key][ids].to(device, non_blocking=True)

    donor_rgb = take("image_rgb", donors)
    donor_gt = take("gt", donors)
    donor_gt = donor_gt / donor_gt[:, 1:2]
    donor_fm = take("scene_fm", donors)
    anchor_gt = take("gt", anchors)
    anchor_fm = take("scene_fm", anchors)
    virtual = batch["virtual"][anchors]
    rendered = torch.empty_like(donor_rgb)
    donor_truth = anchor_gt.clone()
    if (~virtual).any():
        native = (~virtual).nonzero().flatten()
        wb = (donor_rgb[native] / donor_gt[native, :, None, None]).clamp(0, 1)
        xyz = donor_fm[native] @ wb.flatten(2)
        neutral = torch.linalg.solve(anchor_fm[native], xyz).reshape_as(wb)
        light = anchor_gt[native] / anchor_gt[native, 1:2]
        rendered[native] = (neutral * light[:, :, None, None]).clamp(0, 1)
    if virtual.any():
        v = virtual.nonzero().flatten()
        # Change donor reflectance only. The original CM1/2, FM1/2,
        # interpolation temperature, source/target light and mixing ratio stay paired.
        params = {
            key: value[anchors[v.numpy()]].to(device, non_blocking=True)
            for key, value in batch["augmentation"].items()
        }
        params.update(
            source_scene_fm=donor_fm[v],
            source_gt=donor_gt[v],
            preserve_source=torch.zeros(len(v), device=device, dtype=torch.bool),
        )
        rendered[v], donor_truth[v], _, _ = _render_scene(
            donor_rgb[v], params, physical_endpoints=physical_endpoints
        )
    # cuda_batch applies PrimaryViews after virtual rendering; use its same
    # training-only gains and flags, including for native anchors.
    ids = batch["index"][anchors].numpy()
    gains = torch.as_tensor(views.gains[ids], device=device)
    flags = torch.as_tensor(views.flags[ids], device=device)
    rendered, relit_truth = render_diagonal_relight(rendered, donor_truth, gains, flags)
    if not torch.allclose(relit_truth, truth[anchors], atol=1e-6, rtol=1e-6):
        raise ValueError("Scene donor and anchor GT differ after rendering and relighting")
    result = clean.clone()
    result[anchors] = rendered
    return result
