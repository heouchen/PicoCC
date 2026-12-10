"""Vectorized CUDA counterpart of the explicitly closed CPU source renderer."""

import torch

from colornet.histograms import clip_virtual_illuminant_torch, interpolate_ccm_by_cct_torch

RENDERER_CONTRACT = "cached_scene_closed_cpu_equivalent_cuda_v1"


@torch.no_grad()
def render_cross_camera(images, parameters, *, physical_endpoints=False):
    if images.device.type != "cuda":
        raise ValueError("Formal cross-camera rendering requires CUDA")
    p = {
        k: v.to(device=images.device, dtype=torch.float32, non_blocking=True)
        for k, v in parameters.items()
    }
    return _render_scene(images.float(), p, physical_endpoints=physical_endpoints)


def _render_scene(image, p, *, physical_endpoints):
    warm, daylight = ("1", "2") if physical_endpoints else ("2", "1")
    target_cm = interpolate_ccm_by_cct_torch(
        p["cct"], p["target_cm" + warm], p["target_cm" + daylight]
    )
    target_fm = interpolate_ccm_by_cct_torch(
        p["cct"], p["target_fm" + warm], p["target_fm" + daylight]
    )
    target_illum = clip_virtual_illuminant_torch(
        torch.bmm(target_cm, p["illum_xyz"].unsqueeze(-1)).squeeze(-1)
    )
    safe_gt = torch.where(
        p["source_gt"].abs() > 1e-6, p["source_gt"], torch.full_like(p["source_gt"], 1e-6)
    )
    source_wb = (image / safe_gt[:, :, None, None]).clamp(0, 1)
    xyz = torch.bmm(p["source_scene_fm"], source_wb.flatten(2))
    source_wb_new = torch.linalg.solve(p["source_aug_fm"], xyz).reshape_as(image)
    target_wb = torch.linalg.solve(target_fm, xyz).reshape_as(image)
    source_raw = (source_wb_new * p["source_illum"][:, :, None, None]).clamp(0, 1)
    # The scene-preserving CPU branch mixes the untouched source RGB. A WB
    # round trip would clip bright channels and silently change that method.
    source_raw = torch.where(p["preserve_source"][:, None, None, None].bool(), image, source_raw)
    target_raw = (target_wb * target_illum[:, :, None, None]).clamp(0, 1)
    ratio_image = p["ratio"].reshape(-1, 1, 1, 1)
    output = (ratio_image * source_raw + (1 - ratio_image) * target_raw).clamp(0, 1)
    ratio = p["ratio"].reshape(-1, 1)
    truth = clip_virtual_illuminant_torch(ratio * p["source_illum"] + (1 - ratio) * target_illum)
    ratio_matrix = p["ratio"].reshape(-1, 1, 1)
    cm1 = ratio_matrix * p["source_cm1"] + (1 - ratio_matrix) * p["target_cm1"]
    cm2 = ratio_matrix * p["source_cm2"] + (1 - ratio_matrix) * p["target_cm2"]
    return output, truth, cm1.flatten(1), cm2.flatten(1)
