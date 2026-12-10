"""Render different source scenes with one shared virtual sensor and light per pair."""

import numpy as np
import torch

from colornet.augmentation.gpu import render_cross_camera
from colornet.histograms import interpolate_ccm_by_cct_torch


class SameLightVirtualPairs:
    def __init__(self, calibrations, device, *, physical_endpoints=False):
        self.physical_endpoints = physical_endpoints
        self.device = device
        self.matrices = torch.tensor(
            np.stack(
                [
                    [p[k] for k in ("cm1", "cm2", "fm1", "fm2")]
                    for _, p in sorted(calibrations.items())
                ]
            ),
            device=device,
            dtype=torch.float32,
        )

    @torch.no_grad()
    def __call__(self, batch, rng, light_keys=None):
        images = batch["image_rgb"].to(self.device, non_blocking=True)
        count = len(images)
        pairs = (count + 1) // 2
        # Mix two distinct calibrated modules, including exact physical camera
        # endpoints. Both scenes receive the same four calibration matrices.
        first = rng.integers(len(self.matrices), size=pairs)
        second = (first + rng.integers(1, len(self.matrices), size=pairs)) % len(self.matrices)
        ratios = rng.random(pairs).astype(np.float32)
        ratios[rng.random(pairs) < 0.5] = 0
        first, second, ratios = [
            torch.as_tensor(x, device=self.device) for x in (first, second, ratios)
        ]
        banks = self.matrices[first].lerp(self.matrices[second], ratios[:, None, None, None])
        bank = banks.repeat_interleave(2, dim=0)[:count]
        cm1, cm2 = [
            batch[k].to(self.device, non_blocking=True).reshape(-1, 3, 3) for k in ("cm1", "cm2")
        ]
        gt = batch["gt"].to(self.device, non_blocking=True)
        gt = gt / gt[:, 1:2]
        cct = batch["scene_cct"].to(self.device, non_blocking=True)
        fm = batch["scene_fm"].to(self.device, non_blocking=True)
        endpoints = (cm1, cm2) if self.physical_endpoints else (cm2, cm1)
        native_cm = interpolate_ccm_by_cct_torch(cct, *endpoints)
        xyz = torch.linalg.solve(native_cm, gt.unsqueeze(2)).squeeze(2)
        xyz = xyz / xyz[:, 1:2].clamp_min(1e-6)
        shared = torch.arange(count, device=self.device) // 2 * 2
        params = dict(
            source_gt=gt,
            source_illum=gt,
            source_scene_fm=fm,
            source_aug_fm=fm,
            source_cm1=cm1,
            source_cm2=cm2,
            cct=cct[shared],
            illum_xyz=xyz[shared],
            target_cm1=bank[:, 0],
            target_cm2=bank[:, 1],
            target_fm1=bank[:, 2],
            target_fm2=bank[:, 3],
            ratio=gt.new_zeros(count),
            preserve_source=gt.new_ones(count),
        )
        rendered, lights, m1, m2 = render_cross_camera(
            images, params, physical_endpoints=self.physical_endpoints
        )
        if light_keys:
            ids = batch["index"].tolist()
            native = [light_keys[i] == light_keys[j] for i, j in zip(ids[::2], ids[1::2])]
            keep = np.repeat(native, 2).tolist()
            keep += [False] * (count - len(keep))
            keep = torch.tensor(keep, dtype=torch.bool, device=self.device)
            rendered = torch.where(keep[:, None, None, None], images, rendered)
            lights = torch.where(keep[:, None], gt, lights)
            m1 = torch.where(keep[:, None], cm1.flatten(1), m1)
            m2 = torch.where(keep[:, None], cm2.flatten(1), m2)
        images, cm1, cm2 = rendered, m1, m2
        # Independent exposure and quantization emulate changes in capture
        # without changing the light, while retaining a clean half of the views.
        ev = gt.new_tensor(rng.uniform(-1.5, 1.5, size=count))[:, None, None, None]
        exposed = torch.where(images > 0.95, 1.0, (images * ev.exp2()).clamp_max(1))
        quantized = (exposed * 255).round() / 255
        degrade = torch.as_tensor(rng.random(count) < 0.5, device=self.device)
        images = torch.where(degrade[:, None, None, None], quantized, images)
        return images, lights, cm1, cm2
