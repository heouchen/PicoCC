"""Source illuminants transported through the camera's two calibration matrices."""

import numpy as np
import torch
from torch import nn

from colornet import ops


class IlluminantPrior(nn.Module):
    def __init__(self, device, *, learn_strength=False):
        super().__init__()
        self.strength_logit = (
            nn.Parameter(torch.zeros((), device=device)) if learn_strength else None
        )
        self.register_buffer("prototypes", torch.zeros(32, 4, device=device))

    @torch.no_grad()
    def fit_source(self, train):
        if train.role != "train":
            raise ValueError("Prior estimation requires source training metadata")
        rows = [train.metadata[i] for i in train.indices]
        truth = np.asarray([r["illuminant_color_raw"] for r in rows])
        xyz = np.linalg.solve(np.asarray([r["cm"] for r in rows]), truth[:, :, None])[:, :, 0]
        xyz /= xyz[:, 1:2]
        cct = np.asarray([r["cct"] for r in rows])
        alpha = np.clip((1 / cct - 1 / 6504) / (1 / 2856 - 1 / 6504), 0, 1)
        # camera_points stores the weight of the second endpoint.
        if train.physical_endpoints:
            alpha = 1 - alpha
        points = np.column_stack((xyz, alpha))
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite source illumination prototype")
        cameras = [train.store.rows[i]["camera"] for i in train.indices]
        _, inverse, counts = np.unique(cameras, return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse]
        order = np.argsort(cct, kind="stable")
        cumulative = np.cumsum(weights[order])
        # Equal camera mass. Divide the illuminants into 16 temperature bins
        # and split each bin by X/Y to retain variation perpendicular to the locus.
        q = (np.arange(2048) + 0.5) / 2048
        indices = order[np.searchsorted(cumulative / cumulative[-1], q)].reshape(16, -1)
        by_tint = np.take_along_axis(indices, np.argsort(xyz[indices, 0], axis=1), axis=1)
        centers = points[by_tint].reshape(32, -1, 4).mean(axis=1)
        self.prototypes.copy_(torch.as_tensor(centers, dtype=self.prototypes.dtype))

    def camera_points(self, cm1, cm2):
        xyz = self.prototypes[:, :3].T
        alpha = self.prototypes[:, 3]
        rgb = (cm1.reshape(-1, 3, 3) @ xyz) * (1 - alpha) + (cm2.reshape(-1, 3, 3) @ xyz) * alpha
        log_rgb = rgb.clamp_min(1e-6).log()
        u = log_rgb[:, 1] - log_rgb[:, 0]
        v = log_rgb[:, 1] - log_rgb[:, 2]
        return torch.stack((u, v), dim=-1)

    def edge_reliability(self, cm1, cm2, grid_u, grid_v):
        # Coverage, not frequency: rare source illuminants receive the same
        # support as common illuminants. Far-off-locus edges retain some weight.
        points = self.camera_points(cm1, cm2)
        u, v = points.unbind(-1)
        d2 = (grid_u - u[:, :, None, None]).square() + (grid_v - v[:, :, None, None]).square()
        support = (-0.5 * d2.amin(dim=1) / 0.20**2).exp()
        return (0.04 + 0.96 * support).sqrt()

    def forward(self, cm1, cm2, size):
        u, v = self.camera_points(cm1, cm2).unbind(-1)
        low, high = ops.get_hist_boundary()
        step = (high - low) / size
        axis = low + (torch.arange(size, device=cm1.device) + 0.5) * step
        sigma = 1.25 * step
        px = torch.softmax(-0.5 * ((axis - u[:, :, None]) / sigma).square(), dim=2)
        py = torch.softmax(-0.5 * ((axis.flip(0) - v[:, :, None]) / sigma).square(), dim=2)
        density = py.transpose(1, 2).bmm(px) / self.prototypes.size(0)
        # A broad uniform component allows off-locus illumination.
        log_prior = (0.97 * density + 0.03 / size**2).log()
        if self.strength_logit is not None:
            log_prior = self.strength_logit.sigmoid() * log_prior
        return log_prior


class AdaptiveIlluminantPrior(IlluminantPrior):
    """Learn single-image uncertainty and shrink the RGB estimate toward plausible sensor lights."""

    def __init__(self, device, *, spatial=False, support_slots=0):
        super().__init__(device)
        self.score_specialist = False
        self.support_slots = support_slots
        if support_slots:
            self.register_buffer("sensor_bank", torch.zeros(support_slots, 18, device=device))
            self.register_buffer(
                "sensor_valid", torch.zeros(support_slots, dtype=torch.bool, device=device)
            )
            self.register_buffer("coverage_radius", torch.ones((), device=device))
        self.region_score = None
        if spatial:
            self.region_score = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1)).to(
                device
            )
            nn.init.zeros_(self.region_score[-1].weight)
            nn.init.zeros_(self.region_score[-1].bias)
        self.gate = nn.Sequential(
            nn.Linear(36 if spatial else 32, 32), nn.SiLU(), nn.Linear(32, 8)
        ).to(device)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    @staticmethod
    def sensor_descriptor(cm1, cm2):
        return torch.cat(
            [torch.nn.functional.normalize(m.reshape(-1, 9), dim=1) for m in (cm1, cm2)], dim=1
        )

    @torch.no_grad()
    def fit_source(self, train):
        super().fit_source(train)
        if not self.support_slots:
            return
        # The full library is used by the renderer. This density measures
        # which physical sensors actually supplied labeled source photographs.
        cameras = sorted({train.store.rows[i]["camera"] for i in train.indices})
        mats = [
            self.sensor_bank.new_tensor(np.stack([train.calibrations[c][k] for c in cameras]))
            for k in ("cm1", "cm2")
        ]
        bank = self.sensor_descriptor(*mats)
        self.sensor_bank[: len(bank)].copy_(bank)
        self.sensor_valid[: len(bank)] = True
        if len(bank) > 1:
            distances = torch.cdist(bank, bank)
            distances.fill_diagonal_(float("inf"))
            self.coverage_radius.copy_(distances.amin(dim=1).amax().clamp_min(1e-4))

    def extrapolation_weight(self, cm1, cm2):
        desc = self.sensor_descriptor(cm1, cm2)
        dist = torch.cdist(desc, self.sensor_bank).masked_fill(
            ~self.sensor_valid[None], float("inf")
        )
        excess = (dist.amin(dim=1) / self.coverage_radius - 1).clamp_min(0)
        return (excess.square() / (1 + excess.square()))[:, None]

    def refine(
        self,
        z,
        probability,
        histogram,
        cm1,
        cm2,
        grid_u,
        grid_v,
        quality,
        local_uv=None,
        local_entropy=None,
    ):
        base = z
        points = self.camera_points(cm1, cm2)
        features = [z - points.mean(1), z - points[:, -8:].mean(1), quality]
        denom = np.log(probability.size(-1) * probability.size(-2))
        for mass in (
            probability,
            histogram[:, 0].square(),
            histogram[:, 1].square(),
            histogram[:, -1].square(),
        ):
            mass = mass / mass.sum((1, 2), keepdim=True).clamp_min(1e-9)
            x = (mass * grid_u).sum((1, 2))
            y = (mass * grid_v).sum((1, 2))
            sx = (mass * (grid_u - x[:, None, None]).square()).sum((1, 2)).clamp_min(1e-8).sqrt()
            sy = (mass * (grid_v - y[:, None, None]).square()).sum((1, 2)).clamp_min(1e-8).sqrt()
            entropy = -(mass * mass.clamp_min(1e-9).log()).sum((1, 2)) / denom
            features.append(torch.stack((x - z[:, 0], y - z[:, 1], sx, sy, entropy), dim=1))
        if self.region_score is not None:
            estimates = torch.cat((z[:, None], local_uv), dim=1)
            median = estimates.median(1).values
            full_entropy = -(probability * probability.clamp_min(1e-9).log()).sum((1, 2)) / denom
            entropy = torch.cat((full_entropy[:, None], local_entropy), dim=1)
            full_flag = torch.zeros_like(entropy)
            full_flag[:, 0] = 1.0
            cues = torch.cat(
                (
                    estimates - z[:, None],
                    estimates - median[:, None],
                    estimates - points[:, -8:].mean(1)[:, None],
                    entropy[:, :, None],
                    full_flag[:, :, None],
                ),
                dim=2,
            )
            weights = (self.region_score(cues)[:, :, 0] + 2.7 * full_flag).softmax(1)
            pooled = (estimates * weights[:, :, None]).sum(1)
            features.extend((local_uv.std(dim=1, unbiased=False), z - pooled))
            z = pooled
        controls = self.gate(torch.cat(features, dim=1))
        sigma = 0.035 + 0.60 * (controls[:, :1] - 1.5).sigmoid()
        amount = (controls[:, 1:2] - 2.0).sigmoid()
        if self.support_slots:
            # Predict a broad illumination regime when calibrations extrapolate.
            # Regime centers come from source lights and are mapped through the
            # current sensor. A bounded residual retains within-regime color.
            regimes = points.reshape(len(z), 4, 8, 2).mean(2)
            distance = (regimes - z[:, None]).square().sum(2)
            scale = 0.25 + 0.50 * controls[:, :1].sigmoid()
            mix = (controls[:, 2:6] - 0.5 * distance / scale.square()).softmax(1)
            center = (regimes * mix[:, :, None]).sum(1) + 0.075 * controls[:, 6:8].tanh()
            # Keep a direct current-image contribution even at maximum correction.
            amount = 0.65 + 0.25 * controls[:, 1:2].sigmoid()
            specialist = z.lerp(center, amount)
            if self.training or self.score_specialist:
                return specialist
            return base.lerp(specialist, self.extrapolation_weight(cm1, cm2))
        family = controls[:, 2:6].repeat_interleave(8, dim=1)
        distance = (points - z[:, None]).square().sum(2)
        weights = (family - 0.5 * distance / sigma.square()).softmax(1)
        center = (weights[:, :, None] * points).sum(1) + 0.10 * controls[:, 6:8].tanh()
        return z.lerp(center, amount)
