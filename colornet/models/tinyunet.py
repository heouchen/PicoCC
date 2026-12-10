"""
Lightweight U-Net for direct illuminant probability prediction.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models

from colornet import ops

from .edge_confidence import blend_edge_uv, edge_statistics
from .daylight import (
    curved_daylight_readout,
    damp_daylight_axis,
    daylight_offset,
    daylight_offset_float,
    shrink_to_sensor_locus,
    translated_grid,
    translated_grid_subpixel,
)
from .histogram_layers import ConvBlock, CrossPooling, DoubleConvBlock


def smooth_image_histograms(features, channels, strength):
    """Mix each square-root histogram's mass with a 3x3 binomial smoothing."""
    mass = features[:, 0, :channels].square()
    # Replicating a single boundary bin retains the mass that would leave
    # either edge. Two box filters give [1, 2, 1] x [1, 2, 1] / 16.
    padded = F.pad(mass, (1, 1, 1, 1), mode="replicate")
    smoothed = F.avg_pool2d(F.avg_pool2d(padded, 2, stride=1), 2, stride=1)
    embedding = torch.lerp(mass, smoothed, strength).sqrt()
    return torch.cat((embedding[:, None], features[:, :, channels:]), dim=2)


class CameraLocusEncoder(nn.Module):
    """Global camera conditioning from physical A/D65 Planckian locus coordinates."""

    # CIE 1931 2-deg chromaticity XYZ (Y=1) at 2500..14000 K (Kang 2002 / CIE A & D65).
    _TEMPS = (2500.0, 2856.0, 3500.0, 4500.0, 5500.0, 6504.0, 8000.0, 10000.0, 14000.0)
    _XYZ = (
        (1.13711, 1.0, 0.25847),
        (1.09850, 1.0, 0.35585),
        (1.05371, 1.0, 0.51449),
        (1.00568, 1.0, 0.72891),
        (0.97188, 1.0, 0.92217),
        (0.95047, 1.0, 1.08883),
        (0.94626, 1.0, 1.29834),
        (0.95190, 1.0, 1.49598),
        (0.96521, 1.0, 1.70961),
    )

    def __init__(self, embed_dim=8):
        super().__init__()
        inv_a, inv_d = 1.0 / 2856.0, 1.0 / 6504.0
        weights = [max(0.0, min(1.0, (1.0 / t - inv_d) / (inv_a - inv_d))) for t in self._TEMPS]
        self.register_buffer("interp_g", torch.tensor(weights, dtype=torch.float32))
        self.register_buffer("locus_xyz", torch.tensor(self._XYZ, dtype=torch.float32))
        in_dim = len(self._TEMPS) * 2 + 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, embed_dim),
            nn.SiLU(),
        )

    def forward(self, cm1, cm2):
        m1 = cm1.reshape(-1, 1, 3, 3).float()
        m2 = cm2.reshape(-1, 1, 3, 3).float()
        g = self.interp_g.view(1, -1, 1, 1)
        cm = g * m1 + (1.0 - g) * m2
        rgb = torch.matmul(cm, self.locus_xyz.view(1, -1, 3, 1)).squeeze(-1)
        log_rgb = rgb.clamp_min(ops.EPS).log()
        u = log_rgb[:, :, 1] - log_rgb[:, :, 0]
        v = log_rgb[:, :, 1] - log_rgb[:, :, 2]
        uv = torch.stack((u, v), dim=-1)  # B x T x 2
        # Indices 1 (2856K A) and 5 (6504K D65) give the calibrated locus axis.
        delta = uv[:, 5] - uv[:, 1]
        length = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        features = torch.cat((uv.flatten(1), delta, length), dim=1)
        return self.mlp(features)


from colornet.hybridcc.official import CrossPatchAttention, DWPointwiseMix, EPS as HYB_EPS


_FUSE_A_XYZ = (1.09850, 1.0, 0.35585)
_FUSE_D65_XYZ = (0.95047, 1.0, 1.08883)


def robust_fuse_uv(
    hist_uv,
    spatial_uv,
    cm1=None,
    cm2=None,
    *,
    daylight_from_second_endpoint=True,
    weight=0.50,
    perp_deadzone=0.11,
    perp_width=0.05,
    locus_high=1.045,
    locus_width=0.06,
    locus_shrink_base=0.05,
    locus_shrink_mismatch=0.65,
    detach_gate=False,
):
    """Camera-calibrated Planckian-envelope log-chroma fusion.

    Full linear fusion inside the physical sensor locus envelope (preserving along-locus
    CCT corrections such as tungsten vs daylight and off-locus fluorescent lights), with
    smooth C1 trust attenuation and adaptive Planckian-locus regularization when
    off-locus green/magenta tint disagreement or super-D65 extrapolation indicates
    sensor-profile mismatch.
    """
    diff = spatial_uv - hist_uv
    if cm1 is None or cm2 is None:
        return hist_uv + weight * diff
    b = hist_uv.size(0)
    cm_a = (cm1 if daylight_from_second_endpoint else cm2).reshape(b, 3, 3).float()
    cm_d = (cm2 if daylight_from_second_endpoint else cm1).reshape(b, 3, 3).float()
    a_xyz = hist_uv.new_tensor(_FUSE_A_XYZ, dtype=torch.float32)
    d_xyz = hist_uv.new_tensor(_FUSE_D65_XYZ, dtype=torch.float32)
    log_a = (cm_a @ a_xyz).clamp_min(ops.EPS).log()
    log_d = (cm_d @ d_xyz).clamp_min(ops.EPS).log()
    uv_a = torch.stack((log_a[:, 1] - log_a[:, 0], log_a[:, 1] - log_a[:, 2]), dim=1)
    uv_d = torch.stack((log_d[:, 1] - log_d[:, 0], log_d[:, 1] - log_d[:, 2]), dim=1)
    axis = uv_d - uv_a
    length = axis.square().sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
    e1 = axis / length
    e2 = torch.stack((-e1[:, 1], e1[:, 0]), dim=1)
    diff_g = diff.detach().float() if detach_gate else diff.float()
    spat_g = spatial_uv.detach().float() if detach_gate else spatial_uv.float()
    perp = (diff_g * e2).sum(dim=1, keepdim=True)
    s_t = ((spat_g - uv_a) * e1).sum(dim=1, keepdim=True) / length
    ex_perp = (perp.abs() - perp_deadzone).clamp_min(0.0) / perp_width
    ex_t = (s_t - locus_high).clamp_min(0.0) / locus_width
    trust = 1.0 / (1.0 + ex_perp.square() + ex_t.square())
    fused = hist_uv.float() + weight * trust * diff.float()
    ls = (locus_shrink_base + locus_shrink_mismatch * (1.0 - trust)).clamp(0.0, 1.0)
    rel = fused - uv_a
    proj_par = (rel * e1).sum(dim=1, keepdim=True)
    proj_perp = (rel * e2).sum(dim=1, keepdim=True)
    out = uv_a + proj_par * e1 + (1.0 - ls) * proj_perp * e2
    return out.to(hist_uv.dtype)


class LearnablePlanckianFusion(nn.Module):
    """Unified Bayesian posterior-precision + Planckian-envelope log-chroma fusion (9 scalars).

    Used identically during training and deployment so there is zero train/eval discrepancy
    and no hardcoded post-hoc fusion thresholds.
    """

    def __init__(
        self,
        *,
        daylight_from_second_endpoint=True,
        init_var_scale=2.0,
        init_h_floor=0.003,
        init_s_floor=0.003,
        init_perp_deadzone=0.10,
        init_perp_width=0.05,
        init_locus_high=1.05,
        init_locus_width=0.06,
        init_shrink_base=0.05,
        init_shrink_mismatch=0.60,
    ):
        super().__init__()
        self.daylight_from_second_endpoint = daylight_from_second_endpoint

        def _inv_softplus(y):
            y = max(float(y), 1e-6)
            return math.log(math.expm1(y)) if y < 20.0 else y

        def _logit(p):
            p = min(max(float(p), 1e-5), 1.0 - 1e-5)
            return math.log(p / (1.0 - p))

        # 3 Bayesian posterior-precision calibration scalars
        self.raw_var_scale = nn.Parameter(torch.tensor(math.log(init_var_scale), dtype=torch.float32))
        self.raw_h_floor = nn.Parameter(torch.tensor(_inv_softplus(init_h_floor), dtype=torch.float32))
        self.raw_s_floor = nn.Parameter(torch.tensor(_inv_softplus(init_s_floor), dtype=torch.float32))
        # 6 Planckian-envelope gating scalars
        self.raw_perp_deadzone = nn.Parameter(torch.tensor(_inv_softplus(init_perp_deadzone), dtype=torch.float32))
        self.raw_perp_width = nn.Parameter(torch.tensor(_inv_softplus(init_perp_width - 1e-3), dtype=torch.float32))
        self.raw_locus_high = nn.Parameter(torch.tensor(_inv_softplus(init_locus_high - 0.8), dtype=torch.float32))
        self.raw_locus_width = nn.Parameter(torch.tensor(_inv_softplus(init_locus_width - 1e-3), dtype=torch.float32))
        self.raw_shrink_base = nn.Parameter(torch.tensor(_logit(init_shrink_base / 0.5), dtype=torch.float32))
        self.raw_shrink_mismatch = nn.Parameter(torch.tensor(_logit(init_shrink_mismatch), dtype=torch.float32))

    def parameters_dict(self):
        return {
            "var_scale": float(self.raw_var_scale.clamp(-3.0, 3.0).exp().item()),
            "h_floor": float((F.softplus(self.raw_h_floor) + 1e-5).item()),
            "s_floor": float((F.softplus(self.raw_s_floor) + 1e-5).item()),
            "perp_deadzone": float(F.softplus(self.raw_perp_deadzone).item()),
            "perp_width": float((F.softplus(self.raw_perp_width) + 1e-3).item()),
            "locus_high": float((0.8 + F.softplus(self.raw_locus_high)).item()),
            "locus_width": float((F.softplus(self.raw_locus_width) + 1e-3).item()),
            "locus_shrink_base": float((0.5 * torch.sigmoid(self.raw_shrink_base)).item()),
            "locus_shrink_mismatch": float(torch.sigmoid(self.raw_shrink_mismatch).item()),
        }

    def forward(self, hist_uv, h_var, spatial_uv, s_var, cm1=None, cm2=None, *, detach_variance=False):
        hv = h_var.detach() if detach_variance else h_var
        sv = s_var.detach() if detach_variance else s_var
        var_scale = self.raw_var_scale.clamp(-3.0, 3.0).exp()
        h_floor = F.softplus(self.raw_h_floor) + 1e-5
        s_floor = F.softplus(self.raw_s_floor) + 1e-5
        num = hv.float() + h_floor
        fuse_weight = (num / (num + var_scale * (sv.float() + s_floor))).unsqueeze(1)
        return robust_fuse_uv(
            hist_uv,
            spatial_uv,
            cm1,
            cm2,
            daylight_from_second_endpoint=self.daylight_from_second_endpoint,
            weight=fuse_weight,
            perp_deadzone=F.softplus(self.raw_perp_deadzone),
            perp_width=F.softplus(self.raw_perp_width) + 1e-3,
            locus_high=0.8 + F.softplus(self.raw_locus_high),
            locus_width=F.softplus(self.raw_locus_width) + 1e-3,
            locus_shrink_base=0.5 * torch.sigmoid(self.raw_shrink_base),
            locus_shrink_mismatch=torch.sigmoid(self.raw_shrink_mismatch),
            detach_gate=detach_variance,
        )


class _CalibratedPatchStats(nn.Module):
    """HybridCC saliency-weighted soft-max block stats with raw-image saturation masking."""

    def __init__(self, block=(32, 32), sat_thresh=0.97, tau_init=0.02):
        super().__init__()
        self.block = tuple(block)
        self.sat_thresh = float(sat_thresh)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(float(tau_init))))

    def forward(self, img_canon, raw_img, S_up):
        B, _, H, W = img_canon.shape
        h, w = self.block
        x = img_canon.unfold(2, h, h).unfold(3, w, w).flatten(-2, -1)
        raw_x = raw_img.unfold(2, h, h).unfold(3, w, w).flatten(-2, -1)
        s = S_up.unfold(2, h, h).unfold(3, w, w).flatten(-2, -1)

        valid_px = ((raw_x <= self.sat_thresh).all(dim=1, keepdim=True) & (raw_x.amax(dim=1, keepdim=True) > 1e-4)).float()
        s = s * valid_px
        sumw = s.sum(dim=-1, keepdim=True)
        s_norm = s / (sumw + HYB_EPS)
        fallback = torch.full_like(s, 1.0 / s.size(-1))
        s = torch.where(sumw <= HYB_EPS, fallback, s_norm)

        tau = torch.clamp(self.log_tau.exp(), 0.01, 0.5)
        log_s = torch.log(s.clamp_min(HYB_EPS))
        m_b = tau * torch.logsumexp(x / tau + log_s, dim=-1)
        mu_b = (x.mean(dim=1, keepdim=True) * s).sum(dim=-1)
        c_b = (mu_b / ((m_b ** 2).sum(dim=1, keepdim=True) + HYB_EPS)) * m_b
        valid_frac = valid_px.mean(dim=-1)  # B x 1 x Nh x Nw
        _, _, Nh, Nw = m_b.shape
        P = Nh * Nw
        return (
            c_b.permute(0, 2, 3, 1).reshape(B, P, 3),
            m_b.permute(0, 2, 3, 1).reshape(B, P, 3),
            mu_b.squeeze(1).reshape(B, P),
            valid_frac.squeeze(1).reshape(B, P),
            (Nh, Nw),
        )


class SpatialContextEncoder(nn.Module):
    """Camera-D65-calibrated Compact HybridCC branch (~190k params, exact D65 equivariance)."""

    def __init__(self, *, daylight_from_second_endpoint=True, exit_layer=6, dim=64):
        super().__init__()
        self.daylight_from_second_endpoint = daylight_from_second_endpoint
        self.exit_layer = int(exit_layer)
        self.dim = int(dim)
        self.register_buffer("d65_xyz", torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32))
        self.register_buffer(
            "imnet_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "imnet_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        m = models.mobilenet_v3_small(weights=None)
        self.backbone = nn.Sequential(*list(m.features.children())[: self.exit_layer + 1])
        C = {4: 40, 5: 40, 6: 40, 7: 48, 8: 48}[self.exit_layer]
        self.sal = nn.Sequential(
            nn.Conv2d(C, C // 2, 1, bias=False),
            nn.BatchNorm2d(C // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(C // 2, C // 2, 3, padding=2, dilation=2, groups=C // 2, bias=False),
            nn.BatchNorm2d(C // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(C // 2, C, 1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, 1, 1),
        )
        self.stats = _CalibratedPatchStats(block=(32, 32), sat_thresh=0.97, tau_init=0.02)
        self.stat_encoder = nn.Sequential(
            nn.Linear(7, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(dim // 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
        )
        self.backbone_encoder = nn.Sequential(
            nn.Linear(C, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.ctx_fp = nn.Sequential(
            DWPointwiseMix(dim, kernel_size=3, pw_expand=2.0, dropout_p=0.1),
            DWPointwiseMix(dim, kernel_size=3, pw_expand=2.0, dropout_p=0.1),
        )
        self.wp_logT = nn.Parameter(torch.log(torch.tensor(1.2)))
        self.trunk = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
            CrossPatchAttention(dim, num_heads=2, dropout_p=0.15),
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.cp_head = nn.Linear(dim, 3)
        self.wp_head = nn.Linear(dim, 1)

    def forward(self, image_rgb, cm1, cm2, *, return_details=False):
        img = image_rgb.float()
        if img.shape[-2:] != (384, 384):
            img = F.interpolate(img, size=(384, 384), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        b = img.size(0)
        cm_d65 = (cm2 if self.daylight_from_second_endpoint else cm1).reshape(b, 3, 3).float()
        l_d65 = (cm_d65 @ self.d65_xyz).clamp_min(ops.EPS)
        l_d65 = l_d65 / l_d65[:, 1:2]
        # Exact per-camera D65 canonicalization at full native [0, 1] scale (matching HybridCC 384x384).
        # Semantic backbone preserves natural indoor/outdoor luminance cues (0.20 floor), while
        # white-patch soft-max stats standardize white-level headroom (0.70 floor) across 12/14-bit
        # cameras using chromaticity-preserving radial highlight compression (identical train/eval).
        scale = l_d65 / l_d65.mean(dim=1, keepdim=True)
        wb = img / scale[:, :, None, None]
        flat = F.avg_pool2d(wb, kernel_size=4, stride=4).flatten(1)
        idx99 = min(flat.size(1) - 1, int(round(0.99 * (flat.size(1) - 1))))
        p99_wb = torch.sort(flat, dim=1).values[:, idx99].view(b, 1, 1, 1)
        gain_bb = (0.20 / p99_wb.clamp_min(1e-3)).clamp(1.0, 4.0)
        wb_bb = wb * gain_bb
        img_bb_lin = wb_bb / wb_bb.amax(dim=1, keepdim=True).clamp_min(1.0)
        img_bb = (img_bb_lin + 1e-6).pow(1.0 / 2.2)

        gain_st = (0.70 / p99_wb.clamp_min(1e-3)).clamp(1.0, 8.0)
        wb_st = wb * gain_st
        img_canon = wb_st / wb_st.amax(dim=1, keepdim=True).clamp_min(1.0)

        x_bb = (img_bb - self.imnet_mean) / self.imnet_std
        use_bf16 = x_bb.is_cuda and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            fmap = self.backbone(x_bb)  # B x C x 24 x 24
            S_low = torch.sigmoid(self.sal(fmap))
        S_up = F.interpolate(S_low.float(), size=(384, 384), mode="bilinear", align_corners=False).clamp(HYB_EPS, 1.0)

        c_b, m_b, mu_b, valid_frac, (Nh, Nw) = self.stats(img_canon, img, S_up)
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            stat_feat = self.stat_encoder(torch.cat((c_b, m_b, mu_b.unsqueeze(-1)), dim=-1))
            # Deterministic 2x2 average pooling from 16x24 -> 8x12 matching 32x32 blocks.
            Fp = F.avg_pool2d(fmap, kernel_size=2, stride=2).permute(0, 2, 3, 1).reshape(b, Nh * Nw, fmap.size(1))
            Fp_proj = self.backbone_encoder(Fp)
            Fp2d = Fp_proj.view(b, Nh, Nw, self.dim).permute(0, 3, 1, 2).contiguous()
            Fp_mixed = self.ctx_fp(Fp2d).permute(0, 2, 3, 1).reshape(b, Nh * Nw, self.dim)
            trunk_out = self.trunk(torch.cat((stat_feat, Fp_mixed), dim=-1))
            Cp = F.softplus(self.cp_head(trunk_out).float())
            w_logits = self.wp_head(trunk_out).float().squeeze(-1)
            T = torch.clamp(self.wp_logT.exp().float(), 0.2, 2.0)

        has_valid = valid_frac >= 0.02
        any_valid = has_valid.any(dim=1, keepdim=True)
        masked_logits = torch.where(has_valid | (~any_valid), w_logits / T, torch.full_like(w_logits, -1e4))
        w = torch.softmax(masked_logits, dim=-1)
        L_canon = (w.unsqueeze(-1) * Cp).sum(dim=1).clamp_min(HYB_EPS)

        # Exact inverse transform back to native camera RGB, then to (u, v).
        L_native = (L_canon * l_d65).clamp_min(HYB_EPS)
        log_L = L_native.log()
        uv_spatial = torch.stack((log_L[:, 1] - log_L[:, 0], log_L[:, 1] - log_L[:, 2]), dim=1)
        if return_details:
            return uv_spatial, w, Fp.float(), S_low.float()
        return uv_spatial


class _MultiScaleDilatedContext(nn.Module):
    """Lightweight multi-scale dilated depthwise block (272x272 px receptive field at 24x24, ~2.9K params)."""

    def __init__(self, channels=24):
        super().__init__()
        self.dw2 = nn.Conv2d(channels, channels, 5, padding=4, dilation=2, groups=channels, bias=False)
        self.dw4 = nn.Conv2d(channels, channels, 5, padding=8, dilation=4, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels * 2)
        self.act = nn.Hardswish(inplace=True)
        self.pw = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        se_mid = max(8, channels // 3)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, se_mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(se_mid, channels, 1),
            nn.Hardsigmoid(inplace=True),
        )

    def forward(self, x):
        y = self.act(self.bn1(torch.cat((self.dw2(x), self.dw4(x)), dim=1)))
        y = self.bn2(self.pw(y))
        y = y * self.se(y)
        return x + y


class MicroSpatialEncoder(nn.Module):
    """TinyUNet-scale (~17.6K params, total deployed 43,126 < 48,737 d4 TinyUNet) multi-scale spatial encoder."""

    def __init__(self, *, daylight_from_second_endpoint=True, exit_layer=2, dim=20, backbone_size=384, pool_before=0, b2_exp=72, c0=16, b3_exp=88, ctx_size=24):
        super().__init__()
        self.daylight_from_second_endpoint = daylight_from_second_endpoint
        self.exit_layer = int(exit_layer)
        self.dim = int(dim)
        self.backbone_size = int(backbone_size)
        self.pool_before = int(pool_before)
        self.b2_exp = int(b2_exp)
        self.c0 = int(c0)
        self.b3_exp = int(b3_exp)
        self.ctx_size = int(ctx_size)
        self.register_buffer("d65_xyz", torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32))
        self.register_buffer(
            "imnet_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "imnet_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        m = models.mobilenet_v3_small(weights=None)
        self.backbone = nn.Sequential(*list(m.features.children())[: self.exit_layer + 1])
        if self.c0 != 16:
            c0 = self.c0
            self.backbone[0][0] = nn.Conv2d(3, c0, 3, stride=2, padding=1, bias=False)
            self.backbone[0][1] = nn.BatchNorm2d(c0, eps=0.001, momentum=0.01)
            b1 = self.backbone[1].block
            b1[0][0] = nn.Conv2d(c0, c0, 3, stride=2, padding=1, groups=c0, bias=False)
            b1[0][1] = nn.BatchNorm2d(c0, eps=0.001, momentum=0.01)
            b1[1].fc1 = nn.Conv2d(c0, 8, 1)
            b1[1].fc2 = nn.Conv2d(8, c0, 1)
            b1[2][0] = nn.Conv2d(c0, c0, 1, bias=False)
            b1[2][1] = nn.BatchNorm2d(c0, eps=0.001, momentum=0.01)
        if (self.b2_exp != 72 or self.c0 != 16) and self.exit_layer >= 2:
            exp = self.b2_exp
            blk = self.backbone[2].block
            blk[0][0] = nn.Conv2d(self.c0, exp, 1, bias=False)
            blk[0][1] = nn.BatchNorm2d(exp, eps=0.001, momentum=0.01)
            blk[1][0] = nn.Conv2d(exp, exp, 3, stride=2, padding=1, groups=exp, bias=False)
            blk[1][1] = nn.BatchNorm2d(exp, eps=0.001, momentum=0.01)
            blk[2][0] = nn.Conv2d(exp, 24, 1, bias=False)
        if self.b3_exp != 88 and self.exit_layer >= 3:
            exp3 = self.b3_exp
            blk3 = self.backbone[3].block
            blk3[0][0] = nn.Conv2d(24, exp3, 1, bias=False)
            blk3[0][1] = nn.BatchNorm2d(exp3, eps=0.001, momentum=0.01)
            blk3[1][0] = nn.Conv2d(exp3, exp3, 3, stride=1, padding=1, groups=exp3, bias=False)
            blk3[1][1] = nn.BatchNorm2d(exp3, eps=0.001, momentum=0.01)
            blk3[2][0] = nn.Conv2d(exp3, 24, 1, bias=False)
        C = {2: 24, 3: 24, 4: 40, 5: 40, 6: 40}[self.exit_layer]
        self.ms_ctx = _MultiScaleDilatedContext(C) if self.exit_layer < 4 else nn.Identity()
        self.sal = nn.Sequential(
            nn.Conv2d(C, C // 2, 1, bias=False),
            nn.BatchNorm2d(C // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(C // 2, C // 2, 3, padding=2, dilation=2, groups=C // 2, bias=False),
            nn.BatchNorm2d(C // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(C // 2, C, 1, bias=False),
            nn.BatchNorm2d(C),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, 1, 1),
        )
        self.stats = _CalibratedPatchStats(block=(32, 32), sat_thresh=0.97, tau_init=0.02)
        self.stat_encoder = nn.Sequential(
            nn.Linear(7, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(dim // 2, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.backbone_encoder = nn.Sequential(
            nn.Linear(C, dim),
            nn.LayerNorm(dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
        )
        self.ctx_fp = nn.Sequential(
            DWPointwiseMix(dim, kernel_size=3, pw_expand=1.5, dropout_p=0.1),
            DWPointwiseMix(dim, kernel_size=3, pw_expand=1.5, dropout_p=0.1),
        )
        self.wp_logT = nn.Parameter(torch.log(torch.tensor(1.2)))
        self.trunk = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
            CrossPatchAttention(dim, num_heads=2, dropout_p=0.1),
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
        )
        self.cp_head = nn.Linear(dim, 3)
        self.wp_head = nn.Linear(dim, 1)

    def forward(self, image_rgb, cm1, cm2, *, return_details=False, return_variance=False):
        img = image_rgb.float()
        if img.shape[-2:] != (384, 384):
            img = F.interpolate(img, size=(384, 384), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        b = img.size(0)
        cm_d65 = (cm2 if self.daylight_from_second_endpoint else cm1).reshape(b, 3, 3).float()
        l_d65 = (cm_d65 @ self.d65_xyz).clamp_min(ops.EPS)
        l_d65 = l_d65 / l_d65[:, 1:2]
        scale = l_d65 / l_d65.mean(dim=1, keepdim=True)
        wb = img / scale[:, :, None, None]
        flat = F.avg_pool2d(wb, kernel_size=4, stride=4).flatten(1)
        idx99 = min(flat.size(1) - 1, int(round(0.99 * (flat.size(1) - 1))))
        p99_wb = torch.sort(flat, dim=1).values[:, idx99].view(b, 1, 1, 1)
        gain_bb = (0.20 / p99_wb.clamp_min(1e-3)).clamp(1.0, 4.0)
        wb_bb = wb * gain_bb
        img_bb_lin = wb_bb / wb_bb.amax(dim=1, keepdim=True).clamp_min(1.0)
        img_bb = (img_bb_lin + 1e-6).pow(1.0 / 2.2)

        gain_st = (0.70 / p99_wb.clamp_min(1e-3)).clamp(1.0, 8.0)
        wb_st = wb * gain_st
        img_canon = wb_st / wb_st.amax(dim=1, keepdim=True).clamp_min(1.0)

        x_bb = (img_bb - self.imnet_mean) / self.imnet_std
        if self.backbone_size == 192:
            x_bb_in = F.avg_pool2d(x_bb, kernel_size=2, stride=2)
        elif self.backbone_size != 384:
            x_bb_in = F.interpolate(x_bb, size=(self.backbone_size, self.backbone_size), mode="bilinear", align_corners=False)
        else:
            x_bb_in = x_bb
        use_bf16 = x_bb.is_cuda and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            if self.pool_before > 0:
                x_mid = self.backbone[: self.pool_before](x_bb_in)
                x_mid = F.avg_pool2d(x_mid, kernel_size=2, stride=2)
                stem = self.backbone[self.pool_before :](x_mid)
            else:
                stem = self.backbone(x_bb_in)  # B x 24 x 48 (384), 32 (256), or 24 (192)
            if self.exit_layer < 4:
                cs = self.ctx_size
                if stem.shape[-1] == cs * 2:
                    pooled = F.avg_pool2d(stem, kernel_size=2, stride=2)
                elif stem.shape[-1] != cs:
                    pooled = F.interpolate(stem, size=(cs, cs), mode="bilinear", align_corners=False)
                else:
                    pooled = stem
                fmap = self.ms_ctx(pooled)
            else:
                fmap = stem
            S_low = torch.sigmoid(self.sal(fmap))
        S_up = F.interpolate(S_low.float(), size=(384, 384), mode="bilinear", align_corners=False).clamp(HYB_EPS, 1.0)

        c_b, m_b, mu_b, valid_frac, (Nh, Nw) = self.stats(img_canon, img, S_up)
        kh, kw = fmap.size(2) // Nh, fmap.size(3) // Nw
        with torch.amp.autocast("cuda", enabled=use_bf16, dtype=torch.bfloat16):
            stat_feat = self.stat_encoder(torch.cat((c_b, m_b, mu_b.unsqueeze(-1)), dim=-1))
            Fp = F.avg_pool2d(fmap, kernel_size=(kh, kw), stride=(kh, kw)).permute(0, 2, 3, 1).reshape(b, Nh * Nw, fmap.size(1))
            Fp_proj = self.backbone_encoder(Fp)
            Fp2d = Fp_proj.view(b, Nh, Nw, self.dim).permute(0, 3, 1, 2).contiguous()
            Fp_mixed = self.ctx_fp(Fp2d).permute(0, 2, 3, 1).reshape(b, Nh * Nw, self.dim)
            trunk_out = self.trunk(torch.cat((stat_feat, Fp_mixed), dim=-1))
            Cp = F.softplus(self.cp_head(trunk_out).float())
            w_logits = self.wp_head(trunk_out).float().squeeze(-1)
            T = torch.clamp(self.wp_logT.exp().float(), 0.2, 2.0)

        has_valid = valid_frac >= 0.02
        any_valid = has_valid.any(dim=1, keepdim=True)
        masked_logits = torch.where(has_valid | (~any_valid), w_logits / T, torch.full_like(w_logits, -1e4))
        w = torch.softmax(masked_logits, dim=-1)
        L_canon = (w.unsqueeze(-1) * Cp).sum(dim=1).clamp_min(HYB_EPS)

        L_native = (L_canon * l_d65).clamp_min(HYB_EPS)
        log_L = L_native.log()
        uv_spatial = torch.stack((log_L[:, 1] - log_L[:, 0], log_L[:, 1] - log_L[:, 2]), dim=1)
        if self.training:
            self._last_patch_rgb = (Cp * l_d65[:, None, :]).clamp_min(HYB_EPS)
            self._last_patch_w = w
        if return_details or return_variance:
            log_cp = Cp.clamp_min(HYB_EPS).log()
            cp_u = log_cp[:, :, 1] - log_cp[:, :, 0]
            cp_v = log_cp[:, :, 1] - log_cp[:, :, 2]
            mu_u = (w * cp_u).sum(dim=1, keepdim=True)
            mu_v = (w * cp_v).sum(dim=1, keepdim=True)
            s_var = (w * ((cp_u - mu_u).square() + (cp_v - mu_v).square())).sum(dim=1)
            if return_details:
                return uv_spatial, w, Fp.float(), S_low.float(), s_var
            return uv_spatial, s_var
        return uv_spatial


class TinyCCCGenerator(nn.Module):
    """Compact camera-only hyper-generator producing smooth F(cm1,cm2) and B_cam(cm1,cm2).

    Produces a strictly image-independent, shift-equivariant linear CCC anchor
    logits_ccc = F(c) * N + B_cam(c) in ~11K parameters (100% constant across video frames).
    """

    _TEMPS = CameraLocusEncoder._TEMPS
    _XYZ = CameraLocusEncoder._XYZ

    def __init__(self, ccc_channels=4, embed_dim=24, input_size=64):
        super().__init__()
        self.ccc_channels = ccc_channels
        self.input_size = input_size
        inv_a, inv_d = 1.0 / 2856.0, 1.0 / 6504.0
        weights = [max(0.0, min(1.0, (1.0 / t - inv_d) / (inv_a - inv_d))) for t in self._TEMPS]
        self.register_buffer("interp_g", torch.tensor(weights, dtype=torch.float32))
        self.register_buffer("locus_xyz", torch.tensor(self._XYZ, dtype=torch.float32))

        in_dim = len(self._TEMPS) * 2 + 5  # D65-centered 9-pt locus + A-D65 delta + len + raw D65
        self.cam_mlp = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Linear(32, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.seed_grid = nn.Parameter(torch.randn(1, 16, 4, 4) * 0.05)
        self.conv1 = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.film1 = nn.Linear(embed_dim, 32)
        self.conv2 = nn.Conv2d(16, 12, kernel_size=3, padding=1)
        self.film2 = nn.Linear(embed_dim, 24)
        self.conv3 = nn.Conv2d(12, 10, kernel_size=3, padding=1)
        self.film3 = nn.Linear(embed_dim, 20)
        self.conv4 = nn.Conv2d(10, 8, kernel_size=3, padding=1)
        self.film4 = nn.Linear(embed_dim, 16)
        self.head = nn.Conv2d(8, ccc_channels + 1, kernel_size=3, padding=1)
        self.base_fb = nn.Parameter(torch.zeros(1, ccc_channels + 1, 16, 16))
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()
            for film in (self.film1, self.film2, self.film3, self.film4):
                film.weight.mul_(0.1)
                film.bias.zero_()

    def _encode_camera(self, cm1, cm2):
        m1 = cm1.reshape(-1, 1, 3, 3).float()
        m2 = cm2.reshape(-1, 1, 3, 3).float()
        g = self.interp_g.view(1, -1, 1, 1)
        cm = g * m1 + (1.0 - g) * m2
        rgb = torch.matmul(cm, self.locus_xyz.view(1, -1, 3, 1)).squeeze(-1)
        log_rgb = rgb.clamp_min(ops.EPS).log()
        u = log_rgb[:, :, 1] - log_rgb[:, :, 0]
        v = log_rgb[:, :, 1] - log_rgb[:, :, 2]
        uv = torch.stack((u, v), dim=-1)
        d65 = uv[:, 5]
        uv_rel = uv - d65.unsqueeze(1)
        delta = uv[:, 5] - uv[:, 1]
        length = torch.linalg.vector_norm(delta, dim=1, keepdim=True)
        feats = torch.cat((uv_rel.flatten(1), delta, length, d65), dim=1)
        return self.cam_mlp(feats)

    @staticmethod
    def _apply_film(x, film_out):
        gamma, beta = film_out.chunk(2, dim=1)
        return F.silu(x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None])

    def forward(self, cm1, cm2):
        b = cm1.size(0)
        e = self._encode_camera(cm1, cm2)
        x = self.seed_grid.expand(b, -1, -1, -1)
        x = F.interpolate(x, size=(8, 8), mode="bilinear", align_corners=False)
        x = self._apply_film(self.conv1(x), self.film1(e))
        x = F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)
        x = self._apply_film(self.conv2(x), self.film2(e))
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x = self._apply_film(self.conv3(x), self.film3(e))
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = self._apply_film(self.conv4(x), self.film4(e))
        fb = self.head(x) + F.interpolate(
            self.base_fb, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
        )
        return fb[:, : self.ccc_channels], fb[:, self.ccc_channels]


class network(nn.Module):
    def __init__(
        self,
        input_size=64,
        cfe_feature_num=8,
        net_depth=2,
        max_conv_depth=8,
        device="cuda",
        camera_fingerprint_mode="blackbody",
        histogram_channels=2,
        daylight_centered=False,
        daylight_from_second_endpoint=False,
        locus_shrink=0.0,
        histogram_smoothing=0.0,
        deploy_cold_extension=0.0,
        deploy_tint_shrink=0.0,
        deploy_warm_tint_damping=False,
        deploy_edge_confidence=False,
        deploy_axis_damping=False,
        ccc_unet=False,
        tiny_ccc=False,
        spatial_context=False,
        micro_spatial=False,
        micro_spatial_exit_layer=2,
        micro_spatial_backbone_size=384,
        micro_spatial_pool_before=0,
        micro_spatial_b2_exp=72,
        micro_spatial_c0=16,
        micro_spatial_b3_exp=88,
        micro_spatial_ctx_size=24,
        decoder_pw_skip=False,
        dw_sep_64=False,
        dw_sep_64_d01=False,
        dw_sep_64_dec0=False,
        dw_sep_64_d0e1=False,
        dw_sep_all=False,
        dw_sep_ultra=False,
        dw_sep_3x3=False,
        hist_half_res=False,
        learnable_fusion=False,
        subpixel_daylight=False,
    ):
        super().__init__()

        assert input_size - 2 ** math.ceil(math.log2(input_size)) == 0 and input_size >= 16

        self.input_size = input_size
        self.device = device
        self.cfe_feature_num = cfe_feature_num
        self.camera_fingerprint_mode = camera_fingerprint_mode
        self.histogram_channels = histogram_channels
        self.illuminant_prior = None
        self.adaptive_prior = None
        self.edge_locus = None
        self.daylight_centered = daylight_centered
        self.daylight_from_second_endpoint = daylight_from_second_endpoint
        self.subpixel_daylight = subpixel_daylight
        self.locus_shrink = locus_shrink
        self.histogram_smoothing = histogram_smoothing
        self.ccc_unet = ccc_unet
        self.tiny_ccc = tiny_ccc
        self.spatial_context = spatial_context
        self.micro_spatial = micro_spatial
        self.micro_spatial_exit_layer = int(micro_spatial_exit_layer)
        self.micro_spatial_backbone_size = int(micro_spatial_backbone_size)
        self.micro_spatial_pool_before = int(micro_spatial_pool_before)
        self.micro_spatial_b2_exp = int(micro_spatial_b2_exp)
        self.micro_spatial_c0 = int(micro_spatial_c0)
        self.micro_spatial_b3_exp = int(micro_spatial_b3_exp)
        self.micro_spatial_ctx_size = int(micro_spatial_ctx_size)
        self.decoder_pw_skip = bool(decoder_pw_skip)
        self.dw_sep_64 = bool(dw_sep_64)
        self.dw_sep_64_d01 = bool(dw_sep_64_d01)
        self.dw_sep_64_dec0 = bool(dw_sep_64_dec0)
        self.dw_sep_64_d0e1 = bool(dw_sep_64_d0e1)
        self.dw_sep_all = bool(dw_sep_all)
        self.dw_sep_ultra = bool(dw_sep_ultra)
        self.dw_sep_3x3 = bool(dw_sep_3x3)
        self.hist_half_res = bool(hist_half_res)
        self.learnable_fusion = learnable_fusion
        self._last_hist_rgb = None
        self._last_spatial_rgb = None
        self._last_ccc_F = None
        self._last_ccc_B = None
        if deploy_warm_tint_damping and (deploy_cold_extension, deploy_tint_shrink) != (0.25, 0.35):
            raise ValueError("Warm tint damping requires the registered 0.25/0.35 daylight readout")
        if deploy_edge_confidence and not deploy_warm_tint_damping:
            raise ValueError("Edge confidence requires the warm daylight readout")
        if deploy_axis_damping and not deploy_warm_tint_damping:
            raise ValueError("Final axis damping requires the warm daylight readout")
        self.deploy_axis_damping = deploy_axis_damping
        self.deploy_edge_confidence = deploy_edge_confidence
        self.deploy_warm_tint_damping = deploy_warm_tint_damping
        self.deploy_cold_extension = deploy_cold_extension
        self.deploy_tint_shrink = deploy_tint_shrink
        self.u_coord, self.v_coord = ops.get_uv_coord(
            self.input_size, tensor=True, device=self.device
        )

        self.net_depth = net_depth
        self.sigmoid_layer = nn.Sigmoid()
        self.tanh_layer = nn.Tanh()

        self.data_num = 1
        actual_encoder_depth = self.net_depth

        if self.ccc_unet:
            self.ccc_channel_indices = (0, 1, 3, 4) if self.histogram_channels == 5 else (0, 1, 3)
            self.ccc_channels = len(self.ccc_channel_indices)
            self.camera_encoder = CameraLocusEncoder(embed_dim=cfe_feature_num).to(device=device)
            encoder_in_channel_primary = self.ccc_channels + 2 + cfe_feature_num
            initial_conv_depth_primary = max_conv_depth
            encoder_output_channels = max_conv_depth
            bottleneck_in_channels = max_conv_depth
            self.encoder = Encoder(
                in_channel=encoder_in_channel_primary,
                first_conv_depth=initial_conv_depth_primary,
                max_conv_depth=max_conv_depth,
                data_num=self.data_num,
                depth=actual_encoder_depth,
                normalization=True,
                norm_type="BN",
            ).to(device=device)
            self.bottleneck = DoubleConvBlock(
                in_depth=bottleneck_in_channels,
                mid_depth=max_conv_depth,
                out_depth=encoder_output_channels,
                pooling=False,
                normalization_block="Second",
                normalization=True,
                norm_type="BN",
            ).to(device=device)
            self.decoder_F = Decoder(
                output_channels=self.ccc_channels,
                encoder_first_conv_depth=initial_conv_depth_primary,
                encoder_max_conv_depth=max_conv_depth,
                normalization=True,
                norm_type="BN",
                depth=actual_encoder_depth,
            ).to(device=device)
            self.decoder = Decoder(
                output_channels=1,
                encoder_first_conv_depth=initial_conv_depth_primary,
                encoder_max_conv_depth=max_conv_depth,
                normalization=True,
                norm_type="BN",
                depth=actual_encoder_depth,
            ).to(device=device)
            with torch.no_grad():
                self.decoder.final_block.conv.weight.mul_(0.1)
        elif self.tiny_ccc:
            # True 4-level MiniCCMNet (64->32->16->8->4 global receptive field, ~27K params):
            # single shared decoder outputs both filter F (4ch or 2ch) and bias B (1ch) for exact F*N + B.
            self.ccc_channel_indices = (0, 1, 3, 4) if self.histogram_channels == 5 else (0, 1)
            self.ccc_channels = len(self.ccc_channel_indices)
            self.camera_encoder = CameraLocusEncoder(embed_dim=8).to(device=device)
            ccc_in_ch = self.ccc_channels + 2 + 8  # 4 unique hist + 2 uv + 8 camera locus
            ccc_ch = 12
            self.encoder = Encoder(
                in_channel=ccc_in_ch,
                first_conv_depth=ccc_ch,
                max_conv_depth=ccc_ch,
                data_num=self.data_num,
                depth=4,
                normalization=True,
                norm_type="BN",
            ).to(device=device)
            self.bottleneck = DoubleConvBlock(
                in_depth=ccc_ch,
                mid_depth=ccc_ch,
                out_depth=ccc_ch,
                pooling=False,
                normalization_block="Second",
                normalization=False,
                norm_type="IN",
            ).to(device=device)
            self.decoder = Decoder(
                output_channels=self.ccc_channels + 1,
                encoder_first_conv_depth=ccc_ch,
                encoder_max_conv_depth=ccc_ch,
                normalization=True,
                norm_type="IN",
                depth=4,
            ).to(device=device)
            with torch.no_grad():
                self.decoder.final_block.conv.weight.mul_(0.1)
                self.decoder.final_block.conv.bias.zero_()
        else:
            encoder_in_channel_primary = self.histogram_channels + 2
            encoder_in_channel_primary += 2

            initial_conv_depth_primary = min(2 * encoder_in_channel_primary, max_conv_depth)
            if encoder_in_channel_primary <= max_conv_depth / 2:
                initial_conv_depth_primary = 2 * encoder_in_channel_primary
            else:
                initial_conv_depth_primary = max_conv_depth

            encoder_output_channels = min(
                initial_conv_depth_primary * (2 ** (actual_encoder_depth - 1)), max_conv_depth
            )
            bottleneck_in_channels = encoder_output_channels

            self.encoder = Encoder(
                in_channel=encoder_in_channel_primary,
                first_conv_depth=initial_conv_depth_primary,
                max_conv_depth=max_conv_depth,
                data_num=self.data_num,
                depth=actual_encoder_depth,
                normalization=True,
                norm_type="IN",
                dw_sep_64=self.dw_sep_64 or self.dw_sep_64_d01 or self.dw_sep_64_dec0,
                dw_sep_64_d0e1=self.dw_sep_64_d0e1,
                dw_sep_all=self.dw_sep_all or self.dw_sep_ultra,
                dw_sep_3x3=self.dw_sep_3x3,
            )
            self.encoder.to(device=device)

            self.decoder = Decoder(
                output_channels=1,
                encoder_first_conv_depth=initial_conv_depth_primary,
                encoder_max_conv_depth=max_conv_depth,
                normalization=True,
                norm_type="IN",
                depth=actual_encoder_depth,
                pw_skip=self.decoder_pw_skip,
                dw_sep_64=self.dw_sep_64,
                dw_sep_64_d01=self.dw_sep_64_d01,
                dw_sep_all=self.dw_sep_all or self.dw_sep_64_dec0 or self.dw_sep_64_d0e1 or self.dw_sep_3x3,
                dw_sep_ultra=self.dw_sep_ultra,
            )
            self.decoder.to(device=device)

            self.bottleneck = DoubleConvBlock(
                in_depth=bottleneck_in_channels,
                mid_depth=min(initial_conv_depth_primary * (2**actual_encoder_depth), max_conv_depth),
                out_depth=encoder_output_channels,
                pooling=False,
                normalization_block="Second",
                normalization=False,
                norm_type="IN",
                dw_sep=(True, True) if (self.dw_sep_ultra or self.dw_sep_3x3) else (False, False),
            )
            self.bottleneck.to(device=device)

        if self.spatial_context:
            if self.micro_spatial:
                self.spatial_encoder = MicroSpatialEncoder(
                    daylight_from_second_endpoint=daylight_from_second_endpoint,
                    exit_layer=self.micro_spatial_exit_layer,
                    dim=16 if self.micro_spatial_exit_layer >= 4 else 20,
                    backbone_size=self.micro_spatial_backbone_size,
                    pool_before=self.micro_spatial_pool_before,
                    b2_exp=self.micro_spatial_b2_exp,
                    c0=self.micro_spatial_c0,
                    b3_exp=self.micro_spatial_b3_exp,
                    ctx_size=self.micro_spatial_ctx_size,
                ).to(device=device)
            else:
                self.spatial_encoder = SpatialContextEncoder(
                    daylight_from_second_endpoint=daylight_from_second_endpoint,
                    exit_layer=6,
                    dim=64,
                ).to(device=device)
        else:
            self.spatial_encoder = None

        if self.learnable_fusion:
            self.fusion = LearnablePlanckianFusion(
                daylight_from_second_endpoint=daylight_from_second_endpoint,
            ).to(device=device)
        else:
            self.fusion = None

        self.softmax = nn.Softmax(dim=-1)

    def histogram_variance(self, P, uv):
        gu, gv = ops.from_coord_to_uv(self.input_size, self.u_coord, self.v_coord)
        return (P * ((gu - uv[:, 0:1, None]).square() + (gv - uv[:, 1:2, None]).square())).sum(dim=(1, 2))

    def base_distribution(self, model_in_N, cm1, cm2):
        batch_size = model_in_N.size(0)
        if self.histogram_smoothing:
            model_in_N = smooth_image_histograms(
                model_in_N, self.histogram_channels, self.histogram_smoothing
            )
        if self.edge_locus is not None:
            grid_u, grid_v = ops.from_coord_to_uv(self.input_size, self.u_coord, self.v_coord)
            weight = self.edge_locus.edge_reliability(cm1, cm2, grid_u, grid_v)[:, None, None]
            end = 3 if getattr(self, "_duplicate_edge_compressed", False) else 4
            model_in_N = torch.cat(
                (model_in_N[:, :, :1], model_in_N[:, :, 1:end] * weight, model_in_N[:, :, end:]),
                dim=2,
            )
        d65_uv_shift = None
        if self.tiny_ccc:
            features = model_in_N[:, 0]
            n = self.histogram_channels
            idx = list(self.ccc_channel_indices)
            if self.daylight_centered:
                daylight_cm = cm2 if self.daylight_from_second_endpoint else cm1
                if self.subpixel_daylight:
                    dy_f, dx_f, d65_uv_shift = daylight_offset_float(daylight_cm, self.input_size)
                    shifted = translated_grid_subpixel(features, dy_f, dx_f, 0.0)
                else:
                    dy, dx = daylight_offset(daylight_cm, self.input_size)
                    shifted = translated_grid(features, dy, dx, 0.0)
                n_img = shifted[:, idx]
            else:
                n_img = features[:, idx]
            uv_planes = features[:, n : n + 2]
            c_cam = self.camera_encoder(cm1, cm2)
            c_map = c_cam[:, :, None, None].expand(-1, -1, self.input_size, self.input_size)
            enc_in = torch.cat((n_img, uv_planes, c_map), dim=1).unsqueeze(1)
            latent, encoder_output = self.encoder(enc_in)
            latent = self.bottleneck(latent)
            fb = self.decoder(latent, encoder_output)
            f_filt = fb[:, : self.ccc_channels]
            b_map = fb[:, self.ccc_channels]
            if self.training:
                self._last_ccc_F = f_filt
                self._last_ccc_B = b_map
            n_fft = torch.fft.rfft2(n_img.float())
            f_in = (
                torch.fft.ifftshift(f_filt.float(), dim=(-2, -1))
                if self.daylight_centered
                else f_filt.float()
            )
            f_fft = torch.fft.rfft2(f_in)
            convolved = torch.fft.irfft2(
                n_fft * f_fft, s=(self.input_size, self.input_size)
            ).sum(dim=1)
            logits_c = convolved + b_map.float()
        else:
            if self.daylight_centered:
                daylight_cm = cm2 if self.daylight_from_second_endpoint else cm1
                features = model_in_N[:, 0]
                n = self.histogram_channels
                if self.subpixel_daylight:
                    dy_f, dx_f, d65_uv_shift = daylight_offset_float(daylight_cm, self.input_size)
                    shifted = translated_grid_subpixel(features, dy_f, dx_f, 0.0)
                else:
                    dy, dx = daylight_offset(daylight_cm, self.input_size)
                    shifted = translated_grid(features, dy, dx, 0.0)
                model_in_N = torch.cat(
                    (shifted[:, :n], features[:, n : n + 2], shifted[:, n + 2 :]), dim=1
                )[:, None]
            if self.hist_half_res:
                model_in_N = F.avg_pool2d(model_in_N[:, 0], kernel_size=2, stride=2)[:, None]
            latent, encoder_output = self.encoder(model_in_N)
            latent = self.bottleneck(latent)

            logits_c = self.decoder(latent, encoder_output)
            if self.hist_half_res:
                logits_c = F.interpolate(
                    logits_c, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
                )
            logits_c = logits_c.squeeze(1)
        if self.daylight_centered:
            if self.subpixel_daylight:
                logits = translated_grid_subpixel(logits_c[:, None], -dy_f, -dx_f, -100.0)[:, 0]
            else:
                logits = translated_grid(logits_c[:, None], -dy, -dx, -100.0)[:, 0]
        else:
            logits = logits_c
        if self.illuminant_prior is not None:
            logits = logits + self.illuminant_prior(cm1, cm2, self.input_size)
        logits = torch.clamp(logits, -100, 100)
        P = self.softmax(torch.reshape(logits, (batch_size, -1)))
        P = torch.reshape(P, logits.shape)

        if self.daylight_centered and self.subpixel_daylight and self.illuminant_prior is None:
            logits_c_clamped = torch.clamp(logits_c, -100, 100)
            P_c = self.softmax(torch.reshape(logits_c_clamped, (batch_size, -1))).reshape_as(logits_c_clamped)
            uc = torch.sum(P_c * self.u_coord, dim=[-1, -2])
            vc = torch.sum(P_c * self.v_coord, dim=[-1, -2])
            uc, vc = ops.from_coord_to_uv(self.input_size, uc, vc)
            uv = torch.stack([uc, vc], dim=1) + d65_uv_shift
        else:
            u = torch.sum(P * self.u_coord, dim=[-1, -2])
            v = torch.sum(P * self.v_coord, dim=[-1, -2])
            u, v = ops.from_coord_to_uv(self.input_size, u, v)
            uv = torch.stack([u, v], dim=1)
        return uv, P, logits

    def forward(self, N, model_in_N, cm1, cm2, *, frame_quality=None, region_features=None,
                image_rgb=None, edge_confidence_stats=None):
        """Read the illuminant from this frame's log-chroma histograms."""
        batch_size = N.shape[0]
        if self.ccc_unet:
            if self.histogram_smoothing:
                model_in_N = smooth_image_histograms(
                    model_in_N, self.histogram_channels, self.histogram_smoothing
                )
            features = model_in_N[:, 0]
            n = self.histogram_channels
            N_img = features[:, list(self.ccc_channel_indices)]
            uv_planes = features[:, n : n + 2]
            c_cam = self.camera_encoder(cm1, cm2)
            c_map = c_cam[:, :, None, None].expand(-1, -1, self.input_size, self.input_size)
            enc_in = torch.cat((N_img, uv_planes, c_map), dim=1).unsqueeze(1)
            latent, encoder_output = self.encoder(enc_in)
            latent = self.bottleneck(latent)
            F_filt = self.decoder_F(latent, encoder_output)
            B = self.decoder(latent, encoder_output).squeeze(1)
            N_fft = torch.fft.rfft2(N_img.float())
            F_fft = torch.fft.rfft2(F_filt.float())
            convolved = torch.fft.irfft2(
                N_fft * F_fft, s=(self.input_size, self.input_size)
            ).sum(dim=1)
            logits = torch.clamp(convolved + B.float(), -100.0, 100.0)
            P = self.softmax(logits.reshape(batch_size, -1)).reshape_as(logits)
            u = torch.sum(P * self.u_coord, dim=[-1, -2])
            v = torch.sum(P * self.v_coord, dim=[-1, -2])
            u, v = ops.from_coord_to_uv(self.input_size, u, v)
            uv = torch.stack([u, v], dim=1)
            if self.locus_shrink:
                uv = shrink_to_sensor_locus(uv, cm1, cm2, self.locus_shrink)
            rgb = ops.uv_to_rgb(uv, tensor=True)
            return rgb, P, F_filt, B, convolved
        uv, P, logits = self.base_distribution(model_in_N, cm1, cm2)
        self._last_hist_rgb = None
        self._last_spatial_rgb = None
        if self.spatial_encoder is not None and image_rgb is not None:
            if self.fusion is not None:
                uv_spatial, s_var = self.spatial_encoder(image_rgb, cm1, cm2, return_variance=True)
                h_var = self.histogram_variance(P, uv)
                self._last_hist_rgb = ops.uv_to_rgb(uv, tensor=True)
                self._last_spatial_rgb = ops.uv_to_rgb(uv_spatial, tensor=True)
                uv = self.fusion(uv, h_var, uv_spatial, s_var, cm1, cm2, detach_variance=self.training)
            else:
                if self.micro_spatial:
                    uv_spatial, s_var = self.spatial_encoder(image_rgb, cm1, cm2, return_variance=True)
                    h_var = self.histogram_variance(P, uv)
                    fuse_weight = ((h_var + 0.002) / ((h_var + 0.002) + 2.4 * (s_var + 0.004))).clamp(0.10, 0.55).unsqueeze(1)
                else:
                    uv_spatial = self.spatial_encoder(image_rgb, cm1, cm2)
                    fuse_weight = 0.50
                self._last_hist_rgb = ops.uv_to_rgb(uv, tensor=True)
                self._last_spatial_rgb = ops.uv_to_rgb(uv_spatial, tensor=True)
                uv = robust_fuse_uv(
                    uv,
                    uv_spatial,
                    cm1,
                    cm2,
                    daylight_from_second_endpoint=self.daylight_from_second_endpoint,
                    weight=fuse_weight,
                )
        local_uv = local_entropy = None
        if region_features is not None:
            regions = region_features.size(1)
            features = region_features.flatten(0, 1)[:, None]
            local_uv, local_p, _ = self.base_distribution(
                features,
                cm1.repeat_interleave(regions, dim=0),
                cm2.repeat_interleave(regions, dim=0),
            )
            local_uv = local_uv.unflatten(0, (batch_size, regions))
            local_entropy = -(local_p * local_p.clamp_min(1e-9).log()).sum((1, 2))
            local_entropy = (local_entropy / math.log(self.input_size**2)).reshape(
                batch_size, regions
            )
        if self.adaptive_prior is not None:
            grid_u, grid_v = ops.from_coord_to_uv(self.input_size, self.u_coord, self.v_coord)
            uv = self.adaptive_prior.refine(
                uv, P, N, cm1, cm2, grid_u, grid_v, frame_quality, local_uv, local_entropy
            )
        if self.locus_shrink:
            uv = shrink_to_sensor_locus(uv, cm1, cm2, self.locus_shrink)
        if self.deploy_cold_extension or self.deploy_tint_shrink:
            uv = curved_daylight_readout(
                uv, cm1, cm2, self.deploy_cold_extension, self.deploy_tint_shrink,
                warm_tint_damping=self.deploy_warm_tint_damping,
            )
        if self.deploy_edge_confidence:
            if edge_confidence_stats is None:
                edge_confidence_stats = edge_statistics(N[:, 1], image_rgb=image_rgb)
            uv = blend_edge_uv(uv, edge_confidence_stats)
        if self.deploy_axis_damping:
            uv = damp_daylight_axis(uv, cm1, cm2)
        rgb = ops.uv_to_rgb(uv, tensor=True)

        F = logits.new_zeros(batch_size, self.histogram_channels, self.input_size, self.input_size)
        B = torch.zeros_like(logits)
        return rgb, P, F, B, logits


class Encoder(nn.Module):
    """Encoder"""

    def __init__(
        self,
        in_channel,
        first_conv_depth=48,
        max_conv_depth=32,
        data_num=1,
        normalization=False,
        norm_type="BN",
        depth=4,
        dw_sep_64=False,
        dw_sep_64_d0e1=False,
        dw_sep_all=False,
        dw_sep_3x3=False,
    ):
        """Encoder constructor

        Args:
          in_channel: number of channels of the primary input stream (e.g., original histogram + features).
          first_conv_depth: output channels produced by the first encoder layer for the primary stream.
          max_conv_depth: maximum output channels can be produced by any conv in the encoder.
          data_num: number of input streams (1).
          normalization: boolean flag to apply normalization in the encoder.
          norm_type: 'BN' or 'IN'.
          depth: number of encoder layers.

        Returns:
          Encoder object with the selected settings.
        """
        super().__init__()
        self.encoders = nn.ModuleList([])
        self.data_num = data_num
        self.encoder_depth = depth

        if self.data_num > 1:
            self.merge_layers = nn.ModuleList([])
            self.cross_pooling = CrossPooling()  # Default merging strategy when data_num>1
        else:
            self.merge_layers = None
            self.cross_pooling = None

        for data_i in range(self.data_num):
            encoder_i = nn.ModuleList([])
            current_in_channel = in_channel
            if data_i > 0:
                current_in_channel = 4

            current_first_conv_depth = first_conv_depth
            if data_i > 0:
                current_first_conv_depth = min(2 * current_in_channel, max_conv_depth)

            if self.data_num > 1:
                merge_layers_i = nn.ModuleList([])

            skip_connections = (
                data_i == 0
            )  # Skip connections only for the primary stream (data_i=0)

            for block_j in range(self.encoder_depth):
                if block_j % 2 == 0 and normalization:
                    norm_applied = normalization
                else:
                    norm_applied = False

                if block_j == 0:
                    block_in_depth = current_in_channel
                    block_out_depth = min(current_first_conv_depth * (2**block_j), max_conv_depth)
                else:
                    ref_first_conv_depth = (
                        first_conv_depth if data_i == 0 else current_first_conv_depth
                    )
                    block_in_depth = min(
                        ref_first_conv_depth * (2 ** (block_j - 1)), max_conv_depth
                    )
                    block_out_depth = min(ref_first_conv_depth * (2**block_j), max_conv_depth)

                if dw_sep_3x3:
                    blk_kernel = 3
                    blk_dw = (False, True) if block_j == 0 else (True, True)
                elif dw_sep_64_d0e1:
                    blk_kernel = 3
                    blk_dw = (False, True)
                elif dw_sep_all:
                    blk_kernel = (1, 3) if block_j == 0 else 3
                    blk_dw = (False, True) if block_j == 0 else (True, True)
                elif dw_sep_64 and block_j == 0:
                    blk_kernel = 3
                    blk_dw = (False, True)
                else:
                    blk_kernel = 3
                    blk_dw = (False, False)
                double_conv_block = DoubleConvBlock(
                    in_depth=block_in_depth,
                    out_depth=block_out_depth,
                    kernel=blk_kernel,
                    normalization=norm_applied,
                    norm_type=norm_type,
                    normalization_block="Second",
                    return_before_pooling=skip_connections,
                    dw_sep=blk_dw,
                )
                encoder_i.append(double_conv_block)

                if self.data_num > 1 and block_j < self.encoder_depth - 1:
                    merge_in_depth = 2 * block_out_depth
                    merge_layer = ConvBlock(
                        kernel=1,
                        in_depth=merge_in_depth,
                        conv_depth=block_out_depth,
                        stride=1,
                        padding=0,
                        normalization=False,
                        norm_type=norm_type,
                        pooling=False,
                    )
                    merge_layers_i.append(merge_layer)

            self.encoders.append(encoder_i)
            if self.data_num > 1:
                self.merge_layers.append(merge_layers_i)

    def forward(self, x):
        """Forward function of Encoder module

        Args:
          x: input tensor.
             If data_num=1: B x 1 x C x H x W (e.g. C = in_channel from __init__)
             If data_num=2: B x 2 x C_i x H x W (C_0 = in_channel, C_1 = 4 for illum_hist)
             The middle dimension (1 or 2) is the data_num (stream index).

        Returns:
          y: processed data by the encoder, which is the input to the bottleneck.
          skip_connection_data: a list of processed data by each encoder for
            u-net skip connections (only from the primary stream data_j=0).
        """
        skip_connection_data = []  # Only from primary stream (j=0)
        latent_x = [None] * self.data_num  # Use a list to store latents for each stream

        for encoder_block_i in range(self.encoder_depth):
            stacked_latent_for_pooling = []  # Collect latents at this depth for pooling/merging
            for data_j in range(self.data_num):
                current_input = x[:, data_j, :, :, :] if encoder_block_i == 0 else latent_x[data_j]

                if data_j == 0:  # Primary stream, may have skip connections
                    processed_latent, latent_before_pooling = self.encoders[data_j][
                        encoder_block_i
                    ](current_input)
                    skip_connection_data.append(latent_before_pooling)
                else:  # Secondary streams, no skip connections returned from here
                    processed_latent = self.encoders[data_j][encoder_block_i](current_input)

                latent_x[data_j] = processed_latent
                if self.data_num > 1:
                    stacked_latent_for_pooling.append(latent_x[data_j])

            if self.data_num > 1:
                stacked_tensor = torch.stack(stacked_latent_for_pooling, dim=-1)
                pooled_data = self.cross_pooling(stacked_tensor)

                if encoder_block_i < (self.encoder_depth - 1):
                    for data_j in range(self.data_num):
                        merge_layer_input = torch.cat([pooled_data, latent_x[data_j]], dim=1)
                        latent_x[data_j] = self.merge_layers[data_j][encoder_block_i](
                            merge_layer_input
                        )

        if self.data_num == 1:
            y = latent_x[0]
        else:
            y = pooled_data

        skip_connection_data.reverse()  # Match U-Net decoder order
        return y, skip_connection_data


class Decoder(nn.Module):
    """Decoder"""

    def __init__(
        self,
        output_channels,
        encoder_first_conv_depth=8,
        normalization=False,
        encoder_max_conv_depth=32,
        norm_type="IN",
        depth=4,
        pw_skip=False,
        dw_sep_64=False,
        dw_sep_64_d01=False,
        dw_sep_all=False,
        dw_sep_ultra=False,
    ):
        """Decoder constructor

        Args:
          output_channels: output channels of the last layer in the decoder.
          encoder_first_conv_depth: output channels produced by the first encoder
            layer; default is 8. This and 'encoder_max_conv_depth' variables are
            used to dynamically compute the output of each corresponding decoder
            layer.
          normalization: boolean flag to apply normalization in the decoder;
            default is false.
          encoder_max_conv_depth: maximum output channels can be produced by any cov
            in the encoder; default is 32. This and 'encoder_first_conv_depth'
            variables are used to dynamically compute the output of each
            corresponding decoder layer. This variable also is used to know the
            output of the bottleneck unite.
          norm_type: when 'normalization' is set to true, the value of this variable
            (i.e., norm_type) specifies which normalization process is applied.
            'BN' refers to batch normalization and 'IN' (default) refers to instance
            normalization.
          depth: number of encoder layers; default is 4.

        Returns:
          Decoder object with the selected settings.
        """
        super().__init__()
        self.decoder = nn.ModuleList([])
        self.upsampling = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.final_block = ConvBlock(
            kernel=3,
            activation=False,
            in_depth=int(encoder_first_conv_depth / 2),
            conv_depth=output_channels,
            stride=1,
            padding=1,
        )

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        for i in range(depth):
            mid_depth = int(
                min(encoder_first_conv_depth * 2 ** (depth - 1 - i), encoder_max_conv_depth)
            )
            out_depth = int(
                min(encoder_first_conv_depth * 2 ** (depth - 2 - i), encoder_max_conv_depth)
            )
            in_depth = 2 * mid_depth

            if dw_sep_ultra:
                dec_kernel = (1, 3) if i == depth - 1 else 3
                dec_dw = (False, True) if i == depth - 1 else (True, True)
            elif dw_sep_64_d01:
                dec_kernel = 3
                dec_dw = (True, True) if i == depth - 1 else (True, False)
            else:
                dec_kernel = (1, 3) if pw_skip else 3
                dec_dw = (True, True) if (dw_sep_all or (dw_sep_64 and i == depth - 1)) else (False, False)
            double_conv_block = DoubleConvBlock(
                in_depth=in_depth,
                out_depth=out_depth,
                mid_depth=mid_depth,
                kernel=dec_kernel,
                normalization_block="Second",
                normalization=normalization,
                norm_type=norm_type,
                pooling=False,
                dw_sep=dec_dw,
            )
            self.decoder.append(double_conv_block)

    def forward(self, x, encoder_output):
        """Forward function of Decoder module

        Args:
          x: processed data by the bottleneck
          encoder_output: list of skipped data from the encoder layers

        Returns:
          tensor of one the CCC model components (i.e., F, B) emitted by the
            network.
        """
        for i, decoder_block in enumerate(self.decoder):
            x = self.upsampling(x)

            if i < len(encoder_output):
                x = torch.cat([encoder_output[i], x], dim=1)

            x = decoder_block(x)

        return self.final_block(x)


TinyUNet = network


def build(*, device, **kwargs):
    defaults = {
        "net_depth": 2,
        "max_conv_depth": 8,
        "histogram_channels": 4,
        "camera_fingerprint_mode": "colorchecker_illuminants",
    }
    defaults.update(kwargs)
    if defaults["camera_fingerprint_mode"] != "colorchecker_illuminants":
        raise ValueError("TinyUNet requires ColorChecker fingerprint inputs")
    return TinyUNet(device=device, **defaults).to(device)
