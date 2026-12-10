"""Integer-bin translation between native sensor and daylight-relative log chroma."""

import torch
import torch.nn.functional as F
from colornet import ops


def _sensor_uv(matrix, xyz):
    rgb = (matrix.reshape(-1, 3, 3) @ matrix.new_tensor(xyz)).clamp_min(ops.EPS).log()
    return rgb[:, 1:2] - rgb[:, [0, 2]]


def damp_daylight_axis(uv, cm_a, cm_d65):
    """Shrink the final A–D65 axial coordinate about D65 by exactly 15/16."""
    warm = _sensor_uv(cm_a, [1.09850, 1.0, 0.35585])
    cool = _sensor_uv(cm_d65, [0.95047, 1.0, 1.08883])
    axis = cool - warm
    squared = axis.square().sum(1, keepdim=True)
    projection = ((uv - cool) * axis).sum(1, keepdim=True)
    shifted = uv - (projection / squared.clamp_min(1e-16) / 16) * axis
    return torch.where(squared > 1e-16, shifted, uv)


def curved_daylight_readout(uv, cm_a, cm_d65, extension_gain, tint_shrink, *, warm_tint_damping=False):
    """Resolve tint about A–D65–D15000 and extend only the daylight side."""
    warm = _sensor_uv(cm_a, [1.09850, 1.0, 0.35585])
    cool = _sensor_uv(cm_d65, [0.95047, 1.0, 1.08883])
    # CIE D-series daylight chromaticity at 15,000 K, normalized to Y=1.
    cold = _sensor_uv(cm_d65, [0.967334099629412, 1.0, 1.733303236101148])
    length = torch.linalg.vector_norm(cool - warm, dim=1, keepdim=True)
    tangent = (cool - warm) / length.clamp_min(1e-8)
    normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
    x = ((uv - cool) * tangent).sum(1, keepdim=True)
    y = ((uv - cool) * normal).sum(1, keepdim=True)
    cold_span = ((cold - cool) * tangent).sum(1, keepdim=True)
    bend = ((cold - cool) * normal).sum(1, keepdim=True) / cold_span.clamp_min(1e-8)
    positive_x = x.clamp_min(0)
    extend = extension_gain * torch.minimum(positive_x, length / 8)
    axial = extend
    if warm_tint_damping:
        gate = (x / (length.clamp_min(1e-8) / 8)).clamp(0, 1)
        axial = extend - (1 - gate) * x / 16
        tint_shrink = tint_shrink * gate
    change_y = bend * extend - tint_shrink * (y - bend * positive_x)
    result = uv + axial * tangent + change_y * normal
    return torch.where((length > 1e-8) & (cold_span > 1e-8), result, uv)


def shrink_to_sensor_locus(uv, cm_a, cm_d65, strength):
    """Shrink the perpendicular component of native log(G/R), log(G/B).

    The two camera neutrals are the CIE 1931 2° A and D65 reference whites
    transformed by their respective XYZ-to-camera matrices. Projection onto
    the infinite line preserves temperatures extending beyond either endpoint.
    """
    a_xyz = cm_a.new_tensor([1.09850, 1.0, 0.35585])
    d65_xyz = cm_d65.new_tensor([0.95047, 1.0, 1.08883])
    warm = (cm_a.reshape(-1, 3, 3) @ a_xyz).clamp_min(ops.EPS).log()
    cool = (cm_d65.reshape(-1, 3, 3) @ d65_xyz).clamp_min(ops.EPS).log()
    warm_uv = warm[:, 1:2] - warm[:, [0, 2]]
    cool_uv = cool[:, 1:2] - cool[:, [0, 2]]
    direction = cool_uv - warm_uv
    normal = torch.stack((-direction[:, 1], direction[:, 0]), dim=1)
    # Coincident calibrated chromaticities provide no axis to constrain.
    amount = ((uv - warm_uv) * normal).sum(dim=1, keepdim=True)
    norm_sq = normal.square().sum(dim=1, keepdim=True)
    return uv - strength * normal * (amount / norm_sq.clamp_min(1e-12))


def daylight_offset(cm1, size):
    d65_xyz = cm1.new_tensor([0.95047, 1.0, 1.08883])
    rgb = (cm1.reshape(-1, 3, 3) @ d65_xyz).clamp_min(ops.EPS).log()
    low, high = ops.get_hist_boundary()
    steps = size / (high - low)
    dx = ((rgb[:, 1] - rgb[:, 0]) * steps).round().long()
    dy = ((rgb[:, 2] - rgb[:, 1]) * steps).round().long()
    return dy, dx


def daylight_offset_float(cm1, size):
    d65_xyz = cm1.new_tensor([0.95047, 1.0, 1.08883])
    rgb = (cm1.reshape(-1, 3, 3).float() @ d65_xyz.float()).clamp_min(ops.EPS).log()
    u = rgb[:, 1] - rgb[:, 0]
    v = rgb[:, 1] - rgb[:, 2]
    low, high = ops.get_hist_boundary()
    steps = size / (high - low)
    dx = u * steps
    dy = -v * steps
    return dy, dx, torch.stack((u, v), dim=1)


def translated_grid_subpixel(values, dy, dx, fill=0.0):
    """Bilinearly sample values at (y + dy, x + dx) with exact sub-pixel alignment."""
    b, _, h, w = values.shape
    dtype = values.dtype
    base_y = (2.0 * (torch.arange(h, device=values.device, dtype=torch.float32) + 0.5) / h) - 1.0
    base_x = (2.0 * (torch.arange(w, device=values.device, dtype=torch.float32) + 0.5) / w) - 1.0
    gy = base_y[None, :, None] + (2.0 * dy.float() / h)[:, None, None]
    gx = base_x[None, None, :] + (2.0 * dx.float() / w)[:, None, None]
    grid = torch.stack((gx.expand(b, h, w), gy.expand(b, h, w)), dim=-1)
    if fill == 0.0:
        return F.grid_sample(
            values.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).to(dtype)
    shifted = F.grid_sample(
        values.float() - fill, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return (shifted + fill).to(dtype)


def translated_grid(values, dy, dx, fill):
    """Read values at grid + offset. Pixels outside the grid use a constant."""
    b, c, h, w = values.shape
    y = torch.arange(h, device=values.device)[None, :] + dy[:, None]
    x = torch.arange(w, device=values.device)[None, :] + dx[:, None]
    valid = ((y >= 0) & (y < h))[:, :, None] & ((x >= 0) & (x < w))[:, None, :]
    indices = y.clamp(0, h - 1)[:, :, None] * w + x.clamp(0, w - 1)[:, None, :]
    shifted = values.flatten(2).gather(2, indices.reshape(b, 1, h * w).expand(-1, c, -1))
    return torch.where(valid[:, None], shifted.reshape_as(values), fill)
