import random
from functools import lru_cache

import torch
import torch.nn.functional as F

from colornet import ops
from colornet.cuda_histogram import (
    fused_raw_edge_histogram,
)
from colornet.cuda_histogram import (
    is_available as triton_is_available,
)
from colornet.calibration import get_colorchecker_xyz


def clip_virtual_illuminant_torch(illum_rgb, min_value=0.2, max_value=5.0):
    """Torch equivalent of Data._clip_virtual_illuminant for batched RGB."""
    illum_rgb = torch.nan_to_num(illum_rgb, nan=min_value, posinf=max_value, neginf=min_value)
    illum_rgb = torch.clamp(illum_rgb, min=min_value, max=max_value)
    green = illum_rgb[:, 1:2]
    green = torch.where(green.abs() > 1e-6, green, torch.full_like(green, 1e-6))
    illum_rgb = illum_rgb / green
    illum_rgb = torch.nan_to_num(illum_rgb, nan=min_value, posinf=max_value, neginf=min_value)
    return torch.clamp(illum_rgb, min=min_value, max=max_value)


def build_gpu_histogram_inputs(
    image_rgb, cm1, cm2, input_size, camera_fingerprint_mode, use_ffcc_edge_histogram, *, return_first_edges=False
):
    """Build CCMNet histogram tensors from a BCHW image batch on device."""
    with torch.no_grad():
        result = build_gpu_image_histogram(image_rgb, input_size, use_ffcc_edge_histogram,
                                           return_first_edges=return_first_edges)
        if return_first_edges:
            histogram, first_edges = result
        else:
            histogram = result

        model_channels = [histogram]
        u_coord, v_coord = get_uv_coord_tensors(input_size, image_rgb.device)
        batch_size = image_rgb.shape[0]
        model_channels.extend(
            [
                u_coord.expand(batch_size, -1, -1, -1),
                v_coord.expand(batch_size, -1, -1, -1),
            ]
        )
        if camera_fingerprint_mode == "colorchecker_illuminants":
            hist_a, hist_d65 = compute_colorchecker_histograms_torch(
                cm1, cm2, input_size, image_rgb.device
            )
            model_channels.extend([hist_a.unsqueeze(1), hist_d65.unsqueeze(1)])
        elif camera_fingerprint_mode != "blackbody":
            raise ValueError(f"Unsupported camera fingerprint mode: {camera_fingerprint_mode}")

        model_histogram = torch.cat(model_channels, dim=1).unsqueeze(1)
    if return_first_edges:
        return histogram, model_histogram, first_edges
    return histogram, model_histogram


def build_gpu_image_histogram(image_rgb, input_size, use_ffcc_edge_histogram, *, return_first_edges=False):
    """Build only image-dependent CCMNet histogram channels on device."""
    with torch.no_grad():
        if (
            image_rgb.device.type == "cuda"
            and not use_ffcc_edge_histogram
            and not return_first_edges
            and triton_is_available()
        ):
            lower, upper = ops.get_hist_boundary()
            return fused_raw_edge_histogram(image_rgb, input_size, lower, upper, eps=ops.EPS)

        image_rgb = torch.where(image_rgb > 0.95, torch.zeros_like(image_rgb), image_rgb)
        edge_rgb = compute_edges_torch(image_rgb)
        histogram_channels = [
            compute_histogram_torch(image_rgb, input_size),
            compute_histogram_torch(edge_rgb, input_size),
        ]
        if use_ffcc_edge_histogram:
            edge_edge_rgb = compute_edges_torch(edge_rgb)
            histogram_channels.extend(
                [
                    histogram_channels[1],
                    compute_histogram_torch(edge_edge_rgb, input_size),
                ]
            )
        histogram = torch.stack(histogram_channels, dim=1)
        return (histogram, edge_rgb) if return_first_edges else histogram


def random_crop_batch(image_rgb, min_scale=0.5, rng=None):
    """Crop a shared random spatial window from a BCHW image batch."""
    if min_scale <= 0 or min_scale > 1:
        raise ValueError(f"min_scale must be in (0, 1], got {min_scale}")
    height, width = image_rgb.shape[-2:]
    if height <= 1 or width <= 1 or min_scale >= 1.0:
        return image_rgb

    rng = rng or random
    scale = rng.uniform(min_scale, 1.0)
    crop_h = max(1, min(height, int(round(height * scale))))
    crop_w = max(1, min(width, int(round(width * scale))))
    top = rng.randint(0, height - crop_h) if crop_h < height else 0
    left = rng.randint(0, width - crop_w) if crop_w < width else 0
    return image_rgb[:, :, top : top + crop_h, left : left + crop_w].contiguous()


def interpolate_ccm_by_cct_torch(cct, cm1, cm2):
    """Batch CCT interpolation for ColorMatrix tensors."""
    cm1 = cm1.reshape(-1, 3, 3)
    cm2 = cm2.reshape(-1, 3, 3)
    cct = cct.reshape(-1, 1, 1).to(dtype=cm1.dtype, device=cm1.device)
    cct = torch.clamp(cct, min=1000.0, max=40000.0)
    g = (1.0 / cct - 1.0 / 6504.0) / (1.0 / 2856.0 - 1.0 / 6504.0)
    g = torch.clamp(g, 0.0, 1.0)
    return g * cm1 + (1.0 - g) * cm2


def camera_rgb_to_xy_torch(camera_rgb, cm1, cm2, cct):
    """Convert predicted camera-neutral RGB to CIE xy with ColorMatrix metadata."""
    cm = interpolate_ccm_by_cct_torch(cct, cm1, cm2)
    xyz = torch.linalg.solve(cm, camera_rgb.unsqueeze(-1)).squeeze(-1)
    xyz = torch.clamp(xyz, min=ops.EPS)
    return xyz_to_xy_torch(xyz)


def xyz_to_xy_torch(xyz):
    """Convert batched XYZ values to CIE xy."""
    xyz = torch.clamp(xyz, min=ops.EPS)
    denom = torch.clamp(xyz.sum(dim=1, keepdim=True), min=ops.EPS)
    return xyz[:, :2] / denom


def compute_edges_torch(image_rgb):
    """Compute the 8-neighbor edge image used by the CPU preprocessing path."""
    image_pad = F.pad(image_rgb, (1, 1, 1, 1), mode="replicate")
    center = image_pad[:, :, 1:-1, 1:-1]
    edge_img = (
        (center - image_pad[:, :, :-2, :-2]).abs()
        + (center - image_pad[:, :, :-2, 1:-1]).abs()
        + (center - image_pad[:, :, :-2, 2:]).abs()
        + (center - image_pad[:, :, 1:-1, :-2]).abs()
        + (center - image_pad[:, :, 1:-1, 2:]).abs()
        + (center - image_pad[:, :, 2:, :-2]).abs()
        + (center - image_pad[:, :, 2:, 1:-1]).abs()
        + (center - image_pad[:, :, 2:, 2:]).abs()
    ) * 0.125
    return edge_img


def compute_histogram_torch(image_rgb, input_size):
    """Compute a batch of normalized log-chroma histograms on image_rgb.device."""
    rgb_values = image_rgb.permute(0, 2, 3, 1).reshape(image_rgb.shape[0], -1, 3)
    return compute_rgb_value_histogram_torch(rgb_values, input_size)


def compute_rgb_value_histogram_torch(rgb_values, input_size):
    """Compute normalized log-chroma histograms from BxNx3 RGB values."""
    batch_size = rgb_values.shape[0]
    lower, upper = ops.get_hist_boundary()
    valid_rgb = (
        torch.isfinite(rgb_values).all(dim=-1)
        & (rgb_values > ops.EPS).all(dim=-1)
        & (rgb_values < 1.0 - ops.EPS).all(dim=-1)
    )
    log_rgb = torch.log(rgb_values.clamp_min(ops.EPS))
    u = log_rgb[..., 1] - log_rgb[..., 0]
    v = log_rgb[..., 1] - log_rgb[..., 2]
    in_range = valid_rgb & (v >= lower) & (v <= upper) & (u >= lower) & (u <= upper)
    batch_idx, value_idx = torch.nonzero(in_range, as_tuple=True)
    scale = (upper - lower) / input_size
    row = torch.floor((v[batch_idx, value_idx] - lower) / scale).long()
    col = torch.floor((u[batch_idx, value_idx] - lower) / scale).long()
    row = torch.clamp(row, 0, input_size - 1)
    col = torch.clamp(col, 0, input_size - 1)
    row = input_size - 1 - row
    flat_idx = batch_idx * input_size * input_size + row * input_size + col
    counts = torch.bincount(flat_idx, minlength=batch_size * input_size * input_size)
    histogram = counts.reshape(batch_size, input_size, input_size).float()
    norm_factor = histogram.sum(dim=(1, 2), keepdim=True) + ops.EPS
    return torch.sqrt(histogram / norm_factor)


def compute_colorchecker_histograms_torch(cm1, cm2, input_size, device):
    """Compute ColorChecker A and D65 histogram channels on device."""
    cm1 = cm1.reshape(-1, 3, 3)
    cm2 = cm2.reshape(-1, 3, 3)
    cm_a = interpolate_ccm_torch(2856.0, cm1, cm2)
    cm_d65 = interpolate_ccm_torch(6504.0, cm1, cm2)
    xyz_a = get_colorchecker_xyz_tensor("A", device)
    xyz_d65 = get_colorchecker_xyz_tensor("D65", device)
    hist_a = compute_colorchecker_histogram_torch(cm_a, xyz_a, input_size)
    hist_d65 = compute_colorchecker_histogram_torch(cm_d65, xyz_d65, input_size)
    return hist_a, hist_d65


def interpolate_ccm_torch(cct, cm1, cm2):
    """Torch equivalent of src.calibration.interpolate_ccm for batch matrices."""
    g = (1.0 / cct - 1.0 / 6504.0) / (1.0 / 2856.0 - 1.0 / 6504.0)
    g = min(max(g, 0.0), 1.0)
    return g * cm1 + (1.0 - g) * cm2


def compute_colorchecker_histogram_torch(cm, patches_xyz, input_size):
    """Compute a batch of ColorChecker histogram channels."""
    camera_rgb = torch.matmul(patches_xyz.unsqueeze(0), cm.transpose(1, 2))
    camera_rgb = camera_rgb.clamp_min(1e-6)
    return compute_rgb_value_histogram_torch(camera_rgb, input_size)


@lru_cache(maxsize=16)
def _get_uv_coord_tensors_cached(input_size, device_string):
    device = torch.device(device_string)
    u_coord, v_coord = ops.get_uv_coord(input_size, tensor=True, normalize=True, device=device)
    return u_coord.unsqueeze(0), v_coord.unsqueeze(0)


def get_uv_coord_tensors(input_size, device):
    """Return normalized u/v coordinate tensors as B-expandable BCHW."""
    return _get_uv_coord_tensors_cached(input_size, str(device))


@lru_cache(maxsize=16)
def _get_colorchecker_xyz_tensor_cached(illuminant_name, device_string):
    device = torch.device(device_string)
    xyz = get_colorchecker_xyz(illuminant_name=illuminant_name)
    return torch.as_tensor(xyz, dtype=torch.float32, device=device)


def get_colorchecker_xyz_tensor(illuminant_name, device):
    """Return ColorChecker XYZ patches on device."""
    return _get_colorchecker_xyz_tensor_cached(illuminant_name, str(device))


@torch.no_grad()
def brightness_histogram(image, size):
    """Power-six brightness-weighted log-chroma of valid, unsaturated pixels."""
    raw = image.flatten(2)
    valid = torch.isfinite(raw).all(1) & (raw > ops.EPS).all(1) & (raw <= 0.95).all(1)
    intensity = torch.where(valid, raw.amax(1), 0.0)
    weight = (intensity / intensity.amax(1, keepdim=True).clamp_min(ops.EPS)).pow(6)
    low, high = ops.get_hist_boundary()
    logs = raw.clamp_min(ops.EPS).log()
    u, v = logs[:, 1] - logs[:, 0], logs[:, 1] - logs[:, 2]
    valid &= (u >= low) & (u <= high) & (v >= low) & (v <= high)
    col = ((u.nan_to_num() - low) * size / (high - low)).floor().long().clamp(0, size - 1)
    row = (
        size - 1 - ((v.nan_to_num() - low) * size / (high - low)).floor().long().clamp(0, size - 1)
    )
    counts = raw.new_zeros((len(raw), size * size))
    counts.scatter_add_(1, row * size + col, weight * valid)
    return (
        (counts / counts.sum(1, keepdim=True).clamp_min(ops.EPS)).sqrt().reshape(-1, 1, size, size)
    )


@torch.no_grad()
def multiscale_edge_features(image, hist):
    """Pool edge probabilities across resolutions before the square-root embedding."""
    size = hist.shape[-1]
    first = hist[:, 1].square() * 0.25
    second = hist[:, 3].square() * 0.25
    # Two coarser views of the current frame suppress texture at the sensor's
    # pixel scale. Each scale contributes a normalized color distribution.
    for stride, weight in ((2, 0.5), (4, 0.25)):
        if min(image.shape[-2:]) < stride:
            first += hist[:, 1].square() * weight
            second += hist[:, 3].square() * weight
            continue
        clean = torch.where(image > 0.95, torch.zeros_like(image), image)
        level = F.avg_pool2d(clean, stride)
        edge = compute_edges_torch(level)
        first += compute_histogram_torch(edge, size).square() * weight
        second += compute_histogram_torch(compute_edges_torch(edge), size).square() * weight
    edge = first.sqrt()
    return torch.stack((hist[:, 0], edge, edge, second.sqrt()), dim=1)
