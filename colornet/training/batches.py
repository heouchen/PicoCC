"""GPU input adapters shared by training, validation and formal prediction."""

import torch
import torch.nn.functional as F

from colornet.models import get_model_spec
from colornet.histograms import (
    build_gpu_histogram_inputs,
    brightness_histogram,
    multiscale_edge_features,
)


def prepare_inputs(
    image_rgb,
    cm1,
    cm2,
    architecture,
    *,
    brightness=False,
    multiscale_edges=False,
    frame_quality=False,
    patch_consensus=False,
):
    spec = get_model_spec(architecture)
    if image_rgb.device.type != "cuda":
        raise ValueError("Input preparation for formal execution requires CUDA")
    image_rgb = image_rgb.float()
    if spec.input_kind == "rgb":
        # The dataset supplies the already verified original NUS inputs when
        # applicable; this only resizes other native images or training crops.
        if image_rgb.shape[-2:] != (384, 384):
            image_rgb = F.interpolate(
                image_rgb, size=(384, 384), mode="bilinear", align_corners=False
            ).clamp(0, 1)
        return {"image_rgb": image_rgb.contiguous(memory_format=torch.channels_last)}
    cm1, cm2 = cm1.float(), cm2.float()
    # Retain the already-computed TinyUNet edge image for frame-local readouts.
    # The CUDA-only public timing and replay entry points use this same adapter.
    retain_edges = architecture == "tinyunet" and not multiscale_edges and not torch.is_grad_enabled()
    histogram, model_histogram, *first_edges = build_gpu_histogram_inputs(
        image_rgb,
        cm1,
        cm2,
        input_size=64,
        camera_fingerprint_mode=spec.fingerprint,
        use_ffcc_edge_histogram=spec.histogram_channels == 4,
        return_first_edges=retain_edges,
    )
    if multiscale_edges:
        histogram = multiscale_edge_features(image_rgb, histogram)
        model_histogram = torch.cat((histogram[:, None], model_histogram[:, :, 4:]), dim=2)
    if brightness:
        extra = brightness_histogram(image_rgb, histogram.shape[-1])
        histogram = torch.cat((histogram, extra), dim=1)
        model_histogram = torch.cat(
            (model_histogram[:, :, :4], extra[:, None], model_histogram[:, :, 4:]), dim=2
        )
    inputs = {
        "image_rgb": image_rgb,
        "histogram": histogram,
        "model_histogram": model_histogram,
        "cm1": cm1,
        "cm2": cm2,
    }
    if first_edges:
        inputs["first_order_edges"] = first_edges[0]
    if frame_quality:
        inputs["frame_quality"] = single_frame_quality(image_rgb)
    if patch_consensus:
        h, w = (max(1, round(0.6 * n)) for n in image_rgb.shape[-2:])
        tiles = (
            image_rgb[:, :, :h, :w],
            image_rgb[:, :, :h, -w:],
            image_rgb[:, :, -h:, :w],
            image_rgb[:, :, -h:, -w:],
        )
        grouped = torch.stack(tiles, dim=1).flatten(0, 1)
        local = prepare_inputs(
            grouped,
            cm1.repeat_interleave(4, dim=0),
            cm2.repeat_interleave(4, dim=0),
            architecture,
            brightness=brightness,
            multiscale_edges=multiscale_edges,
        )
        inputs["region_features"] = local["model_histogram"][:, 0].unflatten(0, (len(image_rgb), 4))
    return inputs


@torch.no_grad()
def single_frame_quality(image):
    """Exposure, spatial color diversity and relative contrast in the current frame."""
    peak = image.amax(dim=1)
    mean = peak.mean((1, 2))
    rms = peak.square().mean((1, 2)).sqrt()
    low = (peak < 0.015).float().mean((1, 2))
    clipped = (peak >= 0.95).float().mean((1, 2))
    difference = (
        (peak - F.avg_pool2d(peak[:, None], 3, 1, 1, count_include_pad=False)[:, 0])
        .abs()
        .mean((1, 2))
    )
    relative_contrast = (difference / mean.clamp_min(1e-6)).clamp_max(2)
    tiles = F.adaptive_avg_pool2d(image, (2, 2)).flatten(2).clamp_min(1e-6)
    log_tiles = tiles.log()
    u_spread = (log_tiles[:, 1] - log_tiles[:, 0]).std(dim=1, unbiased=False)
    v_spread = (log_tiles[:, 1] - log_tiles[:, 2]).std(dim=1, unbiased=False)
    coverage = tiles.amax(dim=1).std(dim=1, unbiased=False) / mean.clamp_min(1e-6)
    return torch.stack(
        (mean, rms, low, clipped, relative_contrast, u_spread, v_spread, coverage), dim=1
    )
