"""Confidence-weighted move towards the observed first-order edge histogram centroid."""

import torch

from colornet import ops
from colornet.histograms import compute_edges_torch


def edge_statistics(histogram, image_rgb=None, first_edges=None):
    """Two log(G/channel) bin centroids and the fixed mixing weight, per image."""
    if first_edges is None:
        if image_rgb is None:
            raise ValueError(
                "Edge confidence requires this frame's unmodified RGB or first-order edges"
            )
        first_edges = compute_edges_torch(torch.where(image_rgb > 0.95, 0.0, image_rgb))
    lo, hi = ops.get_hist_boundary()
    logs = first_edges.clamp_min(ops.EPS).log()
    u, v = logs[:, 1] - logs[:, 0], logs[:, 1] - logs[:, 2]
    support = (
        (first_edges.amin(1) > ops.EPS)
        & (first_edges.amax(1) < 1 - ops.EPS)
        & (u >= lo)
        & (u <= hi)
        & (v >= lo)
        & (v <= hi)
    )
    count = support.sum((1, 2))
    moments = (
        torch.where(support[:, None], first_edges, 0.0).double().pow(4).sum((2, 3))
    )
    p4 = (moments / count.clamp_min(1)[:, None]).pow(0.25)
    p4 = torch.where(count[:, None] > 0, p4, 1.0)
    p4 = p4 / p4[:, 1:2]
    # The stored channel is sqrt(normalized count). Recover the integer bin
    # weights on the input grid; rows run in reverse v order and columns in +u.
    counts = (histogram.double().square() * count[:, None, None]).round()
    size = counts.shape[-1]
    centers = lo + (
        torch.arange(size, device=counts.device, dtype=counts.dtype) + 0.5
    ) * ((hi - lo) / size)
    uv = (
        torch.stack((counts.sum(1) @ centers, counts.sum(2) @ centers.flip(0)), 1)
        / count.clamp_min(1)[:, None]
    )
    rb = (-uv).exp()
    rgb = torch.stack((rb[:, 0], torch.ones_like(rb[:, 0]), rb[:, 1]), 1)
    degrees = torch.rad2deg(
        torch.atan2(
            torch.linalg.vector_norm(torch.linalg.cross(p4, rgb), dim=1),
            (p4 * rgb).sum(1),
        )
    )
    return torch.cat((uv, (0.1 * torch.exp(-degrees / 4))[:, None]), 1)


def blend_edge_uv(uv, stats):
    return torch.lerp(uv.double(), stats[:, :2], stats[:, 2:3]).to(uv.dtype)
