import math

import torch

from colornet import ops


def illuminant_heatmap_loss(logits, truth, sigma=1.0):
    """Cross entropy to a localized 2D Gaussian at the source GT log chroma."""
    size = logits.shape[-1]
    low, high = ops.get_hist_boundary()
    width = (high - low) / size
    bins = torch.arange(size, device=logits.device, dtype=logits.dtype)
    log_rgb = truth.clamp_min(ops.EPS).log()
    u, v = (log_rgb[:, 1:2] - log_rgb[:, [0, 2]]).unbind(1)
    column = (u - low) / width - 0.5
    row = (high - v) / width - 0.5
    inv_2s2 = -0.5 / (float(sigma) * float(sigma))
    px = torch.softmax(inv_2s2 * (bins - column[:, None]).square(), dim=1)
    py = torch.softmax(inv_2s2 * (bins - row[:, None]).square(), dim=1)
    target = py[:, :, None] * px[:, None, :]
    return -(target.flatten(1) * logits.flatten(1).log_softmax(dim=1)).sum(dim=1).mean()


def angular_error_per_sample(predicted, gt, shrink=True):
    """Compute per-sample angular error in degrees."""
    cossim = torch.clamp(
        torch.sum(predicted * gt, dim=1)
        / (torch.norm(predicted, dim=1) * torch.norm(gt, dim=1) + ops.EPS),
        -1,
        1.0,
    )
    if shrink:
        cossim = cossim * 0.9999999
    return 180.0 / math.pi * torch.acos(cossim)


def _as_batched_heatmap(heatmap):
    if heatmap.dim() == 2:
        return heatmap.unsqueeze(0)
    if heatmap.dim() == 4 and heatmap.shape[1] == 1:
        return heatmap.squeeze(1)
    if heatmap.dim() != 3:
        raise ValueError(f"Expected heatmap shape BxHxW, got {tuple(heatmap.shape)}.")
    return heatmap


def sliced_emd_loss(p1, p2):
    """Exact 4-axis Sliced 1D Earth Mover's Distance (W1) on the 2D log-chroma grid.

    Projects (B, H, W) probability maps onto u, v, u+v (approx Planckian), and u-v (approx tint)
    and computes exact closed-form 1D W1 via CDF L1 distance. Zero entropy-inflation incentive.
    """
    b, h, w = p1.shape
    low, high = ops.get_hist_boundary()
    delta = (high - low) / float(h)
    p1 = p1.float()
    p2 = p2.float()

    # 1) u-axis and v-axis marginals (exact, 64 bins, step = delta)
    u1, u2 = p1.sum(dim=1), p2.sum(dim=1)
    v1, v2 = p1.sum(dim=2), p2.sum(dim=2)
    w_u = (u1.cumsum(dim=1) - u2.cumsum(dim=1)).abs().sum(dim=1) * delta
    w_v = (v1.cumsum(dim=1) - v2.cumsum(dim=1)).abs().sum(dim=1) * delta

    # 2) Diagonal projections i+j and i-j+(w-1) (exact, h+w-1 bins, step = delta / sqrt(2))
    rows = torch.arange(h, device=p1.device)[:, None].expand(h, w)
    cols = torch.arange(w, device=p1.device)[None, :].expand(h, w)
    n_diag = h + w - 1
    idx_sum = (rows + cols).reshape(1, -1).expand(b, -1)
    idx_diff = (rows - cols + (w - 1)).reshape(1, -1).expand(b, -1)
    d1_p1 = torch.zeros(b, n_diag, device=p1.device, dtype=p1.dtype).scatter_add_(1, idx_sum, p1.flatten(1))
    d1_p2 = torch.zeros(b, n_diag, device=p1.device, dtype=p1.dtype).scatter_add_(1, idx_sum, p2.flatten(1))
    d2_p1 = torch.zeros(b, n_diag, device=p1.device, dtype=p1.dtype).scatter_add_(1, idx_diff, p1.flatten(1))
    d2_p2 = torch.zeros(b, n_diag, device=p1.device, dtype=p1.dtype).scatter_add_(1, idx_diff, p2.flatten(1))
    delta_d = delta / math.sqrt(2.0)
    w_d1 = (d1_p1.cumsum(dim=1) - d1_p2.cumsum(dim=1)).abs().sum(dim=1) * delta_d
    w_d2 = (d2_p1.cumsum(dim=1) - d2_p2.cumsum(dim=1)).abs().sum(dim=1) * delta_d

    return (0.25 * (w_u + w_v + w_d1 + w_d2)).mean()


def gt_emd_loss(probabilities, truth, u_coord, v_coord):
    """Exact closed-form 2D Earth Mover's Distance W1(P, delta_gt) in log-chroma (u, v) space."""
    size = probabilities.shape[-1]
    gu, gv = ops.from_coord_to_uv(size, u_coord, v_coord)
    log_rgb = truth.float().clamp_min(ops.EPS).log()
    u_gt = (log_rgb[:, 1] - log_rgb[:, 0])[:, None, None]
    v_gt = (log_rgb[:, 1] - log_rgb[:, 2])[:, None, None]
    dist = ((gu.squeeze()[None] - u_gt).square() + (gv.squeeze()[None] - v_gt).square() + 1e-12).sqrt()
    return (probabilities.float() * dist).sum(dim=(1, 2)).mean()


def build_heatmap_logits(N_after_conv, B):
    """Reconstruct the pre-softmax illuminant heatmap logits."""
    N_after_conv = _as_batched_heatmap(N_after_conv)
    B = _as_batched_heatmap(B)
    return torch.clamp(N_after_conv + B, -100, 100)
