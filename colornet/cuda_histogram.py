"""Fused CUDA histogram preprocessing for CCMNet training."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only without Triton
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _raw_edge_histogram_kernel(
        image_ptr,
        counts_ptr,
        height,
        width,
        pixel_count,
        hist_size: tl.constexpr,
        lower: tl.constexpr,
        upper: tl.constexpr,
        block_size: tl.constexpr,
    ):
        batch_idx = tl.program_id(0)
        block_idx = tl.program_id(1)
        pixel_idx = block_idx * block_size + tl.arange(0, block_size)
        pixel_mask = pixel_idx < pixel_count
        row = pixel_idx // width
        col = pixel_idx - row * width

        image_batch_offset = batch_idx * 3 * pixel_count
        red = tl.load(image_ptr + image_batch_offset + pixel_idx, mask=pixel_mask, other=0.0)
        green = tl.load(
            image_ptr + image_batch_offset + pixel_count + pixel_idx, mask=pixel_mask, other=0.0
        )
        blue = tl.load(
            image_ptr + image_batch_offset + 2 * pixel_count + pixel_idx, mask=pixel_mask, other=0.0
        )
        red = tl.where(red > 0.95, 0.0, red)
        green = tl.where(green > 0.95, 0.0, green)
        blue = tl.where(blue > 0.95, 0.0, blue)

        edge_red = tl.zeros((block_size,), dtype=tl.float32)
        edge_green = tl.zeros((block_size,), dtype=tl.float32)
        edge_blue = tl.zeros((block_size,), dtype=tl.float32)
        for delta_row in tl.static_range(-1, 2):
            for delta_col in tl.static_range(-1, 2):
                if delta_row != 0 or delta_col != 0:
                    neighbor_row = tl.maximum(0, tl.minimum(row + delta_row, height - 1))
                    neighbor_col = tl.maximum(0, tl.minimum(col + delta_col, width - 1))
                    neighbor_idx = neighbor_row * width + neighbor_col
                    neighbor_red = tl.load(
                        image_ptr + image_batch_offset + neighbor_idx, mask=pixel_mask, other=0.0
                    )
                    neighbor_green = tl.load(
                        image_ptr + image_batch_offset + pixel_count + neighbor_idx,
                        mask=pixel_mask,
                        other=0.0,
                    )
                    neighbor_blue = tl.load(
                        image_ptr + image_batch_offset + 2 * pixel_count + neighbor_idx,
                        mask=pixel_mask,
                        other=0.0,
                    )
                    neighbor_red = tl.where(neighbor_red > 0.95, 0.0, neighbor_red)
                    neighbor_green = tl.where(neighbor_green > 0.95, 0.0, neighbor_green)
                    neighbor_blue = tl.where(neighbor_blue > 0.95, 0.0, neighbor_blue)
                    edge_red += tl.abs(red - neighbor_red)
                    edge_green += tl.abs(green - neighbor_green)
                    edge_blue += tl.abs(blue - neighbor_blue)
        edge_red *= 0.125
        edge_green *= 0.125
        edge_blue *= 0.125

        max_float = 3.402823466e38
        eps = 1e-9
        raw_valid = (
            pixel_mask
            & (red == red)
            & (green == green)
            & (blue == blue)
            & (tl.abs(red) <= max_float)
            & (tl.abs(green) <= max_float)
            & (tl.abs(blue) <= max_float)
            & (red > eps)
            & (green > eps)
            & (blue > eps)
            & (red < 1.0 - eps)
            & (green < 1.0 - eps)
            & (blue < 1.0 - eps)
        )
        raw_u = tl.log(tl.maximum(green, eps)) - tl.log(tl.maximum(red, eps))
        raw_v = tl.log(tl.maximum(green, eps)) - tl.log(tl.maximum(blue, eps))
        raw_valid &= (raw_u >= lower) & (raw_u <= upper) & (raw_v >= lower) & (raw_v <= upper)

        edge_valid = (
            pixel_mask
            & (edge_red == edge_red)
            & (edge_green == edge_green)
            & (edge_blue == edge_blue)
            & (tl.abs(edge_red) <= max_float)
            & (tl.abs(edge_green) <= max_float)
            & (tl.abs(edge_blue) <= max_float)
            & (edge_red > eps)
            & (edge_green > eps)
            & (edge_blue > eps)
            & (edge_red < 1.0 - eps)
            & (edge_green < 1.0 - eps)
            & (edge_blue < 1.0 - eps)
        )
        edge_u = tl.log(tl.maximum(edge_green, eps)) - tl.log(tl.maximum(edge_red, eps))
        edge_v = tl.log(tl.maximum(edge_green, eps)) - tl.log(tl.maximum(edge_blue, eps))
        edge_valid &= (edge_u >= lower) & (edge_u <= upper) & (edge_v >= lower) & (edge_v <= upper)

        scale = (upper - lower) / hist_size
        raw_u = tl.where(raw_valid, raw_u, lower)
        raw_v = tl.where(raw_valid, raw_v, lower)
        raw_col = tl.floor((raw_u - lower) / scale).to(tl.int32)
        raw_row = tl.floor((raw_v - lower) / scale).to(tl.int32)
        raw_col = tl.maximum(0, tl.minimum(raw_col, hist_size - 1))
        raw_row = hist_size - 1 - tl.maximum(0, tl.minimum(raw_row, hist_size - 1))

        edge_u = tl.where(edge_valid, edge_u, lower)
        edge_v = tl.where(edge_valid, edge_v, lower)
        edge_col = tl.floor((edge_u - lower) / scale).to(tl.int32)
        edge_row = tl.floor((edge_v - lower) / scale).to(tl.int32)
        edge_col = tl.maximum(0, tl.minimum(edge_col, hist_size - 1))
        edge_row = hist_size - 1 - tl.maximum(0, tl.minimum(edge_row, hist_size - 1))

        hist_area = hist_size * hist_size
        counts_batch_offset = batch_idx * 2 * hist_area
        tl.atomic_add(
            counts_ptr + counts_batch_offset + raw_row * hist_size + raw_col, 1.0, mask=raw_valid
        )
        tl.atomic_add(
            counts_ptr + counts_batch_offset + hist_area + edge_row * hist_size + edge_col,
            1.0,
            mask=edge_valid,
        )


def fused_raw_edge_histogram(image_rgb, hist_size, lower, upper, eps=1e-9):
    """Return normalized raw/edge histograms for contiguous CUDA BCHW input."""
    if triton is None:
        raise RuntimeError("Triton is not available.")
    if image_rgb.device.type != "cuda" or image_rgb.dtype != torch.float32:
        raise ValueError("Fused histogram requires a CUDA float32 tensor.")
    if image_rgb.dim() != 4 or image_rgb.shape[1] != 3:
        raise ValueError(f"Expected BCHW RGB input, got {tuple(image_rgb.shape)}.")

    image_rgb = image_rgb.contiguous()
    batch_size, _, height, width = image_rgb.shape
    pixel_count = height * width
    counts = torch.zeros(
        batch_size, 2, hist_size, hist_size, dtype=torch.float32, device=image_rgb.device
    )
    block_size = 256
    grid = (batch_size, triton.cdiv(pixel_count, block_size))
    _raw_edge_histogram_kernel[grid](
        image_rgb,
        counts,
        height,
        width,
        pixel_count,
        hist_size=hist_size,
        lower=lower,
        upper=upper,
        block_size=block_size,
        num_warps=8,
    )
    norm = counts.sum(dim=(2, 3), keepdim=True) + eps
    return torch.sqrt(counts / norm)


def is_available():
    return triton is not None and torch.cuda.is_available()
