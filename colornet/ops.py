import numpy as np
import torch

EPS = 1e-9


def get_hist_boundary():
    """Return histogram boundary values.

    Returns:
      boundary_values: a list of boundary values.
    """
    boundary_values = [-2.85, 2.85]
    assert boundary_values[0] == -boundary_values[1]
    return boundary_values


def get_uv_coord(hist_size, tensor=True, normalize=False, device="cuda"):
    """Get uv-coordinate extra channels to augment each histogram.

    Args:
      hist_size: histogram dimension (scalar).
      tensor: boolean flag for input torch tensor; default is true.
      normalize: boolean flag to normalize each coordinate channel; default is false.
      device: output tensor allocation ('cuda' or 'cpu'); default is 'cuda'.

    Returns:
      u_coord: extra channel of the u coordinate values.
      v_coord: extra channel of the v coordinate values.
    """
    u_coord, v_coord = np.meshgrid(
        np.arange(-(hist_size - 1) / 2, ((hist_size - 1) / 2) + 1),
        np.arange((hist_size - 1) / 2, (-(hist_size - 1) / 2) - 1, -1),
    )
    if normalize:
        u_coord = (u_coord + ((hist_size - 1) / 2)) / (hist_size - 1)
        v_coord = (v_coord + ((hist_size - 1) / 2)) / (hist_size - 1)
    if tensor:
        u_coord = torch.from_numpy(u_coord).to(device=device, dtype=torch.float32)
        u_coord = torch.unsqueeze(u_coord, dim=0)
        u_coord.requires_grad = False
        v_coord = torch.from_numpy(v_coord).to(device=device, dtype=torch.float32)
        v_coord = torch.unsqueeze(v_coord, dim=0)
        v_coord.requires_grad = False
    return u_coord, v_coord


def from_coord_to_uv(hist_size, u, v):
    """Calculate the corresponding log-chroma values of given (u,v) coordinates.

    Args:
      hist_size: histogram dimension (scalar).
      u, v: input u,v coordinates.

    Returns:
      corresponding log-chroma values.
    """
    coord_range = get_hist_boundary()
    space_range = -coord_range[0] + coord_range[1]
    scale = space_range / hist_size
    U = u * scale
    V = v * scale
    return U, V


def uv_to_rgb(uv, tensor=False):
    """Convert log-chroma space to RGB.

    Args:
      uv: input color(s) in chroma log-chroma space.
      tensor: boolean flag for input torch tensor; default is false.

    Returns:
      color(s) in rgb space.
    """
    if tensor:
        rb = torch.exp(-uv)
        rgb = torch.stack(
            [rb[:, 0], torch.ones(rb.shape[0], dtype=uv.dtype, device=uv.device), rb[:, 1]], dim=-1
        )
        rgb = rgb / torch.unsqueeze(vect_norm(rgb, tensor), dim=-1)
        return rgb
    else:
        rb = np.exp(-uv)
        rgb = np.stack([rb[:, 0], np.ones(rb.shape[0]), rb[:, 1]], axis=-1)
        return rgb / np.transpose(np.tile(vect_norm(rgb), (3, 1)))


def vect_norm(vect, tensor=False, axis=1):
    """Compute vector norm.

    Args:
      vect: input vector(s) (float).
      tensor: boolean flag for input torch tensor; default is false.
      axis: sum axis; default is 1.

    Returns:
      vector norm.
    """
    if tensor:
        return torch.sqrt(torch.sum(vect**2, dim=axis))
    else:
        return np.sqrt(np.sum(vect**2, axis=axis))
