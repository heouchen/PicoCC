import colour
import numpy as np


def get_colorchecker_xyz(illuminant_name="D65", adaptation_transform="CAT02"):
    """Get ColorChecker XYZ values for a given illuminant.

    Args:
      illuminant_name: Name of the illuminant (e.g., 'D65', 'A').
      adaptation_transform: Chromatic adaptation transform.

    Returns:
      np.ndarray: ColorChecker XYZ values with shape (24, 3).
    """
    colorchecker = colour.CCS_COLOURCHECKERS["ColorChecker 2005"]
    source_wp = colour.xy_to_XYZ(colorchecker.illuminant)
    target_wp_xy = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"][illuminant_name]
    target_wp = colour.xy_to_XYZ(target_wp_xy)

    xyz_values = []
    for patch_xyY in colorchecker.data.values():
        patch_xyz = colour.xyY_to_XYZ(np.asarray(patch_xyY, dtype=np.float64))
        adapted_xyz = colour.adaptation.chromatic_adaptation_VonKries(
            patch_xyz, source_wp, target_wp, transform=adaptation_transform
        )
        xyz_values.append(adapted_xyz.astype(np.float32))

    return np.stack(xyz_values, axis=0).astype(np.float32, copy=False)


def interpolate_ccm(cct, ccm1, ccm2):
    """Interpolate color correction matrix based on color temperature.

    Args:
      cct: Correlated color temperature in Kelvin.
      ccm1: Color correction matrix for illuminant 1.
      ccm2: Color correction matrix for illuminant 2.

    Returns:
      Interpolated color correction matrix.
    """
    g = (1.0 / cct - 1.0 / 6504.0) / (1.0 / 2856.0 - 1.0 / 6504.0)
    g = np.clip(g, 0.0, 1.0)
    return g * ccm1 + (1.0 - g) * ccm2


def normalize_by_green(rgb):
    """Normalize RGB values by the green channel.

    Args:
      rgb: RGB values as array-like.

    Returns:
      Normalized RGB values.
    """
    rgb = np.asarray(rgb, dtype=np.float32)
    denom = rgb[1] if abs(rgb[1]) > 1e-6 else 1e-6
    return rgb / denom
