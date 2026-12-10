"""Map DNG tag order to the A/D65 endpoint order used in physical camera rendering."""

from colornet.calibration import interpolate_ccm
from colornet.data.protocols import DATASETS
from colornet.data.tcc_profile import CAMERA

# The 13 native profiles match calibration_metadata.json (EXIF 17,21).
# The Mate 20 Pro profile preserves its original DNG tag order (EXIF 21,17).
NATIVE_ILLUMINANTS = {c: (17, 21) for cameras in DATASETS.values() for c in cameras}
NATIVE_ILLUMINANTS[CAMERA] = (21, 17)


def physical_calibration(name, matrices, illuminants=None):
    """Return both CM and FM in A,D65 order without modifying the DNG profile."""
    order = NATIVE_ILLUMINANTS.get(name) if illuminants is None else tuple(illuminants)
    if order == (17, 21):
        return matrices
    if order == (21, 17):
        return {
            "cm1": matrices["cm2"],
            "cm2": matrices["cm1"],
            "fm1": matrices["fm2"],
            "fm2": matrices["fm1"],
        }
    raise ValueError(f"Require DNG A/D65 calibration illuminant tags for {name}, got {order}")


def physical_metadata(metadata, matrices):
    """Reconstruct source matrices at the cached CCT from calibrated physical endpoints."""
    cct = metadata["cct"]
    return {
        **metadata,
        **matrices,
        "cm": interpolate_ccm(cct, matrices["cm1"], matrices["cm2"]),
        "fm": interpolate_ccm(cct, matrices["fm1"], matrices["fm2"]),
    }
