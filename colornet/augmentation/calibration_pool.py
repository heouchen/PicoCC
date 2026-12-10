"""Full public calibration pool, independent of image/GT task membership."""

import numpy as np

CALIBRATION_SCOPE = "all_calibrated_modules"
MATRIX_KEYS = ("cm1", "cm2", "fm1", "fm2")


def all_module_calibrations(dng_info, requested_modules=None):
    if not dng_info:
        raise ValueError("Online augmentation requires a nonempty calibration library")
    modules = sorted(dng_info)
    if requested_modules is not None and set(requested_modules) != set(modules):
        raise ValueError(
            "Online augmentation uses all calibrated modules; remove the train/test module filter"
        )
    calibrations = {}
    for module in modules:
        if not all(key in dng_info[module] for key in MATRIX_KEYS):
            raise ValueError(f"Calibration module {module} requires cm1, cm2, fm1 and fm2")
        values = {key: np.asarray(dng_info[module][key], dtype=np.float32) for key in MATRIX_KEYS}
        if any(value.shape != (3, 3) or not np.isfinite(value).all() for value in values.values()):
            raise ValueError(f"Calibration module {module} requires finite 3x3 CM/FM matrices")
        calibrations[module] = values
    return calibrations


def require_same_calibration_resume(payload, contract, modules):
    if (
        payload.get("augmentation_contract") != contract
        or payload.get("augmentation_calibration_scope") != CALIBRATION_SCOPE
        or payload.get("augmentation_calibration_modules") != sorted(modules)
    ):
        raise ValueError(
            "Cannot resume across calibration protocols; start a new full-calibration run"
        )
