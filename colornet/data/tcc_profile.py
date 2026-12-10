"""Mate 20 Pro main-camera profile, preserving the DNG's matrix tag order."""

import numpy as np

CAMERA = "HuaweiMate20Pro"
PROFILE_SOURCE = (
    "https://www.dkamera.de/media/videos/smartphones/huawei_mate_20_pro/"
    "25_Beispielaufnahmen_Huawei_Mate_20_Pro.dng"
)


def calibration():
    # In the LYA-L29 file illuminant 1 is D65 (21) and illuminant 2 is A (17).
    numerators = {
        "cm1": [1094, -306, -146, -442, 1388, 52, -104, 250, 600],
        "cm2": [2263, -1364, -145, -194, 1257, -56, -24, 187, 618],
        "fm1": [612, 233, 139, 199, 831, -6, 15, -224, 1049],
        "fm2": [441, 317, 226, 29, 908, 87, 9, -655, 1486],
    }
    return {
        key: np.asarray(value, np.float32).reshape(3, 3) / 1024 for key, value in numerators.items()
    }
