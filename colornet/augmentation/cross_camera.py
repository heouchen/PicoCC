"""Parameters for the scene-preserving cross-camera CUDA renderer."""

import hashlib
import random

import numpy as np

from colornet.augmentation.calibration_pool import all_module_calibrations
from colornet.calibration import interpolate_ccm, normalize_by_green

AUGMENTATION_CONTRACT = "cached_released_scene_online_released_direction_all_calibrations_v2"

PHYSICAL_CONTRACT = "scene_physical_A_D65_all_calibrations_v1"


class CrossCameraAugmentor:
    def __init__(
        self,
        calibrations,
        source_cameras,
        pure_probability=0.0,
        *,
        physical_endpoints=False,
    ):
        self.physical_endpoints = physical_endpoints
        self.pure_probability = pure_probability
        self.calibrations = all_module_calibrations(calibrations)
        if len(self.calibrations) < 2 or not set(source_cameras) <= self.calibrations.keys():
            raise ValueError("Require all source cameras and at least two calibrated modules")
        self.partners = {
            camera: sorted(self.calibrations.keys() - {camera}) for camera in source_cameras
        }
        self.scenes = {}

    @staticmethod
    def source_scene(metadata, *, physical_endpoints=False):
        cct = float(metadata["cct"])
        cm1, cm2, fm1, fm2 = (
            np.asarray(metadata[k], np.float32) for k in ("cm1", "cm2", "fm1", "fm2")
        )
        for key, first, second in (("cm", cm1, cm2), ("fm", fm1, fm2)):
            warm, daylight = (first, second) if physical_endpoints else (second, first)
            expected = interpolate_ccm(cct, warm, daylight)
            if not np.allclose(metadata[key], expected, atol=2e-6, rtol=0):
                raise ValueError("Source scene matrix differs from its endpoint convention")
        gt = normalize_by_green(metadata["illuminant_color_raw"])
        xyz = np.linalg.inv(np.asarray(metadata["cm"], np.float32)) @ gt
        xyz = xyz / (xyz[1] if abs(xyz[1]) > 1e-6 else 1e-6)
        fm = np.asarray(metadata["fm"], np.float32)
        return dict(
            source_cm1=cm1,
            source_cm2=cm2,
            source_scene_fm=fm,
            source_aug_fm=fm,
            source_gt=gt,
            source_illum=gt,
            cct=np.float32(cct),
            illum_xyz=xyz,
            preserve_source=np.bool_(True),
        )

    def parameters(self, relative, metadata, *, epoch, presentation):
        identity = f"seed42/cross-camera/{relative}/{epoch}/{presentation}"
        rng = random.Random(
            int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "little")
        )
        camera = relative.rsplit("sensorname_", 1)[1].rsplit(".", 1)[0]
        partner = self.calibrations[rng.choice(self.partners[camera])]
        if relative not in self.scenes:
            self.scenes[relative] = self.source_scene(
                metadata, physical_endpoints=self.physical_endpoints
            )
        ratio = rng.random()
        if self.pure_probability and rng.random() < self.pure_probability:
            ratio = 0.0
        return {
            **self.scenes[relative],
            **{"target_" + k: v for k, v in partner.items()},
            "ratio": np.float32(ratio),
        }
