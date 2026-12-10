"""Unit tests for cross-module consistency metric CMS-Δu'v'."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from colornet.calibration import interpolate_ccm
from colornet.cross_module import (
    camera_rgb_to_xyz,
    compute_cms_duv,
    pairwise_euclidean_mean,
    xyz_to_uv_prime,
)


def _mock_calibrations():
    # Two distinct synthetic camera ColorMatrix1 (A) / ColorMatrix2 (D65) profiles
    cam_a = {
        "cm1": np.array([[0.75, -0.15, -0.05], [-0.45, 1.25, 0.22], [-0.08, 0.18, 0.72]]),
        "cm2": np.array([[0.70, -0.18, -0.06], [-0.42, 1.22, 0.20], [-0.06, 0.16, 0.75]]),
    }
    cam_b = {
        "cm1": np.array([[0.90, -0.25, -0.10], [-0.35, 1.15, 0.18], [-0.05, 0.12, 0.65]]),
        "cm2": np.array([[0.85, -0.22, -0.08], [-0.38, 1.18, 0.16], [-0.04, 0.10, 0.68]]),
    }
    return {"CamA": cam_a, "CamB": cam_b}


def test_camera_rgb_to_xyz_roundtrip_consistency():
    cals = _mock_calibrations()
    # D65 standard illuminant XYZ
    xyz_d65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    uv_expected = xyz_to_uv_prime(xyz_d65)

    uvs = []
    for cam, mats in cals.items():
        cm = interpolate_ccm(6504.0, mats["cm1"], mats["cm2"])
        rgb = cm @ xyz_d65
        xyz_rec, cct_rec, _ = camera_rgb_to_xyz(rgb, mats["cm1"], mats["cm2"])
        uv_rec = xyz_to_uv_prime(xyz_rec)
        assert np.linalg.norm(uv_rec - uv_expected) < 1e-4
        assert abs(cct_rec - 6504.0) < 30.0
        uvs.append(uv_rec)

    assert pairwise_euclidean_mean(np.stack(uvs)) * 1000.0 < 0.05


def test_compute_cms_duv_perfect_and_perturbed(tmp_path: Path):
    cals = _mock_calibrations()
    xyz_d65 = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    xyz_a = np.array([1.09850, 1.00000, 0.35585], dtype=np.float64)

    rgb_a1 = interpolate_ccm(6504.0, cals["CamA"]["cm1"], cals["CamA"]["cm2"]) @ xyz_d65
    rgb_b1 = interpolate_ccm(6504.0, cals["CamB"]["cm1"], cals["CamB"]["cm2"]) @ xyz_d65
    rgb_a2 = interpolate_ccm(2856.0, cals["CamA"]["cm1"], cals["CamA"]["cm2"]) @ xyz_a
    rgb_b2 = interpolate_ccm(2856.0, cals["CamB"]["cm1"], cals["CamB"]["cm2"]) @ xyz_a

    uv_d65 = xyz_to_uv_prime(xyz_d65).tolist()
    uv_a = xyz_to_uv_prime(xyz_a).tolist()

    manifest = {
        "scenes": [
            {
                "scene_id": "s1",
                "stable_light": True,
                "members": [
                    {"relative_path": "NUS-8/a1.png", "camera": "CamA", "gt_uv_prime": uv_d65},
                    {"relative_path": "NUS-8/b1.png", "camera": "CamB", "gt_uv_prime": uv_d65},
                ],
            },
            {
                "scene_id": "s2",
                "stable_light": False,
                "members": [
                    {"relative_path": "NUS-8/a2.png", "camera": "CamA", "gt_uv_prime": uv_a},
                    {"relative_path": "NUS-8/b2.png", "camera": "CamB", "gt_uv_prime": uv_a},
                ],
            },
        ]
    }

    # Exact predictions -> CMS-Δu'v' ≈ 0
    preds = {
        "NUS-8/a1.png": rgb_a1,
        "NUS-8/b1.png": rgb_b1,
        "NUS-8/a2.png": rgb_a2,
        "NUS-8/b2.png": rgb_b2,
    }
    res_stable = compute_cms_duv(preds, cals, manifest, stable_light_only=True)
    assert res_stable["scenes_evaluated"] == 1
    assert res_stable["images_evaluated"] == 2
    assert res_stable["cms_duv_1e3"] < 0.05
    assert res_stable["res_cms_duv_1e3"] < 0.05

    res_all = compute_cms_duv(preds, cals, manifest, stable_light_only=False)
    assert res_all["scenes_evaluated"] == 2
    assert res_all["cms_duv_1e3"] < 0.05

    # Perturb CamB on s1 -> CMS-Δu'v' increases significantly
    preds_bad = dict(preds)
    preds_bad["NUS-8/b1.png"] = rgb_b1 * np.array([1.15, 1.0, 0.85])
    res_bad = compute_cms_duv(preds_bad, cals, manifest, stable_light_only=True)
    assert res_bad["cms_duv_1e3"] > 5.0
    assert res_bad["delta_mired"] > 10.0

    # Verify CSV input path matches dict input bit-for-bit
    csv_path = tmp_path / "predictions.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "camera", "pred_r", "pred_g", "pred_b"])
        for rel, vec in preds_bad.items():
            cam = "CamA" if "/a" in rel else "CamB"
            w.writerow([rel, cam, *map(float, vec)])
    manifest_path = tmp_path / "scenes.json"
    manifest_path.write_text(json.dumps(manifest))

    res_csv = compute_cms_duv(csv_path, cals, manifest_path, stable_light_only=True)
    assert res_csv["cms_duv_1e3"] == pytest.approx(res_bad["cms_duv_1e3"], rel=1e-9, abs=1e-9)
