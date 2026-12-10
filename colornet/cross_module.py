"""Cross-module (cross-sensor) white-balance consistency metrics in CIE 1976 (u', v').

Maps camera-specific RGB illuminant predictions to device-independent CIE XYZ
using DNG dual-illuminant ColorMatrix1/2 fixed-point inversion, then evaluates
intra-scene cross-camera dispersion weighted equally across matched scenes.

Primary metric:
    CMS-Δu'v' (scaled by 1e3): mean pairwise Euclidean distance in CIE 1976 (u', v')
    among cameras capturing the same scene, averaged equally across scenes.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from colornet.augmentation.endpoints import physical_calibration
from colornet.calibration import interpolate_ccm

DEFAULT_SCENE_MANIFEST = (
    Path(__file__).resolve().parents[1] / "configs" / "nus8_cross_camera_scenes.json"
)


def _xy_to_cct_mccamy(x: float, y: float) -> float:
    """Fast McCamy approximation for initial/fallback CCT in Kelvin."""
    denom = y - 0.1858
    if abs(denom) < 1e-8:
        return 6504.0
    n = (x - 0.3320) / denom
    cct = -449.0 * (n**3) + 3525.0 * (n**2) - 6823.3 * n + 5520.33
    return float(np.clip(cct, 1500.0, 25000.0))


def uv_prime_to_cct_duv(u_prime: float, v_prime: float) -> tuple[float, float]:
    """Convert CIE 1976 (u', v') to (CCT [K], Duv) using CIE 1960 UCS."""
    u = float(u_prime)
    v = float(v_prime) * (2.0 / 3.0)
    try:
        import colour

        cct, duv = colour.uv_to_CCT(np.array([u, v], dtype=np.float64), method="Ohno 2013")
        if np.isfinite(cct) and np.isfinite(duv) and cct > 0:
            return float(np.clip(cct, 1000.0, 50000.0)), float(duv)
    except Exception:
        pass
    # Fallback via xy -> McCamy when colour is unavailable or extreme chromaticity fails.
    denom = 6.0 * u - 16.0 * v + 12.0
    if abs(denom) < 1e-12:
        return 6504.0, 0.0
    x = 9.0 * u / denom
    y = 4.0 * v / denom
    return _xy_to_cct_mccamy(x, y), 0.0


def xyz_to_uv_prime(xyz: np.ndarray) -> np.ndarray:
    """Convert CIE XYZ vector(s) (..., 3) to CIE 1976 (u', v') (..., 2)."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape[-1] != 3:
        raise ValueError(f"Expected XYZ shape (..., 3), got {xyz.shape}")
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    denom = x + 15.0 * y + 3.0 * z
    if np.any(np.abs(denom) < 1e-12):
        raise ValueError("Degenerate XYZ vector with zero (X + 15Y + 3Z)")
    u_prime = 4.0 * x / denom
    v_prime = 9.0 * y / denom
    return np.stack([u_prime, v_prime], axis=-1)


def camera_rgb_to_xyz(
    rgb: Any,
    cm1: np.ndarray,
    cm2: np.ndarray,
    *,
    max_iter: int = 12,
    tol: float = 1e-3,
) -> tuple[np.ndarray, float, float]:
    """Invert DNG ColorMatrix(CCT) via fixed-point iteration to recover CIE XYZ.

    Args:
        rgb: Positive 3-element camera-space illuminant RGB vector.
        cm1: 3x3 ColorMatrix at illuminant A (2856K).
        cm2: 3x3 ColorMatrix at illuminant D65 (6504K).
        max_iter: Maximum fixed-point iterations.
        tol: Convergence threshold on CCT in Kelvin.

    Returns:
        Tuple of (xyz_unit_sum, cct_kelvin, duv).
    """
    vec = np.asarray(rgb, dtype=np.float64).reshape(3)
    if not np.isfinite(vec).all() or np.linalg.norm(vec) == 0:
        raise ValueError(f"Invalid illuminant RGB vector: {rgb}")
    cm1_f = np.asarray(cm1, dtype=np.float64).reshape(3, 3)
    cm2_f = np.asarray(cm2, dtype=np.float64).reshape(3, 3)

    cct = 5000.0
    duv = 0.0
    xyz = np.array([0.3127, 0.3290, 0.3583], dtype=np.float64)
    for _ in range(max_iter):
        cm = interpolate_ccm(cct, cm1_f, cm2_f)
        xyz_raw = np.linalg.solve(cm, vec)
        s = float(np.sum(xyz_raw))
        if not np.isfinite(s) or abs(s) < 1e-12:
            raise ValueError("Singular or degenerate ColorMatrix inversion")
        xyz = xyz_raw / s
        uv_p = xyz_to_uv_prime(xyz)
        new_cct, duv = uv_prime_to_cct_duv(float(uv_p[0]), float(uv_p[1]))
        if abs(new_cct - cct) < tol:
            cct = new_cct
            break
        cct = new_cct
    return xyz, cct, duv


def load_camera_cm_endpoints(calibrations: str | Path | Mapping[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    """Normalize DNG calibration library or pre-parsed calibration dict into {camera: {cm1, cm2}}.

    Accepts either:
      - Path to dng_info.json (keys ColorMatrix1 / ColorMatrix2)
      - Dict loaded from dng_info.json
      - Dict returned by Config.calibrations() (keys cm1 / cm2 in A/D65 order)
    """
    if isinstance(calibrations, (str, Path)):
        raw = json.loads(Path(calibrations).read_text())
    else:
        raw = calibrations

    result: dict[str, dict[str, np.ndarray]] = {}
    for camera, entry in raw.items():
        if not isinstance(entry, Mapping):
            continue
        if "cm1" in entry and "cm2" in entry:
            cm1 = np.asarray(entry["cm1"], dtype=np.float64).reshape(3, 3)
            cm2 = np.asarray(entry["cm2"], dtype=np.float64).reshape(3, 3)
            result[camera] = {"cm1": cm1, "cm2": cm2}
        elif "ColorMatrix1" in entry and "ColorMatrix2" in entry:
            parsed = {
                "cm1": np.asarray(entry["ColorMatrix1"], dtype=np.float64).reshape(3, 3),
                "cm2": np.asarray(entry["ColorMatrix2"], dtype=np.float64).reshape(3, 3),
                "fm1": np.asarray(entry.get("ForwardMatrix1", np.eye(3)), dtype=np.float64).reshape(3, 3),
                "fm2": np.asarray(entry.get("ForwardMatrix2", np.eye(3)), dtype=np.float64).reshape(3, 3),
            }
            ordered = physical_calibration(camera, parsed)
            result[camera] = {"cm1": ordered["cm1"], "cm2": ordered["cm2"]}
    if not result:
        raise ValueError("No valid camera ColorMatrix1/2 entries found in calibrations")
    return result


def load_predictions_map(
    predictions: str | Path | Mapping[str, Any] | tuple[Any, Any],
) -> dict[str, np.ndarray]:
    """Load illuminant RGB predictions into {relative_path: np.ndarray(3,)}.

    Supports:
      - Path/str to predictions.csv (columns: relative_path, pred_r, pred_g, pred_b)
      - Mapping {relative_path: (r, g, b)}
      - Tuple (relative_paths, rgb_array)
    """
    if isinstance(predictions, (str, Path)):
        out: dict[str, np.ndarray] = {}
        with Path(predictions).open(newline="") as stream:
            for row in csv.DictReader(stream):
                out[row["relative_path"]] = np.array(
                    [float(row["pred_r"]), float(row["pred_g"]), float(row["pred_b"])],
                    dtype=np.float64,
                )
        return out
    if isinstance(predictions, tuple) and len(predictions) == 2:
        paths, values = predictions
        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(paths) != len(arr):
            raise ValueError("Tuple predictions require (paths, array_Nx3) with matching lengths")
        return {str(p): arr[i] for i, p in enumerate(paths)}
    if isinstance(predictions, Mapping):
        return {str(k): np.asarray(v, dtype=np.float64).reshape(3) for k, v in predictions.items()}
    raise TypeError(f"Unsupported predictions input type: {type(predictions)}")


def pairwise_euclidean_mean(points: np.ndarray) -> float:
    """Mean pairwise Euclidean distance for an (N, D) array with N >= 2."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    n = pts.shape[0]
    if n < 2:
        raise ValueError("Pairwise distance requires at least 2 points")
    diff = pts[:, None, :] - pts[None, :, :]
    dists = np.linalg.norm(diff, axis=-1)
    iu = np.triu_indices(n, k=1)
    return float(np.mean(dists[iu]))


def centroid_rms_distance(points: np.ndarray) -> float:
    """RMS Euclidean distance of (N, D) points to their arithmetic centroid."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, None]
    if pts.shape[0] < 2:
        raise ValueError("Centroid RMS requires at least 2 points")
    center = pts.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum((pts - center) ** 2, axis=-1))))


def compute_cms_duv(
    predictions: str | Path | Mapping[str, Any] | tuple[Any, Any],
    calibrations: str | Path | Mapping[str, Any],
    scene_manifest: str | Path | Mapping[str, Any] = DEFAULT_SCENE_MANIFEST,
    *,
    scale: float = 1000.0,
    stable_light_only: bool = False,
    min_cameras: int = 2,
    include_per_scene: bool = False,
) -> dict[str, Any]:
    """Compute cross-module consistency primary metric CMS-Δu'v' (×10³ by default).

    Args:
        predictions: Model RGB predictions (predictions.csv path, dict, or (paths, Nx3)).
        calibrations: Camera ColorMatrix1/2 calibration library (dng_info.json or dict).
        scene_manifest: Frozen matched-scene JSON path or loaded dict.
        scale: Multiplier applied to Δu'v' and ΔDuv (default 1000.0, i.e., ×10³).
        stable_light_only: If True, evaluate only scenes flagged `stable_light=True`
            (filters out scenes where GT itself shifted between camera captures).
        min_cameras: Minimum matched cameras present in predictions for a scene to count.
        include_per_scene: Whether to attach detailed per-scene records.

    Returns:
        Dictionary containing:
            - cms_duv_1e3: Primary metric — scene-equal mean pairwise Δu'v' × scale.
            - cms_duv_median_1e3: Median across scenes.
            - cms_duv_p90_1e3: 90th percentile across scenes.
            - cms_duv_rms_1e3: Scene-equal mean centroid RMS Δu'v' × scale.
            - res_cms_duv_1e3: GT-residual pairwise Δu'v' × scale (if GT present in manifest).
            - delta_mired: Scene-equal mean pairwise |ΔMired| (1e6 / CCT).
            - delta_duv_1e3: Scene-equal mean pairwise |ΔDuv| × scale.
            - gt_floor_duv_1e3: GT noise floor pairwise Δu'v' × scale on evaluated scenes.
            - scenes_evaluated: Number of matched scenes scored.
            - images_evaluated: Total camera-scene images scored.
            - scale: Applied multiplier (1000.0).
            - stable_light_only: Filter flag used.
    """
    pred_map = load_predictions_map(predictions)
    cam_cal = load_camera_cm_endpoints(calibrations)
    if isinstance(scene_manifest, (str, Path)):
        manifest = json.loads(Path(scene_manifest).read_text())
    else:
        manifest = scene_manifest

    scenes = manifest.get("scenes", [])
    cms_values: list[float] = []
    rms_values: list[float] = []
    res_values: list[float] = []
    mired_values: list[float] = []
    duv_values: list[float] = []
    gt_floor_values: list[float] = []
    per_scene_records: list[dict[str, Any]] = []
    images_evaluated = 0

    for scene in scenes:
        if stable_light_only and not scene.get("stable_light", True):
            continue
        members = scene.get("members", [])
        pred_uvs = []
        gt_uvs = []
        mireds = []
        duvs = []
        used_cameras = []
        has_all_gt = True

        for member in members:
            rel = member["relative_path"]
            cam = member["camera"]
            if rel not in pred_map or cam not in cam_cal:
                continue
            xyz, cct, duv = camera_rgb_to_xyz(pred_map[rel], cam_cal[cam]["cm1"], cam_cal[cam]["cm2"])
            uv_p = xyz_to_uv_prime(xyz)
            pred_uvs.append(uv_p)
            mireds.append(1e6 / cct)
            duvs.append(duv)
            used_cameras.append(cam)
            if "gt_uv_prime" in member and member["gt_uv_prime"] is not None:
                gt_uvs.append(np.asarray(member["gt_uv_prime"], dtype=np.float64))
            else:
                has_all_gt = False

        if len(pred_uvs) < min_cameras:
            continue

        pred_uv_arr = np.stack(pred_uvs, axis=0)
        cms = pairwise_euclidean_mean(pred_uv_arr) * scale
        rms = centroid_rms_distance(pred_uv_arr) * scale
        d_mired = pairwise_euclidean_mean(np.asarray(mireds, dtype=np.float64))
        d_duv = pairwise_euclidean_mean(np.asarray(duvs, dtype=np.float64)) * scale

        cms_values.append(cms)
        rms_values.append(rms)
        mired_values.append(d_mired)
        duv_values.append(d_duv)
        images_evaluated += len(pred_uvs)

        res_cms = None
        gt_floor = None
        if has_all_gt and len(gt_uvs) == len(pred_uvs):
            gt_uv_arr = np.stack(gt_uvs, axis=0)
            res_cms = pairwise_euclidean_mean(pred_uv_arr - gt_uv_arr) * scale
            gt_floor = pairwise_euclidean_mean(gt_uv_arr) * scale
            res_values.append(res_cms)
            gt_floor_values.append(gt_floor)

        if include_per_scene:
            per_scene_records.append(
                {
                    "scene_id": scene.get("scene_id"),
                    "cameras": used_cameras,
                    "num_cameras": len(used_cameras),
                    "cms_duv_1e3": cms,
                    "cms_duv_rms_1e3": rms,
                    "res_cms_duv_1e3": res_cms,
                    "delta_mired": d_mired,
                    "delta_duv_1e3": d_duv,
                    "gt_floor_duv_1e3": gt_floor,
                }
            )

    if not cms_values:
        raise ValueError(
            "No matched cross-camera scenes could be evaluated. "
            "Check that prediction relative_path keys match the NUS-8 scene manifest."
        )

    cms_arr = np.asarray(cms_values, dtype=np.float64)
    result: dict[str, Any] = {
        "cms_duv_1e3": float(np.mean(cms_arr)),
        "cms_duv_median_1e3": float(np.median(cms_arr)),
        "cms_duv_p90_1e3": float(np.percentile(cms_arr, 90)),
        "cms_duv_rms_1e3": float(np.mean(rms_values)),
        "res_cms_duv_1e3": float(np.mean(res_values)) if res_values else None,
        "delta_mired": float(np.mean(mired_values)),
        "delta_duv_1e3": float(np.mean(duv_values)),
        "gt_floor_duv_1e3": float(np.mean(gt_floor_values)) if gt_floor_values else None,
        "scenes_evaluated": len(cms_values),
        "images_evaluated": images_evaluated,
        "scale": float(scale),
        "stable_light_only": bool(stable_light_only),
        "min_cameras": int(min_cameras),
    }
    if include_per_scene:
        result["per_scene"] = per_scene_records
    return result
