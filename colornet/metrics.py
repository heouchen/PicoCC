"""Shared degree-valued angular metrics; scoring is independent of Torch."""

import numpy as np


def angular_errors(predicted, truth):
    predicted, truth = np.asarray(predicted, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if (
        predicted.shape != truth.shape
        or not np.isfinite(predicted).all()
        or not np.isfinite(truth).all()
    ):
        raise ValueError("Invalid prediction/GT arrays.")
    if (np.linalg.norm(predicted, axis=1) == 0).any() or (np.linalg.norm(truth, axis=1) == 0).any():
        raise ValueError("Zero illuminant.")
    return np.degrees(
        np.arctan2(
            np.linalg.norm(np.cross(predicted, truth), axis=1), np.sum(predicted * truth, axis=1)
        )
    )


def metrics(errors):
    errors = np.asarray(errors, dtype=np.float64)
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Require finite nonempty errors.")
    q1, q2, q3 = np.percentile(errors, (25, 50, 75))
    return {
        "mean": float(errors.mean()),
        "median": float(q2),
        "tri": float((q1 + 2 * q2 + q3) / 4),
        "b25": float(errors[errors <= q1].mean()),
        "w25": float(errors[errors >= q3].mean()),
    }


def camera_metrics(errors, cameras):
    cameras = np.asarray(cameras)
    per_camera = {c: metrics(errors[cameras == c]) for c in sorted(set(cameras))}
    macro = {
        key: float(np.mean([m[key] for m in per_camera.values()]))
        for key in next(iter(per_camera.values()))
    }
    return per_camera, macro


def temporal_stability(predictions):
    """Angular changes in degrees between successive predictions of one sequence."""
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 2:
        raise ValueError("Temporal stability needs at least two consecutive RGB predictions")
    return angular_errors(values[:-1], values[1:])


def sequence_angular_variance(predictions):
    """Population mean squared angle (deg²) to the mean unit RGB direction."""
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 2:
        raise ValueError("Angular variance needs at least two RGB predictions")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Require finite nonzero illuminant directions")
    directions = values / lengths
    center = directions.mean(axis=0)
    angles = angular_errors(directions, np.broadcast_to(center, directions.shape))
    return float(np.mean(np.square(angles)))
