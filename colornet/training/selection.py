import numpy as np


def selection_mask(rows, task, reviewed_edges):
    """Transfer already-reviewed image correspondences to the fixed task roles.

    Never infer scenes from filenames or errors, never change training images.
    Previously reviewed NUS witnesses exclude6 validation images for Cube+,0
    for NUS-as-target. Remaining scenes are not certified independent.
    """
    train = {rows[i]["relative_path"] for i in task["train_indices"]}
    validation = [rows[i]["relative_path"] for i in task["validation_indices"]]
    excluded = set()
    for edge in reviewed_edges:
        left, right = edge["query_path"], edge["target_path"]
        if left in train and right in validation:
            excluded.add(right)
        if right in train and left in validation:
            excluded.add(left)
    mask = np.array([p not in excluded for p in validation], dtype=bool)
    cameras = np.array([rows[i]["camera"] for i in task["validation_indices"]])
    if any(not np.any(mask & (cameras == camera)) for camera in set(cameras)):
        raise ValueError("Known-content exclusions removed a complete source camera")
    return mask, sorted(excluded)
