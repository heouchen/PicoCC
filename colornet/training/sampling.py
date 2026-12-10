"""Independent seed42 sample and augmentation streams; no model/device imports."""

import hashlib

import numpy as np


def stream_seed(task, epoch, purpose):
    return int.from_bytes(
        hashlib.sha256(f"seed42/{task}/{epoch}/{purpose}".encode()).digest()[:8], "little"
    )


def epoch_samples(indices, task, epoch):
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("Source training indices must be unique and nonempty")
    rng = np.random.default_rng(stream_seed(task, epoch, "sample_order"))
    return rng.permutation(indices).astype(np.int64)


def virtual_samples(task, epoch, presentations, probability):
    if not 0 <= probability <= 1:
        raise ValueError("Invalid virtual sample probability")
    mask = np.zeros(presentations, dtype=bool)
    mask[: round(presentations * probability)] = True
    return np.random.default_rng(stream_seed(task, epoch, "virtual_flags")).permutation(mask)


def arrange_light_pairs(shuffled, keys, task, epoch):
    """Keep disjoint real-camera/light pairs adjacent without adding or removing any index."""
    by_light = {}
    for i in shuffled:
        by_light.setdefault(keys[i], []).append(i)
    pairs, singles = [], []
    for group in by_light.values():
        pairs.extend(zip(group[::2], group[1::2]))
        if len(group) % 2:
            singles.append(group[-1])
    pairs.extend(zip(singles[::2], singles[1::2]))
    rng = np.random.default_rng(stream_seed(task, epoch, "light_pair_order"))
    result = [i for k in rng.permutation(len(pairs)) for i in pairs[k]]
    if len(singles) % 2:
        result.append(singles[-1])
    return result
