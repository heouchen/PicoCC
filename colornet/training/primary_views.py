"""One supervised source view per image: crop and same-camera relighting."""

import hashlib
import random

import numpy as np
import torch
import torch.nn.functional as F

from colornet.histograms import random_crop_batch
from colornet.training.sampling import stream_seed

MODES = ("primary_crop", "primary_relight", "primary_crop_relight")


def local_light_plan(
    rows, query_indices, task, epoch, probability=0.5, *, principal_directions=None
):
    """Balanced signed one-bin source-light perturbations; no label pool."""
    if not 0 <= probability <= 1 or len(set(query_indices)) != len(query_indices):
        raise ValueError("Use unique queries and a valid local-light probability")
    indices = np.asarray(query_indices, dtype=np.int64)
    count = round(len(indices) * probability)
    flags = np.zeros(len(rows), dtype=bool)
    requested = np.zeros(len(indices), dtype=bool)
    requested[:count] = True
    requested = np.random.default_rng(stream_seed(task, epoch, "local_light_flags")).permutation(
        requested
    )
    flags[indices] = requested
    directions = np.resize(np.arange(4), count)
    directions = np.random.default_rng(
        stream_seed(task, epoch, "local_light_direction")
    ).permutation(directions)
    shifts = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])[directions]
    if principal_directions is not None:
        vectors = np.array(
            [principal_directions[rows[i]["camera"]] for i in indices[requested]], dtype=np.float64
        )
        if (
            vectors.shape != (count, 2)
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError("Principal light directions must be finite unit UV vectors")
        shifts = np.array([-1, 1, -1, 1])[directions, None] * vectors
    gains = np.ones((len(rows), 3), dtype=np.float32)
    gains[indices[requested], 0] = np.exp(-shifts[:, 0] * (5.7 / 64)).astype(np.float32)
    gains[indices[requested], 2] = np.exp(-shifts[:, 1] * (5.7 / 64)).astype(np.float32)
    receipt = {
        "plan_sha256": hashlib.sha256(
            gains[indices].tobytes() + flags[indices].tobytes()
        ).hexdigest(),
        "probability": probability,
        "step_log_chroma": 5.7 / 64,
        "step_bins": 1,
        "planned_images": count,
        "direction_counts_u_minus_u_plus_v_minus_v_plus": np.bincount(
            directions, minlength=4
        ).tolist(),
        "pool_scope": "no reference illuminants or target information",
    }
    if principal_directions is not None:
        receipt["jitter_direction_rule"] = "source_principal"
        receipt["original_axis_choice_code_counts"] = receipt.pop(
            "direction_counts_u_minus_u_plus_v_minus_v_plus"
        )
        receipt["signed_counts_minus_plus"] = [
            int((directions % 2 == 0).sum()),
            int((directions % 2 == 1).sum()),
        ]
    return gains, flags, receipt


def stationary_gain(ratio):
    """Symmetric accept/reject: both a gain and its inverse must be allowed."""
    accepted = bool((np.abs(np.log(ratio)) <= np.log(2.0)).all())
    return ratio if accepted else np.ones(3, dtype=np.float64), accepted


def _index_digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _replace_high_references(pools, cameras, references, requested, cct, fraction, task, epoch):
    """Replace active, previously non-high draws using independent seed-42 streams."""
    high_pools = {
        cam: sorted(i for i in pool if 10000 <= cct[i] < 25000) for cam, pool in pools.items()
    }
    high_ids = {i for pool in high_pools.values() for i in pool}
    eligible = np.array([bool(high_pools[cam]) for cam in cameras], dtype=bool) & requested
    initial_high = np.isin(references, sorted(high_ids)) & requested
    options = np.flatnonzero(eligible & ~initial_high)
    mask_rng = np.random.default_rng(stream_seed(task, epoch, "high_cct_replace"))
    positions = np.sort(mask_rng.choice(options, round(len(options) * fraction), replace=False))
    ref_rng = np.random.default_rng(stream_seed(task, epoch, "high_cct_reference"))
    for pos in positions:
        refs = high_pools[cameras[pos]]
        references[pos] = refs[ref_rng.integers(len(refs))]
    final_high = initial_high.copy()
    final_high[positions] = True
    return high_pools, initial_high, final_high, positions


def _high_reference_receipt(
    high_pools,
    query_ids,
    cameras,
    references,
    gains,
    requested,
    initial_high,
    final_high,
    changed,
    ratio,
    fraction,
    exponent,
):
    active_high_refs = references[final_high]
    by_camera = {}
    for camera, high_pool in high_pools.items():
        active = requested & (cameras == camera)
        high = final_high & active
        high_refs = references[high]
        gain = gains[query_ids[high]]
        before = np.log(ratio[high])
        after = before - np.log(gain.astype(np.float64))
        by_camera[camera] = dict(
            high_pool_indices=high_pool,
            requested=int(active.sum()),
            eligible_nonhigh=int((active & ~initial_high).sum()) if high_pool else 0,
            replaced=int((cameras[changed] == camera).sum()),
            high_requests=len(high_refs),
            high_reference_use_counts={str(i): int((high_refs == i).sum()) for i in high_pool},
            unique_high_references=len(np.unique(high_refs)),
            requested_reference_indices_sha256=_index_digest(references[active]),
            active_gains_sha256=hashlib.sha256(gains[query_ids[active]].tobytes()).hexdigest(),
            high_midpoint_clipped=int(((ratio[high] < 0.25) | (ratio[high] > 4)).any(axis=1).sum()),
            high_gain_clipped=int((np.abs(before * exponent) > np.log(2)).any(axis=1).sum()),
            high_nonidentity=int((gain != 1).any(axis=1).sum()),
            mean_native_log_distance_before=float(np.linalg.norm(before, axis=1).mean())
            if len(before)
            else None,
            mean_native_log_distance_after=float(np.linalg.norm(after, axis=1).mean())
            if len(after)
            else None,
        )
    return dict(
        replacement_fraction=fraction,
        high_log_chroma_interpolation=exponent,
        pool_scope="same-camera source_train",
        reference_cct_half_open_K=[10000, 25000],
        requested_indices_sha256=_index_digest(query_ids[requested]),
        changed_query_indices_sha256=_index_digest(query_ids[changed]),
        all_reference_indices_sha256=_index_digest(references),
        initial_high_requests=int(initial_high.sum()),
        eligible_nonhigh=sum(c["eligible_nonhigh"] for c in by_camera.values()),
        replaced=len(changed),
        high_requests=len(active_high_refs),
        unique_high_references=len(np.unique(active_high_refs)),
        high_query_indices=query_ids[final_high].tolist(),
        by_camera=by_camera,
    )


def _planckian_xyz_kang2002(cct):
    """Vectorized physical illuminant XYZ (Y=1): Planckian (<4000 K) smoothly blended to CIE D-series (>=4000 K)."""
    t = np.clip(np.asarray(cct, dtype=np.float64), 1667.0, 25000.0)
    t2 = t * t
    t3 = t2 * t
    # Kang 2002 Planckian locus
    xp = np.where(
        t <= 4000.0,
        -0.2661239e9 / t3 - 0.2343589e6 / t2 + 0.8776956e3 / t + 0.179910,
        -3.0258469e9 / t3 + 2.1070379e6 / t2 + 0.2226347e3 / t + 0.240390,
    )
    xp2 = xp * xp
    xp3 = xp2 * xp
    yp = np.where(
        t <= 2222.0,
        -1.1063814 * xp3 - 1.34811020 * xp2 + 2.18555832 * xp - 0.20219683,
        np.where(
            t <= 4000.0,
            -0.9549476 * xp3 - 1.37418593 * xp2 + 2.09137015 * xp - 0.16748867,
            3.0817580 * xp3 - 5.87338670 * xp2 + 3.75112997 * xp - 0.37001483,
        ),
    )
    # CIE D-series daylight locus (valid 4000..25000 K)
    td = np.clip(t, 4000.0, 25000.0)
    td2 = td * td
    td3 = td2 * td
    xd = np.where(
        td <= 7000.0,
        -4.6070e9 / td3 + 2.9678e6 / td2 + 0.09911e3 / td + 0.244063,
        -2.0064e9 / td3 + 1.9018e6 / td2 + 0.24748e3 / td + 0.237040,
    )
    yd = -3.000 * xd * xd + 2.870 * xd - 0.275
    alpha = np.clip((t - 3800.0) / 600.0, 0.0, 1.0)
    x = (1.0 - alpha) * xp + alpha * xd
    y = (1.0 - alpha) * yp + alpha * yd
    return np.stack([x / y, np.ones_like(x), (1.0 - x - y) / y], axis=-1)


def relighting_plan(
    rows,
    pool_indices,
    pool_truth,
    query_indices,
    query_truth,
    task,
    epoch,
    probability=0.5,
    rule="midpoint",
    *,
    high_cct_reference_fraction=0.0,
    high_cct_gain_exponent=0.5,
    pool_cct=None,
    calibrations=None,
    physical_endpoints=False,
):
    """Choose reference illuminants from the training pool of the same camera.

    Labels are not sampled image presentations. Query labels can additionally
    belong to a source-validation diagnostic, never to a target camera.
    """
    if not 0 <= probability <= 1 or len(set(query_indices)) != len(query_indices):
        raise ValueError("Use a valid probability and unique source queries")
    if rule not in ("midpoint", "stationary_source_swap", "cct_balanced_locus"):
        raise ValueError("Unknown same-camera illumination target rule")
    if (
        type(high_cct_reference_fraction) not in (int, float)
        or not 0 <= high_cct_reference_fraction <= 1
    ):
        raise ValueError("High-CCT reference fraction must be in [0, 1]")
    if type(high_cct_gain_exponent) not in (int, float) or not 0 <= high_cct_gain_exponent <= 1:
        raise ValueError("High-CCT gain exponent must be in [0, 1]")
    track_high = high_cct_reference_fraction != 0 or high_cct_gain_exponent != 0.5
    if track_high and (rule != "midpoint" or pool_cct is None):
        raise ValueError("High-CCT sampling requires source pool CCT and midpoint base gains")
    if rule == "cct_balanced_locus" and (pool_cct is None or calibrations is None):
        raise ValueError("CCT-balanced locus relighting requires source pool CCT and camera calibrations")
    pool_indices = list(pool_indices)
    pools = {}
    for index in pool_indices:
        pools.setdefault(rows[index]["camera"], []).append(index)
    truths = np.asarray([pool_truth[i] for i in pool_indices], dtype=np.float64)
    if not np.isfinite(truths).all() or not (truths > 0).all():
        raise ValueError("Source relighting needs positive finite source-training illuminants")
    rng = np.random.default_rng(stream_seed(task, epoch, "primary_relight_pool"))
    query_ids = np.asarray(query_indices, dtype=np.int64)
    cameras = np.asarray([rows[i]["camera"] for i in query_ids])
    if not set(cameras) <= pools.keys():
        raise ValueError("Relighting references cannot use a target or unknown camera")
    references = np.asarray(
        [pools[c][rng.integers(len(pools[c]))] for c in cameras], dtype=np.int64
    )
    requested = np.zeros(len(query_ids), dtype=bool)
    requested[: round(len(query_ids) * probability)] = True
    requested = np.random.default_rng(
        stream_seed(task, epoch, "primary_relight_flags")
    ).permutation(requested)
    if track_high:
        high_pools, initial_high, final_high, changed = _replace_high_references(
            pools,
            cameras,
            references,
            requested,
            pool_cct,
            high_cct_reference_fraction,
            task,
            epoch,
        )
    original = np.asarray([query_truth[i] for i in query_ids], dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(original).all() or not (original > 0).all():
        raise ValueError("Relighting queries require known positive source labels")
    reference = np.asarray([pool_truth[i] for i in references], dtype=np.float64).reshape(-1, 3)
    ratio = (reference / reference[:, 1:2]) / (original / original[:, 1:2])
    gains = np.ones((len(rows), 3), dtype=np.float32)
    flags = np.zeros(len(rows), dtype=bool)
    flags[query_ids] = requested
    if rule == "midpoint":
        gains[query_ids] = np.clip(np.sqrt(ratio), 0.5, 2.0)
        if high_cct_gain_exponent != 0.5:
            gains[query_ids[final_high]] = np.clip(ratio[final_high] ** high_cct_gain_exponent, 0.5, 2.0)
    elif rule == "cct_balanced_locus":
        locus_rng = np.random.default_rng(stream_seed(task, epoch, "cct_balanced_locus"))
        # Build per-camera CCT-stratified source-train pools (zero target data).
        strata_edges = (0.0, 3500.0, 5000.0, 6500.0, 10000.0, 1e9)
        cam_strata = {}
        for cam, members in pools.items():
            bins = []
            for lo, hi in zip(strata_edges[:-1], strata_edges[1:]):
                bucket = [idx for idx in members if lo <= pool_cct[idx] < hi]
                if bucket:
                    bins.append(bucket)
            cam_strata[cam] = bins
        use_locus = locus_rng.random(len(query_ids)) < 0.5
        # Branch A: CCT-stratified full source swap (preserves non-Planckian source tints).
        strat_refs = np.empty(len(query_ids), dtype=np.int64)
        for pos, cam in enumerate(cameras):
            bins = cam_strata[cam]
            bucket = bins[locus_rng.integers(len(bins))]
            strat_refs[pos] = bucket[locus_rng.integers(len(bucket))]
        strat_truth = np.asarray([pool_truth[i] for i in strat_refs], dtype=np.float64)
        strat_gain = np.clip((strat_truth / strat_truth[:, 1:2]) / (original / original[:, 1:2]), 0.5, 2.0)
        # Branch B: Mired-uniform physical Planckian locus relighting (2300 K .. 14000 K) + mild tint jitter.
        inv_t = locus_rng.uniform(1.0 / 14000.0, 1.0 / 2300.0, size=len(query_ids))
        target_cct = 1.0 / inv_t
        xyz = _planckian_xyz_kang2002(target_cct)
        warm_key, day_key = ("cm1", "cm2") if physical_endpoints else ("cm2", "cm1")
        cm_warm = np.stack([calibrations[c][warm_key] for c in cameras], axis=0).astype(np.float64)
        cm_day = np.stack([calibrations[c][day_key] for c in cameras], axis=0).astype(np.float64)
        g = np.clip((inv_t - 1.0 / 6504.0) / (1.0 / 2856.0 - 1.0 / 6504.0), 0.0, 1.0)[:, None, None]
        cm_t = g * cm_warm + (1.0 - g) * cm_day
        target_rgb = np.einsum("nij,nj->ni", cm_t, xyz).clip(1e-6, None)
        target_rgb = target_rgb / target_rgb[:, 1:2]
        # Small log-chroma tint jitter so off-locus lights (LED/fluorescent) are represented.
        tint = np.exp(locus_rng.normal(0.0, 0.025, size=(len(query_ids), 2)))
        target_rgb[:, 0] *= tint[:, 0]
        target_rgb[:, 2] *= tint[:, 1]
        locus_gain = np.clip(target_rgb / (original / original[:, 1:2]), 0.5, 2.0)
        combined = np.where(use_locus[:, None], locus_gain, strat_gain)
        gains[query_ids] = combined.astype(np.float32)
    else:
        accepted_count = 0
        for position, index in enumerate(query_ids):
            gains[index], accepted = stationary_gain(ratio[position])
            accepted_count += int(accepted and requested[position])
    plan_hash = hashlib.sha256(gains[query_ids].tobytes() + flags[query_ids].tobytes()).hexdigest()
    receipt = {
        "relight_plan_sha256": plan_hash,
        "planned_relight_requests": int(requested.sum()),
        "pool_scope": "same-camera source-training illuminants only",
        "log_chroma_interpolation": 0.5,
        "relative_gain_bounds": [0.5, 2.0],
        "probability": probability,
    }
    if rule == "cct_balanced_locus":
        receipt.update(
            {
                "relighting_rule": rule,
                "log_chroma_interpolation": 1.0,
                "locus_cct_range_K": [2300.0, 14000.0],
                "locus_fraction": 0.5,
            }
        )
    if track_high:
        receipt["high_cct_reference"] = _high_reference_receipt(
            high_pools,
            query_ids,
            cameras,
            references,
            gains,
            requested,
            initial_high,
            final_high,
            changed,
            ratio,
            high_cct_reference_fraction,
            high_cct_gain_exponent,
        )
    if rule == "stationary_source_swap":
        receipt.update(
            {
                "relighting_rule": rule,
                "log_chroma_interpolation": 1.0,
                "planned_accepted_proposals": accepted_count,
                "planned_nonidentity_requests": int(
                    (flags & (np.abs(gains - 1) > 1e-7).any(axis=1)).sum()
                ),
            }
        )
    return gains, flags, receipt


@torch.no_grad()
def render_diagonal_relight(images, truth, gains, flags):
    """Change image and illuminant together without channel clipping.

    A common exposure factor preserves chromaticity. Original saturated
    channels retain a >.95 sentinel, so histogram preprocessing keeps masking
    them rather than accidentally reintroducing clipped measurements.
    """
    exposure = 0.94 / gains.amax(dim=1).clamp_min(1.0)
    relit = images * gains[:, :, None, None] * exposure[:, None, None, None]
    relit = torch.where(images > 0.95, torch.ones_like(relit), relit)
    values = torch.where(flags[:, None, None, None], relit, images)
    illuminants = F.normalize(truth * gains, dim=1)
    return values, torch.where(flags[:, None], illuminants, truth)


class PrimaryViews:
    def __init__(
        self,
        store,
        task,
        metadata,
        mode,
        crop_min_scale=0.5,
        relighting_rule="midpoint",
        *,
        high_cct_reference_fraction=0.0,
        high_cct_gain_exponent=0.5,
        local_light_jitter=False,
        local_light_directions=None,
        calibrations=None,
        physical_endpoints=False,
    ):
        if mode not in MODES:
            raise ValueError("Unknown primary-view experiment")
        self.rows, self.task, self.mode = store.rows, task, mode
        self.indices = store.tasks[task]["train_indices"]
        self.truth = {i: metadata[i]["illuminant_color_raw"] for i in self.indices}
        self.crop_min_scale = crop_min_scale
        self.relighting_rule = relighting_rule
        self.high_cct_reference_fraction = high_cct_reference_fraction
        self.high_cct_gain_exponent = high_cct_gain_exponent
        self.calibrations = calibrations
        self.physical_endpoints = physical_endpoints
        self.pool_cct = (
            {i: float(metadata[i]["cct"]) for i in self.indices}
            if high_cct_reference_fraction
            or high_cct_gain_exponent != 0.5
            or relighting_rule == "cct_balanced_locus"
            else None
        )
        self.local_light_jitter = local_light_jitter
        self.local_light_directions = local_light_directions
        self.has_crop = mode in ("primary_crop", "primary_crop_relight")
        self.has_relight = mode in ("primary_relight", "primary_crop_relight")

    def begin_epoch(self, epoch):
        self.crop_rng = random.Random(stream_seed(self.task, epoch, "primary_crop"))
        self.processed_images = self.crop_images = self.relight_requests = self.batches = (
            self.nonidentity_requests
        ) = 0
        self.plan = {"relight_plan_sha256": None, "planned_relight_requests": 0}
        self.local_jitter_images = 0
        if self.local_light_jitter:
            self.local_gains, self.local_flags, self.local_plan = local_light_plan(
                self.rows,
                self.indices,
                self.task,
                epoch,
                principal_directions=self.local_light_directions,
            )
        if self.has_relight:
            self.gains, self.flags, self.plan = relighting_plan(
                self.rows,
                self.indices,
                self.truth,
                self.indices,
                self.truth,
                self.task,
                epoch,
                rule=self.relighting_rule,
                high_cct_reference_fraction=self.high_cct_reference_fraction,
                high_cct_gain_exponent=self.high_cct_gain_exponent,
                pool_cct=self.pool_cct,
                calibrations=self.calibrations,
                physical_endpoints=self.physical_endpoints,
            )

    def __call__(self, images, truth, indices):
        selected = indices.numpy()
        count = len(selected)
        self.processed_images += count
        self.batches += 1
        if self.has_relight:
            gains = torch.from_numpy(self.gains[selected]).to(images.device, non_blocking=True)
            flags = torch.from_numpy(self.flags[selected]).to(images.device, non_blocking=True)
            images, truth = render_diagonal_relight(images, truth, gains, flags)
            self.relight_requests += int(self.flags[selected].sum())
            if self.relighting_rule == "stationary_source_swap":
                self.nonidentity_requests += int(
                    (
                        self.flags[selected] & (np.abs(self.gains[selected] - 1) > 1e-7).any(axis=1)
                    ).sum()
                )
        if self.local_light_jitter:
            images, truth = render_diagonal_relight(
                images,
                truth,
                torch.from_numpy(self.local_gains[selected]).to(images.device, non_blocking=True),
                torch.from_numpy(self.local_flags[selected]).to(images.device, non_blocking=True),
            )
            self.local_jitter_images += int(self.local_flags[selected].sum())
        if self.has_crop and self.crop_rng.random() < 0.5:
            images = random_crop_batch(images, self.crop_min_scale, self.crop_rng)
            self.crop_images += count
        return images, truth

    def receipt(self):
        result = {
            "mode": self.mode,
            **self.plan,
            "processed_images": self.processed_images,
            "crop_images": self.crop_images,
            "relight_requests": self.relight_requests,
            "batches": self.batches,
            "crop_rng_state_sha256": hashlib.sha256(
                repr(self.crop_rng.getstate()).encode()
            ).hexdigest(),
        }
        if self.relighting_rule == "stationary_source_swap":
            result["nonidentity_requests"] = self.nonidentity_requests
        if self.local_light_jitter:
            result["local_light_jitter"] = {
                **self.local_plan,
                "processed_images": self.local_jitter_images,
            }
        return result


@torch.no_grad()
def same_light_scene_views(images, truth, batch, source_rows):
    """Exchange scenes within real-camera pairs and render each under its partner's light."""
    groups = {}
    indices = batch["index"].tolist()
    for pos, (index, virtual) in enumerate(zip(indices, batch["virtual"].tolist(), strict=True)):
        if not virtual:
            camera = source_rows[index]["camera"]
            groups.setdefault(camera, []).append(pos)
    # The incoming batch already has a seeded random order. Swap disjoint
    # pairs; an odd final member or a mixed virtual camera retains its scene.
    partners = list(range(len(images)))
    for group in groups.values():
        for left, right in zip(group[::2], group[1::2]):
            partners[left], partners[right] = right, left
    partners = torch.as_tensor(partners, device=images.device)
    rgb = truth / truth[:, 1:2]
    gains = rgb / rgb[partners]
    # Symmetric bounds keep both directions of a pair or neither.
    accepted = (gains.log().abs().amax(dim=1) <= 0.69314718) & (
        partners != torch.arange(len(images), device=images.device)
    )
    relit, _ = render_diagonal_relight(images[partners], truth[partners], gains, accepted)
    return torch.where(accepted[:, None, None, None], relit, images)
