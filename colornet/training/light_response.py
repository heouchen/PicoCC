"""Render one source-training scene under two source lights in the same virtual camera."""

from collections import Counter, defaultdict
import hashlib

import numpy as np
import torch
from torch.utils.data import default_collate

from colornet.augmentation.calibration_pool import (
    CALIBRATION_SCOPE,
    all_module_calibrations,
)
from colornet.augmentation.cross_camera import CrossCameraAugmentor, PHYSICAL_CONTRACT
from colornet.augmentation.gpu import render_cross_camera
from colornet.training.losses import angular_error_per_sample
from colornet.training.sampling import stream_seed


def indices_sha256(values):
    return hashlib.sha256(
        np.asarray(values, dtype="<i8").tobytes(order="C")
    ).hexdigest()


class WarmSceneReferences:
    """Replace the neutral light in half the complete shared-scene groups."""

    def __init__(self, train, high, batch_size):
        self.task = train.task
        self.cameras = train.store.rows
        self.pool = defaultdict(list)
        for idx in sorted(train.indices):
            if train.metadata[idx]["cct"] < 3500:
                self.pool[self.cameras[idx]["camera"]].append(idx)
        if not {self.cameras[i]["camera"] for i in high} <= set(self.pool):
            raise ValueError(
                "A high reference donor lacks measured warm source-training references"
            )
        full, tail = divmod(len(train.indices), batch_size)
        self.groups_per_epoch = full * (min(4, batch_size) // 2) + min(4, tail) // 2

    def begin_epoch(self, epoch):
        self.rng = np.random.default_rng(
            stream_seed(self.task, epoch, "shared_scene_warm_reference")
        )
        self.previous = self.groups_per_epoch * epoch
        self.count = self.previous
        self.groups = []
        self.applied = []
        self.ungrouped = []

    def apply(self, rows):
        complete = len(rows) // 2
        target = (self.count + complete) // 2 - self.count // 2
        self.count += complete
        selected = (
            set(self.rng.choice(complete, target, replace=False)) if target else set()
        )
        actual = rows.copy()
        for j, first in enumerate(rows[::2]):
            batch, source, high, neutral, module, group = first.tolist()
            second = neutral
            if j in selected:
                second = int(self.rng.choice(self.pool[self.cameras[high]["camera"]]))
                actual[2 * j : 2 * j + 2, 3] = second
            other = int(rows[2 * j + 1, 1]) if j < complete else -1
            self.groups.append(
                [batch, group, source, other, high, neutral, second, module]
            )
        self.applied.append(actual)
        return actual

    def receipt(self):
        used = [r for r in self.groups if r[5] != r[6]]
        return dict(
            reference_role="source_train",
            upper_cct_exclusive_K=3500,
            sampling_stream="shared_scene_warm_reference",
            original_plan="top-level light_pairs records the original shared high/neutral draws",
            ungrouped_draws_sha256=indices_sha256(np.concatenate(self.ungrouped)),
            applied_plan_sha256=indices_sha256(np.concatenate(self.applied)),
            group_columns=[
                "batch",
                "group",
                "source_1",
                "source_2_or_minus_one",
                "high",
                "original_neutral",
                "applied_second",
                "module_index",
            ],
            groups=self.groups,
            complete_groups=self.count - self.previous,
            prior_complete_groups=self.previous,
            warm_groups=len(used),
            retained_neutral_groups=len(self.groups) - len(used),
            warm_counts=dict(sorted(Counter(str(r[6]) for r in used).items())),
        )


class PairedReferenceLights:
    def __init__(
        self,
        train,
        expected_modules,
        *,
        shared_scenes=False,
        warm_reference_batch_size=None,
    ):
        self.shared_scenes = shared_scenes
        self.task = train.task
        self.metadata = train.metadata
        self.rows = train.store.rows
        ids = train.store.tasks[self.task]["train_indices"]
        if (
            train.role != "train"
            or not train.physical_endpoints
            or list(train.indices) != list(ids)
            or set(self.metadata) != set(ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(
                "Light pairs require this task's exact physical source-training role"
            )
        self.calibrations = all_module_calibrations(
            train.calibrations, expected_modules
        )
        self.modules = sorted(self.calibrations)
        self.neutral = defaultdict(list)
        high = []
        for idx in sorted(ids):
            cct = self.metadata[idx]["cct"]
            if 10000 <= cct < 25000:
                high.append(idx)
            elif 5000 <= cct < 6504:
                self.neutral[self.rows[idx]["camera"]].append(idx)
        self.high = [i for i in high if self.rows[i]["camera"] in self.neutral]
        if not self.high:
            raise ValueError(
                "No source-training camera supplies both high and neutral references"
            )
        if warm_reference_batch_size is not None and (
            not shared_scenes or warm_reference_batch_size < 1
        ):
            raise ValueError(
                "Warm lights require shared source scenes and a positive batch size"
            )
        self.warm = (
            WarmSceneReferences(train, self.high, warm_reference_batch_size)
            if warm_reference_batch_size is not None
            else None
        )
        self.scenes = {}

    def begin_epoch(self, epoch):
        self.epoch = epoch
        self.rng = np.random.default_rng(
            stream_seed(self.task, epoch, "paired_reference_lights")
        )
        self.batches = 0
        self.routes = []
        if self.warm is not None:
            self.warm.begin_epoch(epoch)

    def sample(self, indices):
        """Return positions and realized [batch, source, high, neutral, module] rows."""
        ids = np.asarray(indices)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or len(set(ids)) != len(ids)
            or any(i not in self.metadata for i in ids)
        ):
            raise ValueError("Each batch needs distinct source-training indices")
        n = min(4, len(ids))
        positions = np.sort(self.rng.choice(len(ids), n, replace=False))
        high = self.rng.choice(self.high, n)
        neutral = [self.rng.choice(self.neutral[self.rows[i]["camera"]]) for i in high]
        modules = self.rng.integers(len(self.modules), size=n)
        self.batches += 1
        rows = np.column_stack(
            (np.full(n, self.batches), ids[positions], high, neutral, modules)
        )
        if self.warm is not None:
            self.warm.ungrouped.append(rows.copy())
        if self.shared_scenes:
            # Keep the original RNG draws and all four source positions. Adjacent
            # anchors share the first anchor's two references and pure camera.
            rows[1::2, 2:5] = rows[: n - 1 : 2, 2:5]
            rows = np.column_stack((rows, np.arange(n) // 2))
        self.routes.append(rows)
        return positions, self.warm.apply(rows) if self.warm is not None else rows

    def source_scene(self, index):
        if index not in self.scenes:
            self.scenes[index] = CrossCameraAugmentor.source_scene(
                self.metadata[index], physical_endpoints=True
            )
        return self.scenes[index]

    def render_inputs(self, batch, device):
        positions, rows = self.sample(batch["index"].tolist())
        # Both views start from the native scene, before the primary presentation's
        # crop, virtual camera, donor, or diagonal relighting.
        images = batch["image_rgb"][positions].to(device).repeat_interleave(2, dim=0)
        parameters = []
        for _, anchor, high, neutral, module in rows[:, :5]:
            source = self.source_scene(anchor)
            matrices = self.calibrations[self.modules[module]]
            for ref in (high, neutral):
                light = self.source_scene(ref)
                parameters.append(
                    {
                        **source,
                        "cct": light["cct"],
                        "illum_xyz": light["illum_xyz"],
                        "ratio": np.float32(0),
                        **{"target_" + k: v for k, v in matrices.items()},
                    }
                )
        return images, default_collate(parameters)

    def render(self, batch, device):
        images, parameters = self.render_inputs(batch, device)
        return render_cross_camera(images, parameters, physical_endpoints=True)

    def receipt(self):
        rows = np.concatenate(self.routes)
        _, sources, high, neutral, modules = rows[:, :5].T
        if len(set(sources)) != len(sources):
            raise ValueError(
                "An anchor repeated within the once-without-replacement source epoch"
            )
        module_counts = np.bincount(modules, minlength=len(self.modules)).tolist()
        receipt = dict(
            epoch=self.epoch + 1,
            seed=42,
            task=self.task,
            reference_role="source_train",
            augmentation_calibration_scope=CALIBRATION_SCOPE,
            render_contract=PHYSICAL_CONTRACT,
            modules=self.modules,
            high_cct_half_open_K=[10000, 25000],
            neutral_cct_half_open_K=[5000, 6504],
            batches=self.batches,
            pairs=len(rows),
            rendered_views=2 * len(rows),
            plan_columns=[
                "batch",
                "source",
                "high_reference",
                "neutral_reference",
                "module_index",
            ],
            plan_sha256=indices_sha256(rows),
            source_indices_sha256=indices_sha256(sources),
            high_reference_indices_sha256=indices_sha256(high),
            neutral_reference_indices_sha256=indices_sha256(neutral),
            module_indices_sha256=indices_sha256(modules),
            module_counts=dict(zip(self.modules, module_counts, strict=True)),
            high_reference_counts=dict(sorted(Counter(str(i) for i in high).items())),
            neutral_reference_counts=dict(
                sorted(Counter(str(i) for i in neutral).items())
            ),
            reference_camera_counts=dict(
                sorted(Counter(self.rows[i]["camera"] for i in high).items())
            ),
        )
        if self.shared_scenes:
            receipt["plan_columns"].append("scene_group_within_batch")
            receipt.update(
                scene_groups=sum(len(route) // 2 for route in self.routes),
                unpaired_scenes=sum(len(route) % 2 for route in self.routes),
                scene_group_indices_sha256=indices_sha256(rows[:, 5]),
            )
        if self.warm is not None:
            receipt["warm_reference"] = self.warm.receipt()
        return receipt


def light_pair_loss(base, predicted, truth, weight, scene_weight=None):
    """Interleaved high/neutral rows. The two green-normalized quotients encode Δlog chroma."""
    predicted, truth = predicted.float(), truth.float()
    absolute = angular_error_per_sample(predicted, truth).mean()

    def change(values):
        gain = values[::2] / values[1::2]
        return gain / gain[:, 1:2]

    difference = angular_error_per_sample(change(predicted), change(truth)).mean()
    paired = base.lerp(absolute + weight * difference, 0.15)
    if scene_weight is None or len(predicted) < 4:
        return paired

    # Each complete quartet is [scene 1 high/neutral, scene 2 high/neutral].
    # A trailing singleton scene retains the absolute and response terms above.
    end = len(predicted) // 4 * 4
    labels = truth[:end].reshape(-1, 2, 2, 3)
    if not torch.equal(labels[:, 0], labels[:, 1]):
        raise ValueError("Both scenes must have identical rendered GT under each light")
    if scene_weight == 0:
        return paired
    views = predicted[:end].reshape(-1, 2, 2, 3)
    scene_angles = angular_error_per_sample(
        views[:, 0].reshape(-1, 3), views[:, 1].reshape(-1, 3)
    )
    return paired + (0.15 * scene_weight) * scene_angles.mean()
