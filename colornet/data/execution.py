"""Shared role-separated datasets and CUDA preparation for all three models."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from colornet.augmentation.endpoints import physical_metadata
from colornet.augmentation.gpu import render_cross_camera
from colornet.models import get_model_spec
from colornet.training.batches import prepare_inputs
from colornet.training.sampling import arrange_light_pairs, epoch_samples, virtual_samples


class EpochOrder:
    def __init__(self, store, task, virtual_probability=0.5, *, light_keys=None):
        self.light_keys = light_keys
        self.indices = store.tasks[task]["train_indices"]
        self.task = task
        self.virtual_probability = virtual_probability
        self.epoch = 0

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        indices = epoch_samples(self.indices, self.task, self.epoch)
        if self.light_keys:
            indices = arrange_light_pairs(indices, self.light_keys, self.task, self.epoch)
        flags = virtual_samples(self.task, self.epoch, len(indices), self.virtual_probability)
        return iter(
            (int(index), self.epoch, draw, bool(flag))
            for draw, (index, flag) in enumerate(zip(indices, flags))
        )


class ExperimentDataset(Dataset):
    def __init__(
        self,
        store,
        task,
        role,
        calibrations,
        nus_cache,
        augmentor=None,
        *,
        scene_pairs=False,
        physical_endpoints=False,
    ):
        if role not in ("train", "validation", "evaluation"):
            raise ValueError("Unknown data role")
        self.store, self.task, self.role = store, task, role
        self.indices = store.tasks[task][role + "_indices"]
        self.metadata = store.source_metadata(task, role) if role != "evaluation" else {}
        self.calibrations, self.nus_cache, self.augmentor = (
            calibrations,
            nus_cache,
            augmentor,
        )
        self.physical_endpoints = physical_endpoints
        if physical_endpoints:
            self.metadata = {
                i: physical_metadata(m, calibrations[store.rows[i]["camera"]])
                for i, m in self.metadata.items()
            }
        self.scene_pairs = scene_pairs
        self.allowed_indices = frozenset(self.indices)
        self.empty_parameters = {
            "source_gt": np.ones(3, np.float32),
            "source_scene_fm": np.eye(3, dtype=np.float32),
            "source_aug_fm": np.eye(3, dtype=np.float32),
            "source_illum": np.ones(3, np.float32),
            "illum_xyz": np.ones(3, np.float32),
            "cct": np.float32(4000),
            "ratio": np.float32(1),
            "preserve_source": np.bool_(False),
            **{
                key: np.eye(3, dtype=np.float32)
                for key in (
                    "source_cm1",
                    "source_cm2",
                    "target_cm1",
                    "target_cm2",
                    "target_fm1",
                    "target_fm2",
                )
            },
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        if isinstance(item, tuple):
            index, epoch, draw, virtual = item
        else:
            index, epoch, draw, virtual = self.indices[item], 0, item, False
        if index not in self.allowed_indices or (virtual and self.role != "train"):
            raise ValueError("Sample crossed its frozen role boundary")
        row = self.store.rows[index]
        metadata = (
            self.metadata[index] if self.role != "evaluation" else self.calibrations[row["camera"]]
        )
        image = self.store.pixels[index].astype(np.float32) / np.float32(65535)
        result = {
            "image_rgb": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),
            "cm1": np.asarray(metadata["cm1"], dtype=np.float32).reshape(9),
            "cm2": np.asarray(metadata["cm2"], dtype=np.float32).reshape(9),
            "gt": np.asarray(metadata["illuminant_color_raw"], dtype=np.float32)
            if self.role != "evaluation"
            else np.zeros(3, np.float32),
            "index": index,
            "virtual": virtual,
            "nus_index": self.nus_cache.indices.get(row["relative_path"], -1)
            if self.nus_cache is not None
            else -1,
        }
        if self.nus_cache is not None and row["dataset"] == "NUS-8" and result["nus_index"] < 0:
            raise ValueError("Corrected original NUS input is missing; fallback is forbidden")
        if self.scene_pairs:
            if self.role != "train":
                raise ValueError("Virtual scene pairs are a source-training augmentation")
            result["scene_fm"] = np.asarray(metadata["fm"], dtype=np.float32).reshape(3, 3)
            result["scene_cct"] = np.float32(metadata["cct"])
        if self.augmentor is not None:
            result["augmentation"] = (
                self.augmentor.parameters(
                    row["relative_path"], metadata, epoch=epoch, presentation=draw
                )
                if virtual
                else self.empty_parameters
            )
        return result


def loader(dataset, batch_size, *, sampler=None, workers=4):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        drop_last=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(42),
    )


def cuda_batch(
    batch,
    architecture,
    nus_cache,
    device,
    *,
    primary_view=None,
    physical_endpoints=False,
    brightness=False,
    multiscale_edges=False,
    frame_quality=False,
    patch_consensus=False,
):
    images = batch["image_rgb"].to(device=device, non_blocking=True)
    truth = batch["gt"].to(device=device, non_blocking=True)
    cm1, cm2 = (batch[k].to(device=device, non_blocking=True) for k in ("cm1", "cm2"))
    if get_model_spec(architecture).input_kind == "rgb":
        images = F.interpolate(images, size=(384, 384), mode="bilinear", align_corners=False).clamp(
            0, 1
        )
        positions = torch.nonzero(batch["nus_index"] >= 0, as_tuple=False).flatten()
        if len(positions):
            original = nus_cache.batch(batch["nus_index"][positions].tolist())
            images.index_copy_(
                0, positions.to(device), torch.from_numpy(original).to(device, non_blocking=True)
            )
    positions = torch.nonzero(batch["virtual"], as_tuple=False).flatten()
    if len(positions):
        if "augmentation" not in batch:
            raise ValueError("Virtual samples require declared augmentation parameters")
        values = {k: v[positions] for k, v in batch["augmentation"].items()}
        gpu_positions = positions.to(device)
        virtual, virtual_gt, virtual_cm1, virtual_cm2 = render_cross_camera(
            images[gpu_positions], values, physical_endpoints=physical_endpoints
        )
        images.index_copy_(0, gpu_positions, virtual)
        truth.index_copy_(0, gpu_positions, virtual_gt)
        cm1.index_copy_(0, gpu_positions, virtual_cm1)
        cm2.index_copy_(0, gpu_positions, virtual_cm2)
    if primary_view is not None:
        images, truth = primary_view(images, truth, batch["index"])
    return (
        prepare_inputs(
            images,
            cm1,
            cm2,
            architecture,
            brightness=brightness,
            frame_quality=frame_quality,
            patch_consensus=patch_consensus,
            multiscale_edges=multiscale_edges,
        ),
        truth,
        cm1,
        cm2,
    )
