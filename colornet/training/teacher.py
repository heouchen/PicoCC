"""Frozen source-trained CCMNet guidance on native-camera source views."""

import torch
import torch.nn.functional as F
from colornet.artifacts import digest, read_json
from colornet.augmentation.calibration_pool import CALIBRATION_SCOPE
from colornet.augmentation.cross_camera import PHYSICAL_CONTRACT
from colornet.models import build_model
from colornet.models.prediction import forward_batch
from colornet.models.tiny_compression import compress_duplicate_edge, compressed_inputs
from colornet.training.batches import prepare_inputs


@torch.no_grad()
def aligned_direction_mask(student, teacher, truth):
    """Keep positive alignment of the two angular-loss directions at the student."""
    # The cross products rotate both tangent vectors by 90 degrees about the
    # same axis, preserving their dot product. Resolve near-collinearity in float64.
    s, t, g = (F.normalize(v.double(), dim=1) for v in (student, teacher, truth))
    toward_teacher = torch.linalg.cross(s, t, dim=1)
    toward_truth = torch.linalg.cross(s, g, dim=1)
    return (
        ((toward_teacher * toward_truth).sum(1) > 0)
        & (toward_teacher.square().sum(1) > 1e-24)
        & (toward_truth.square().sum(1) > 1e-24)
    )


def load_teacher_manifest(manifest_path, config):
    if manifest_path is None:
        return None
    ref = read_json(manifest_path)
    if config.task != ref["task"] or ref["architecture"] not in ("ccmnet", "tinyunet"):
        raise ValueError("Teacher task or model differs")
    if digest(ref["checkpoint"]) != ref["checkpoint_sha256"]:
        raise ValueError("Teacher checkpoint hash differs")
    saved = torch.load(ref["checkpoint"], map_location=config.device, weights_only=True)
    if saved["architecture"] != ref["architecture"] or saved["epoch"] != ref["source_selected_epoch"]:
        raise ValueError("Expected the declared source-selected teacher")
    if ref["architecture"] == "tinyunet":
        if saved.get("augmentation_calibration_scope") != CALIBRATION_SCOPE:
            raise ValueError("TinyUNet teacher must follow all_calibrated_modules")
        with torch.random.fork_rng(devices=[torch.device(config.device)]):
            teacher = build_model("tinyunet", device=config.device, **ref["model_kwargs"])
            if saved.get("duplicate_edge_compressed"):
                teacher = compress_duplicate_edge(teacher)
        teacher.load_state_dict(saved["model"], strict=True)
        return teacher.eval().requires_grad_(False)
    with torch.random.fork_rng(devices=[torch.device(config.device)]):
        teacher = build_model("ccmnet", device=config.device).eval().requires_grad_(False)
    teacher.load_state_dict(saved["model"])
    teacher.physical_endpoints = saved.get("augmentation_contract") == PHYSICAL_CONTRACT
    return teacher


def load_teacher(config):
    return load_teacher_manifest(config.teacher_manifest, config)


def load_spatial_teacher(config):
    return load_teacher_manifest(config.spatial_teacher_manifest, config)


@torch.no_grad()
def tiny_teacher_forward(teacher, inputs):
    batch = compressed_inputs(inputs) if getattr(teacher, "_duplicate_edge_compressed", False) else inputs
    return forward_batch(teacher, "tinyunet", batch)


@torch.no_grad()
def native_teacher(teacher, inputs, real, *, rebuild=False):
    if rebuild:
        batch = prepare_inputs(
            inputs["image_rgb"][real], inputs["cm1"][real], inputs["cm2"][real], "ccmnet"
        )
        return forward_batch(teacher, "ccmnet", batch)
    # TinyUNet's first two image histograms are the teacher's raw and edge
    # channels. The two coordinate planes follow all image histograms.
    n = inputs["histogram"].size(1)
    features = inputs["model_histogram"][real]
    batch = {
        "histogram": inputs["histogram"][real, :2],
        "model_histogram": torch.cat((features[:, :, :2], features[:, :, n : n + 2]), dim=2),
        "cm1": inputs["cm1"][real],
        "cm2": inputs["cm2"][real],
    }
    return forward_batch(teacher, "ccmnet", batch)
