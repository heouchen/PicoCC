"""Numbered TCC image frames for reference-free temporal stability evaluation."""

import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from colornet.data.execution import loader
from colornet.augmentation.endpoints import physical_calibration
from colornet.data.tcc_profile import CAMERA, calibration
from colornet.training.batches import prepare_inputs


STABILITY_PROTOCOL = "temporal_stability_only"
RETIRED_ACCURACY = (
    "TCC is restricted to reference-free temporal stability. "
    "Use the stability-only evaluation described in the project README."
)


class TCCFrames(Dataset):
    def __init__(self, root, architecture, review_manifest=None):
        self.split = Path(root).resolve() / "test"
        self.size = (384, 384) if architecture == "hybridcc" else (384, 256)
        self.frames = []
        self.sequences = {}
        self.review_sha256 = None
        expected = {}
        if review_manifest is not None:
            raw = Path(review_manifest).read_bytes()
            self.review_sha256 = hashlib.sha256(raw).hexdigest()
            seen = set()
            for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
                name = row["sequence"]
                if (
                    not name.isdecimal()
                    or name in seen
                    or row["decision"] not in {"keep", "exclude", "uncertain"}
                ):
                    raise ValueError(f"Invalid TCC review entry: {row}")
                seen.add(name)
                if row["decision"] == "keep":
                    expected[name] = int(row["frames"])
            directories = [self.split / name for name in sorted(expected, key=int)]
            missing = [p.name for p in directories if not p.is_dir()]
            if missing or not expected:
                raise ValueError(f"Missing or empty TCC review selection: {sorted(missing)}")
        else:
            directories = sorted(
                (p for p in self.split.iterdir() if p.is_dir() and p.name.isdecimal()),
                key=lambda p: int(p.name),
            )
        for directory in directories:
            frames = sorted(
                (p for p in directory.glob("*.png") if p.stem.isdecimal()),
                key=lambda p: int(p.stem),
            )
            if expected and len(frames) != expected[directory.name]:
                raise ValueError(f"Reviewed TCC frame count changed in {directory}")
            if len(frames) < 2 or [int(p.stem) for p in frames] != list(range(1, len(frames) + 1)):
                raise ValueError(f"Expected consecutive TCC frames starting at 1 in {directory}")
            self.sequences[directory] = slice(len(self.frames), len(self.frames) + len(frames))
            self.frames.extend(frames)
        if not self.frames:
            raise ValueError(f"No TCC test sequences in {self.split}")

    def __len__(self):
        return len(self.frames)

    def input_signature(self):
        signature = hashlib.sha256()
        if self.review_sha256 is not None:
            signature.update(self.review_sha256.encode())
        for path in self.frames:
            stat = path.stat()
            identity = (path.relative_to(self.split).as_posix(), stat.st_size, stat.st_mtime_ns)
            signature.update(repr(identity).encode() + b"\n")
        return signature.hexdigest()

    def __getitem__(self, index):
        path = self.frames[index]
        bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected an 8-bit three-channel TCC PNG at {path}")
        small = cv2.resize(bgr.astype(np.float32), self.size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB) / 255
        return torch.from_numpy(rgb.transpose(2, 0, 1))


def tcc_batches(config, dataset):
    profile = calibration()
    if config.recipe.physical_endpoints:
        profile = physical_calibration(CAMERA, profile)
    cm1, cm2 = (
        torch.as_tensor(profile[k], device=config.device).reshape(9) for k in ("cm1", "cm2")
    )
    for images in loader(dataset, config.batch_size, workers=config.workers):
        count = len(images)
        yield prepare_inputs(
            images.to(config.device),
            cm1.expand(count, -1),
            cm2.expand(count, -1),
            config.architecture,
            brightness=config.recipe.wide_brightness,
            patch_consensus=config.recipe.patch_consensus,
            frame_quality=config.recipe.adaptive_prior_head,
            multiscale_edges=config.recipe.multiscale_edges,
        )
