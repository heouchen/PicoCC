"""Verified, on-demand reconstruction of HybridCC's original NUS network inputs."""

import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from colornet.artifacts import read_json


class OriginalNUSInputs:
    def __init__(self, manifest, raw_root):
        self.rows = read_json(manifest)
        self.indices = {r["relative_path"]: i for i, r in enumerate(self.rows)}
        if len(self.indices) != len(self.rows):
            raise ValueError("Duplicate NUS input identity")
        self.raw_root = Path(raw_root)
        self.directory = (
            Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "colornet/nus384"
        )

    def decode(self, row):
        raw = (self.raw_root / row["png"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["original_PNG_sha256"]:
            raise ValueError("Original NUS PNG changed")
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64)
        image -= row["black"]
        image /= row["saturation"] - row["black"]
        np.clip(image, 0, 1, out=image)
        h, w = image.shape[:2]
        y1, y2 = sorted(row["cc_coords"][:2])
        x1, x2 = sorted(row["cc_coords"][2:])
        image[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0
        scale = 1080 / h
        small = cv2.resize(
            image,
            (round(w * scale), 1080),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LANCZOS4,
        )
        quantized = (small * 255).astype(np.uint8).astype(np.float32) / 255
        tensor = torch.from_numpy(quantized).permute(2, 0, 1)[None]
        return (
            F.interpolate(tensor, size=(384, 384), mode="area")[0].clamp(0, 1).contiguous().numpy()
        )

    def image(self, index):
        row = self.rows[index]
        expected = row["network_float32_RGB_sha256"]
        path = self.directory / (expected + ".npy")
        if path.exists():
            array = np.load(path, allow_pickle=False)
            if (
                array.shape == (3, 384, 384)
                and array.dtype == np.float32
                and hashlib.sha256(array.tobytes()).hexdigest() == expected
            ):
                return array
        array = self.decode(row)
        if hashlib.sha256(array.tobytes()).hexdigest() != expected:
            raise ValueError(
                "Reconstructed NUS image differs from the archived network input: "
                + row["relative_path"]
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                np.save(stream, array, allow_pickle=False)
                stream.flush()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        return array

    def batch(self, indices):
        return np.stack([self.image(i) for i in indices])
