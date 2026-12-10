"""One reusable native-pixel cache plus source-only metadata for each task."""

import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from colornet.data.protocols import validate_task
from colornet.artifacts import check_stat, digest, read_json, stat_identity, write_json


class FrozenStore:
    """The cache is a frozen data version; reuse needs no image decode/rehash."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.receipt = read_json(self.directory / "receipt.json")
        check_stat(self.directory / "native_RGB256.npy", self.receipt["cache"])
        if digest(self.directory / "membership.json") != self.receipt["manifest_sha256"]:
            raise ValueError("Frozen membership changed")
        self.manifest = read_json(self.directory / "membership.json")
        self.root = Path(self.receipt["data_root"])
        self.rows = self.manifest["rows"]
        self.tasks = {t["name"]: t for t in self.manifest["tasks"]}
        self._metadata_cache = {}
        self.pixels = np.load(
            self.directory / "native_RGB256.npy", mmap_mode="r", allow_pickle=False
        )
        if self.pixels.shape != (len(self.rows), 256, 384, 3) or self.pixels.dtype != np.uint16:
            raise ValueError("Unexpected native cache shape/dtype")

    def source_metadata(self, task, role):
        if role not in ("train", "validation") or task not in self.tasks:
            raise ValueError("Only source train/validation metadata can be opened here")
        if (task, role) in self._metadata_cache:
            return self._metadata_cache[task, role]
        result = {}
        for index in self.tasks[task][role + "_indices"]:
            row = self.rows[index]
            path = self.root / row["metadata_relative"]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["metadata_sha256"]:
                raise ValueError("Frozen source metadata changed: " + str(path))
            metadata = json.loads(data)
            truth = np.asarray(metadata["illuminant_color_raw"], dtype=np.float64)
            if truth.shape != (3,) or not np.isfinite(truth).all() or not np.all(truth > 0):
                raise ValueError("Source truth must be a finite positive RGB triple")
            result[index] = metadata
        self._metadata_cache[task, role] = result
        return result

    @classmethod
    def prepare(cls, directory, manifest, data_root):
        directory, manifest, data_root = Path(directory), Path(manifest), Path(data_root).resolve()
        if directory.exists():
            store = cls(directory)
            if digest(manifest) != store.receipt["manifest_sha256"] or data_root != store.root:
                raise ValueError("Existing cache belongs to another frozen dataset")
            return store
        document = read_json(manifest)
        if document.get("seed") != 42:
            raise ValueError("Require the fixed seed42 membership")
        rows = document["rows"]
        for task in document["tasks"]:
            validate_task(rows, task)
        for row in rows:
            path = Path(row["relative_path"])
            if path.is_absolute() or len(path.parts) != 2 or ".." in path.parts:
                raise ValueError("Unsafe input identity in frozen manifest")
            if not (data_root / path).resolve().is_relative_to(data_root):
                raise ValueError("Input path escaped the declared dataset root")
        parent = directory.parent
        while not parent.exists():
            parent = parent.parent
        required_bytes = len(rows) * 256 * 384 * 3 * 2 + 512 * 1024**2
        if shutil.disk_usage(parent).free < required_bytes:
            raise RuntimeError("Insufficient free space for the shared pixel cache and reserve")
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".colornet-", dir=directory.parent) as parent:
            staging = Path(parent) / "cache"
            staging.mkdir()
            cls._decode_pixels(staging, manifest, data_root, rows)
            staging.rename(directory)
        return cls(directory)

    @staticmethod
    def _decode_pixels(directory, manifest, data_root, rows):
        # No metadata, illumination labels or camera matrices are opened here.
        (directory / "membership.json").write_bytes(manifest.read_bytes())
        cache = np.lib.format.open_memmap(
            directory / "native_RGB256.npy",
            mode="w+",
            dtype=np.uint16,
            shape=(len(rows), 256, 384, 3),
        )

        def decode(pair):
            index, row = pair
            path = data_root / row["relative_path"]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
                raise ValueError("Frozen pixels changed: " + str(path))
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None or image.shape != (256, 384, 3) or image.dtype != np.uint16:
                raise ValueError("Expected native uint16 RGB256x384")
            cache[index] = image[:, :, ::-1]

        cv2.setNumThreads(1)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(decode, enumerate(rows)):
                pass
        cache.flush()
        receipt = {
            "manifest_sha256": digest(manifest),
            "data_root": str(data_root),
            "cache": stat_identity(directory / "native_RGB256.npy"),
            "images": len(rows),
            "source_metadata_reads": 0,
            "target_metadata_reads": 0,
            "validation_scope": "image SHA256 checked in the one necessary cache decoding pass",
        }
        write_json(directory / "receipt.json", receipt)
