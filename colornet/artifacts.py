"""Small immutable receipts shared by preparation, execution and analysis."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x") as stream:
        stream.write(encoded)


def stat_identity(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def check_stat(path, expected):
    if stat_identity(path) != {key: expected[key] for key in ("bytes", "mtime_ns", "inode")}:
        raise ValueError(f"Frozen artifact changed: {path}")


def atomic_write(path, writer):
    """Publish one complete artifact. The caller holds the run lock."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            writer(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, data):
    encoded = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    atomic_write(path, lambda stream: stream.write(encoded))
