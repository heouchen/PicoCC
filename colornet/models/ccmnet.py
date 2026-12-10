"""Pinned official CCMNet with isolated imports and source hash verification."""

import ast
import hashlib
import json
import sys
import types
from functools import cache
from pathlib import Path

VENDOR_ROOT = Path(__file__).resolve().parents[1] / "vendor/ccmnet_native"


@cache
def load_native_modules(root=VENDOR_ROOT):
    root = Path(root).resolve()
    manifest = json.loads((root / "NETWORK_SOURCES.json").read_text())
    relatives = (
        "src/ops.py",
        "src/diff_hist.py",
        "src/ccmnet/layers.py",
        "src/ccmnet/ccmnet.py",
    )
    for relative in relatives:
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != manifest["sha256"][relative]:
            raise ValueError(f"Pinned CCMNet source changed: {relative}")
    prefix = "_ccmnet_native_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    rewrites = []

    class Imports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            if node.module == "src" or (node.module or "").startswith("src."):
                old = node.module
                node.module = prefix + old[3:]
                rewrites.append({"line": node.lineno, "from": old, "to": node.module})
            return node

    for suffix in ("", ".ccmnet"):
        package = types.ModuleType(prefix + suffix)
        package.__path__ = [str(root / "src" / ("ccmnet" if suffix else ""))]
        sys.modules[package.__name__] = package
        if suffix:
            setattr(sys.modules[prefix], "ccmnet", package)
    for relative in relatives:
        path = root / relative
        name = prefix + "." + relative[4:-3].replace("/", ".")
        module = types.ModuleType(name)
        module.__file__, module.__package__ = str(path), name.rsplit(".", 1)[0]
        sys.modules[name] = module
        setattr(sys.modules[module.__package__], name.rsplit(".", 1)[1], module)
        previous = list(sys.path)
        try:
            source = Imports().visit(ast.parse(path.read_text()))
            exec(compile(source, str(path), "exec"), module.__dict__)
        finally:
            sys.path[:] = previous
    if len(rewrites) != 3:
        raise ValueError("Unexpected official CCMNet import graph")
    return types.SimpleNamespace(
        network=module.network,
        ops=sys.modules[prefix + ".ops"],
        rewrites=rewrites,
    )


def build(*, device, **kwargs):
    return load_native_modules().network(device=device, **kwargs).to(device)
