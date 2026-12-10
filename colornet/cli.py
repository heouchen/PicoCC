import argparse
import fcntl
import json
import os
from pathlib import Path


def scored_result(root):
    from colornet.artifacts import digest, read_json

    result = read_json(root / "result.json")
    if result["predictions_sha256"] != digest(root / "predictions.csv") or result[
        "checkpoint_sha256"
    ] != digest(root / "selected.pth"):
        raise ValueError("Saved evaluation artifacts differ from the result")
    return result


def main(argv=None):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from colornet.config import Config
    from colornet.models import MODEL_ARCHITECTURES

    parser = argparse.ArgumentParser(description="ColorNet cross-camera color constancy baselines")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("models", help="List supported architectures")
    prepare = commands.add_parser(
        "prepare", help="Build a native pixel cache from frozen membership"
    )
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--data-root", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    for action in ("plan", "train", "evaluate", "run", "evaluate-tcc"):
        command = commands.add_parser(action)
        command.add_argument("--config", required=True, type=Path)
        if action != "plan":
            command.add_argument("--output", required=True, type=Path)
        if action == "evaluate-tcc":
            command.add_argument("--tcc-root", type=Path, help="Override the TCC dataset root")
    args = parser.parse_args(argv)
    if args.action == "models":
        print("\n".join(MODEL_ARCHITECTURES))
        return
    if args.action == "prepare":
        from colornet.data.store import FrozenStore

        store = FrozenStore.prepare(args.output, args.manifest, args.data_root)
        print(f"{len(store.rows)} images in {store.directory}")
        return
    config = Config.load(args.config)
    if args.action == "plan":
        print(json.dumps(config.plan(), indent=2))
        return

    from colornet.artifacts import atomic_json, digest, read_json
    from colornet.data.baseline import BaselineData
    from colornet.data.tcc import STABILITY_PROTOCOL, TCCFrames
    from colornet.evaluation import add_tcc, evaluate, select
    from colornet.training.device import configure_cuda
    from colornet.training.fit import fit

    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "evaluate-tcc":
            tcc_root = args.tcc_root or config.tcc_root
            if not tcc_root:
                parser.error("evaluate-tcc requires --tcc-root or a configured tcc_root")
            result = scored_result(root)
            configure_cuda(config.device)
            dataset = TCCFrames(tcc_root, config.architecture, config.tcc_review_manifest)
            tcc = add_tcc(config, root, dataset, result)
            print(
                json.dumps(
                    {
                        "angular_variance_deg2": tcc["angular_variance_deg2"],
                        "adjacent_step_deg": tcc["temporal_stability_deg"],
                    },
                    indent=2,
                )
            )
            return
        plan = config.plan()
        manifest = root / "plan.json"
        if manifest.exists():
            if read_json(manifest) != plan:
                raise ValueError(
                    "Frozen configuration, inputs or code changed. Use a fresh output directory."
                )
        elif args.action == "evaluate" or any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Expected a ColorNet run directory with a frozen plan")
        else:
            atomic_json(manifest, plan)
        if args.action == "evaluate" and not (root / "training_complete.json").exists():
            raise ValueError("Evaluation requires completed training")
        configure_cuda(config.device)
        data = BaselineData(config)
        if args.action in ("train", "run") and not (root / "training_complete.json").exists():
            fit(config, data, root, plan)
        if args.action in ("evaluate", "run"):
            if not (root / "selection.json").exists():
                select(config, data, root, plan)
            if not (root / "result.json").exists():
                evaluate(config, data, root)
            result = scored_result(root)
            summary = dict(result["metrics"])
            if config.tcc_root:
                dataset = TCCFrames(
                    config.tcc_root, config.architecture, config.tcc_review_manifest
                )
                tcc = result.get("tcc")
                if (
                    tcc is None
                    or tcc.get("protocol") != STABILITY_PROTOCOL
                    or "angular_variance_deg2" not in tcc
                    or Path(tcc["test_directory"]) != dataset.split
                    or tcc.get("inputs_stat_sha256") != dataset.input_signature()
                ):
                    tcc = add_tcc(config, root, dataset, result)
                elif tcc["predictions_sha256"] != digest(root / "tcc_predictions.csv"):
                    raise ValueError("Saved TCC predictions differ from the result")
                summary["tcc_temporal_stability_deg"] = tcc["temporal_stability_deg"]
                summary["tcc_angular_variance_deg2"] = tcc["angular_variance_deg2"]
            print(json.dumps(summary, indent=2))
