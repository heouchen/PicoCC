"""Exercise the public CLI with disjoint synthetic images and a retained tail."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from colornet.artifacts import digest, read_json, stat_identity, write_json
from colornet.cli import main

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixture_config(tmp_path):
    cache = tmp_path / "native"
    cache.mkdir()
    # Two held-out Gehler cameras. A public calibration-only camera has no pixels.
    cameras = ["Canon550D"] * 4 + ["Canon1D", "Canon5D"]
    matrix = np.eye(3).tolist()
    library = {c: {k: matrix for k in ("cm1", "cm2", "fm1", "fm2")} for c in [*cameras, "Extra"]}
    write_json(tmp_path / "dng.json", library)
    rows = []
    rng = np.random.default_rng(42)
    native = cache / "native_RGB256.npy"
    np.save(native, rng.integers(0, 65536, (len(cameras), 256, 384, 3), dtype=np.uint16))
    for i, camera in enumerate(cameras):
        dataset = "cube+" if i < 4 else "Gehler-Shi"
        relative = f"{dataset}/{i}_sensorname_{camera}"
        meta = relative + "_metadata.json"
        write_json(
            tmp_path / meta,
            {
                **library[camera],
                "cm": matrix,
                "fm": matrix,
                "cct": 4000.0,
                "illuminant_color_raw": [1.12 + i * 0.03, 1, 0.85],
            },
        )
        rows.append(
            dict(
                camera=camera,
                dataset=dataset,
                relative_path=relative + ".png",
                metadata_relative=meta,
                metadata_sha256=digest(tmp_path / meta),
            )
        )
    task = dict(
        name="gehler_shi",
        protocol="gehler_shi",
        seed=42,
        train_indices=[0, 1, 2],
        validation_indices=[3],
        evaluation_indices=[4, 5],
        test_cameras=["Canon1D", "Canon5D"],
        augmentation_allowed_cameras=["Canon550D"],
    )
    write_json(cache / "membership.json", dict(seed=42, rows=rows, tasks=[task]))
    write_json(
        cache / "receipt.json",
        dict(
            manifest_sha256=digest(cache / "membership.json"),
            data_root=str(tmp_path),
            cache=stat_identity(native),
        ),
    )
    write_json(tmp_path / "nus.json", [])
    for seq, count in (("10", 2), ("2", 3)):
        directory = tmp_path / "tcc" / "test" / seq
        directory.mkdir(parents=True)
        for frame in range(1, count + 1):
            cv2.imwrite(
                str(directory / f"{frame}.png"),
                rng.integers(0, 256, (32, 48, 3), np.uint8),
            )
    cfg = read_json(ROOT / "configs/baseline.json")
    cfg.update(
        data_cache=str(cache),
        dng_info="dng.json",
        nus_manifest="nus.json",
        nus_raw_root=".",
        tcc_root="tcc",
        tcc_review_manifest=None,
        initial_directory=str(ROOT / "configs/initial"),
        reviewed_edges=str(ROOT / "configs/reviewed_edge_roles.csv"),
        epochs=1,
        batch_size=2,
        workers=0,
    )
    return cfg


@pytest.mark.skipif(not torch.cuda.is_available(), reason="formal model inputs require CUDA")
@pytest.mark.parametrize("architecture", ["tinyunet", "ccmnet", "hybridcc"])
def test_public_workflow(fixture_config, tmp_path, architecture):
    fixture_config["architecture"] = architecture
    fixture_config["epochs"] = 6 if architecture == "hybridcc" else 1
    path = tmp_path / "config.json"
    write_json(path, fixture_config)
    root = tmp_path / "run"
    args = ["--config", str(path), "--output", str(root)]
    main(["train", *args])
    assert not (root / "selection.json").exists()
    history = read_json(root / "training_complete.json")
    assert len(history) == fixture_config["epochs"]
    assert all((r["images"], r["virtual_images"]) == (3, 2) for r in history)
    assert sum(r["steps"] for r in history) > 0
    main(["evaluate", *args])
    result = read_json(root / "result.json")
    assert result["images"] == 2 and np.isfinite(result["metrics"]["mean"])
    tcc = result["tcc"]
    assert (tcc["sequences"], tcc["frames"], tcc["adjacent_pairs"]) == (2, 5, 3)
    with (root / "tcc_predictions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["sequence"], r["frame"]) for r in rows] == [
        ("2", "1"),
        ("2", "2"),
        ("2", "3"),
        ("10", "1"),
        ("10", "2"),
    ]
    rgb = np.array([[float(r[f"pred_{c}"]) for c in "rgb"] for r in rows])
    from colornet.metrics import angular_errors

    expected = [
        angular_errors(rgb[:2], rgb[1:3]).mean(),
        angular_errors(rgb[3:4], rgb[4:])[0],
    ]
    assert tcc["temporal_stability_deg"]["mean"] == pytest.approx(np.mean(expected))
    assert tcc["protocol"] == "temporal_stability_only"
    assert all(set(s) == {"frames", "mean_step_deg", "angular_variance_deg2"} for s in tcc["per_sequence"].values())
    assert read_json(root / "plan.json")["augmentation_calibration_modules"] == [
        "Canon1D",
        "Canon550D",
        "Canon5D",
        "Extra",
        "HuaweiMate20Pro",
    ]
    with (root / "predictions.csv").open() as stream:
        assert [r["camera"] for r in csv.DictReader(stream)] == ["Canon1D", "Canon5D"]
    main(["run", *args])
    assert result == read_json(root / "result.json")
    fixture_config["epochs"] += 1
    path.write_text(json.dumps(fixture_config))
    with pytest.raises(ValueError, match="Frozen"):
        main(["train", *args])
    main(["evaluate-tcc", *args])
    assert result == read_json(root / "result.json")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training requires CUDA")
@pytest.mark.parametrize("regularized", [False, True])
def test_interrupted_training_resumes_from_complete_epoch(
    fixture_config, tmp_path, monkeypatch, regularized
):
    from colornet.training import fit

    fixture_config["epochs"] = 2
    if regularized:
        fixture_config["recipe"].update(
            crop_consistency_weight=0.75,
            heatmap_weight=1.0,
            source_illuminant_prior=True,
            wide_brightness=True,
            daylight_centered=True,
            source_stability_weight=0.35,
            virtual_scene_variance_weight=0.3,
            multiscale_edges=True,
            edge_consistency_weight=0.3,
            edge_locus=True,
            group_native_lights=True,
            clean_view_teacher=True,
            same_light_scene_pairs=True,
            pure_camera_probability=0.5,
            paired_angular_variance=True,
            quantized_exposure_pairs=True,
        )
    path = tmp_path / "config.json"
    write_json(path, fixture_config)
    interrupted, reference = tmp_path / "interrupted", tmp_path / "reference"

    def train(root):
        main(["train", "--config", str(path), "--output", str(root)])

    train(reference)
    save = fit.atomic_write

    def interrupt_second_epoch(path, writer):
        if path.name == "raw_002.pth":
            raise InterruptedError
        save(path, writer)

    with monkeypatch.context() as patch:
        patch.setattr(fit, "atomic_write", interrupt_second_epoch)
        with pytest.raises(InterruptedError):
            train(interrupted)
    train(interrupted)
    assert read_json(reference / "training_complete.json") == read_json(
        interrupted / "training_complete.json"
    )
    if regularized:
        main(["evaluate", "--config", str(path), "--output", str(interrupted)])
        result = read_json(interrupted / "result.json")
        assert np.isfinite(result["tcc"]["angular_variance_deg2"]["mean"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training requires CUDA")
def test_source_parent_with_frozen_backbone_and_framewise_head(fixture_config, tmp_path):
    path = tmp_path / "base.json"
    write_json(path, fixture_config)
    base = tmp_path / "base"
    main(["run", "--config", str(path), "--output", str(base)])
    fixture_config["initialize_from_run"] = str(base)
    fixture_config["recipe"].update(
        adaptive_prior_head=True,
        patch_consensus=True,
        calibration_extrapolation=True,
        virtual_scene_variance_weight=0.5,
    )
    cfg = tmp_path / "head.json"
    write_json(cfg, fixture_config)
    child = tmp_path / "child"
    main(["run", "--config", str(cfg), "--output", str(child)])
    parent = torch.load(base / "selected.pth", map_location="cpu", weights_only=True)["model"]
    selected = torch.load(child / "selected.pth", map_location="cpu", weights_only=True)["model"]
    assert "adaptive_prior.prototypes" in selected
    for key, value in parent.items():
        torch.testing.assert_close(value, selected[key], rtol=0, atol=1e-7)
    assert read_json(child / "plan.json")["parent_checkpoint"]["sha256"] == digest(
        base / "selected.pth"
    )
