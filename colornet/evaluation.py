"""Select on source validation after fitting, then predict and score the held-out task."""

import copy
import csv
import hashlib
import io
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from colornet.artifacts import atomic_json, atomic_write, digest, read_json
from colornet.augmentation.cross_camera import PHYSICAL_CONTRACT
from colornet.data.execution import cuda_batch, loader
from colornet.data.tcc import STABILITY_PROTOCOL, tcc_batches
from colornet.data.tcc_profile import PROFILE_SOURCE
from colornet.metrics import (
    angular_errors,
    camera_metrics,
    metrics,
    sequence_angular_variance,
    temporal_stability,
)
from colornet.models import build_model
from colornet.models.illuminant_prior import AdaptiveIlluminantPrior, IlluminantPrior
from colornet.models.prediction import forward_batch
from colornet.models.tiny_compression import compress_duplicate_edge, compressed_inputs
from colornet.training.averaging import EpochEMA
from colornet.training.device import seed42
from colornet.training.fit import load_model, raw_path
from colornet.training.selection import selection_mask
from colornet.training.batches import prepare_inputs


def cache_histogram_frame(config, inputs):
    """Keep only the small frame-local statistics needed when source batches are reused."""
    from colornet.models.edge_confidence import edge_statistics
    import torch.nn.functional as F

    edges = inputs.pop("first_order_edges", None)
    image = inputs.pop("image_rgb")
    if config.recipe.spatial_context:
        inputs["spatial_rgb"] = F.interpolate(
            image.float(), size=(256, 384), mode="area"
        ).clamp(0.0, 1.0).to(torch.float16)
    if config.recipe.deploy_edge_confidence:
        inputs["edge_confidence_stats"] = edge_statistics(inputs["histogram"][:, 1], image, edges)


@torch.no_grad()
def input_batches(config, dataset, nus):
    for batch in loader(dataset, config.batch_size, workers=config.workers):
        inputs, _, _, _ = cuda_batch(
            batch,
            config.architecture,
            nus,
            config.device,
            physical_endpoints=config.recipe.physical_endpoints,
            patch_consensus=config.recipe.patch_consensus,
            frame_quality=config.recipe.adaptive_prior_head,
            multiscale_edges=config.recipe.multiscale_edges,
            brightness=config.recipe.wide_brightness,
        )
        if config.architecture != "hybridcc":
            cache_histogram_frame(config, inputs)
        yield inputs


@torch.no_grad()
def source_crop_inputs(config, source):
    """Fixed opposite views within each validation still, with a single shared light."""
    views = [[], []]
    for batch in loader(source, config.batch_size, workers=config.workers):
        images = batch["image_rgb"].to(config.device)
        h, w = (max(1, round(v * 0.6)) for v in images.shape[-2:])
        cm1, cm2 = (batch[k].to(config.device) for k in ("cm1", "cm2"))
        for group, crop in zip(views, (images[:, :, :h, :w], images[:, :, -h:, -w:]), strict=True):
            inputs = prepare_inputs(
                crop.contiguous(),
                cm1,
                cm2,
                config.architecture,
                patch_consensus=config.recipe.patch_consensus,
                frame_quality=config.recipe.adaptive_prior_head,
                multiscale_edges=config.recipe.multiscale_edges,
                brightness=config.recipe.wide_brightness,
            )
            cache_histogram_frame(config, inputs)
            group.append({k: v.cpu() for k, v in inputs.items()})
    return views


def source_view_variance(predictions, mask, cameras):
    # Average distances about each still's mean direction, then weight cameras equally.
    values = np.asarray(predictions, dtype=np.float64)[:, mask]
    unit = values / np.linalg.norm(values, axis=-1, keepdims=True)
    center = unit.mean(axis=0)
    center /= np.linalg.norm(center, axis=-1, keepdims=True)
    angles = np.arctan2(
        np.linalg.norm(np.cross(unit, center), axis=-1), (unit * center).sum(axis=-1)
    )
    variance = np.square(np.degrees(angles)).mean(axis=0)
    return float(np.mean([variance[cameras[mask] == c].mean() for c in np.unique(cameras[mask])]))


@torch.inference_mode()
def predict(config, model, batches, compact=False):
    model.eval()
    output = []
    with torch.amp.autocast("cuda", enabled=config.architecture == "hybridcc"):
        for batch in batches:
            inputs = {k: v.to(config.device) for k, v in batch.items()}
            if compact:
                inputs = compressed_inputs(inputs, verify_duplicate=True)
            values = forward_batch(model, config.architecture, inputs).illuminant.float()
            output.append(values.cpu().numpy())
    result = np.concatenate(output)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


def select(config, data, root, plan):
    completed = read_json(root / "training_complete.json")
    if [r["epoch"] for r in completed] != list(range(1, config.epochs + 1)):
        raise ValueError("Source selection requires the complete training trajectory")
    source = data.dataset("validation")
    truth = np.array([source.metadata[i]["illuminant_color_raw"] for i in source.indices])
    cameras = np.array([data.store.rows[i]["camera"] for i in source.indices])
    with open(config.reviewed_edges) as stream:
        mask, excluded = selection_mask(
            data.store.rows, data.store.tasks[config.task], csv.DictReader(stream)
        )
    batches = [
        {k: v.cpu() for k, v in batch.items()} for batch in input_batches(config, source, data.nus)
    ]
    crops = source_crop_inputs(config, source) if config.recipe.source_stability_weight else []
    raw = load_model(config)
    # A fixed deployment readout can reuse an entire cold-trained trajectory.
    # Score both the raw anchors and EMA blends with the exact deployed forward.
    for name, value in config.deployment_readout.items():
        setattr(raw, name, value)
    historical_specialist = (
        config.recipe.calibration_extrapolation and not config.recipe.physical_endpoints
    )
    if historical_specialist:
        # Select the corrective head using source validation; coverage gating
        # would otherwise return the unchanged parent on real source cameras.
        raw.adaptive_prior.score_specialist = True
    ema = EpochEMA(
        raw, half_life_epochs=config.recipe.ema_half_life, start_epoch=config.recipe.ema_start
    )
    blended = copy.deepcopy(raw)
    best_raw = best_blend = float("inf")
    history = []
    protocol = {k: v for k, v in plan.items() if k.startswith("augmentation_")}
    for record in completed:
        epoch = record["epoch"]
        path = raw_path(root, epoch)
        if digest(path) != record["sha256"]:
            raise ValueError(f"Raw checkpoint changed at epoch {epoch}")
        saved = torch.load(path, map_location=config.device, weights_only=True)
        if any(saved.get(key) != value for key, value in protocol.items()):
            raise ValueError("Raw checkpoint calibration protocol differs")
        raw.load_state_dict(saved["model"])
        errors = angular_errors(predict(config, raw, batches), truth)
        raw_score = camera_metrics(errors, cameras)[1]["mean"]
        if raw_score < best_raw:
            anchor = copy.deepcopy(raw.state_dict())
            best_raw, anchor_epoch = raw_score, epoch
        average = ema.update(raw, epoch).state_dict()
        blended.load_state_dict(
            {k: (anchor[k] + v) * 0.5 if v.is_floating_point() else v for k, v in average.items()}
        )
        predictions = predict(config, blended, batches)
        errors = angular_errors(predictions[mask], truth[mask])
        score = camera_metrics(errors, cameras[mask])[1]["mean"]
        history.append(
            dict(
                epoch=epoch,
                anchor_epoch=anchor_epoch,
                raw_source_mean=raw_score,
                selection_source_mean=score,
            )
        )
        selection_score = score
        if crops:
            views = [predictions, *(predict(config, blended, view) for view in crops)]
            variance = source_view_variance(views, mask, cameras)
            selection_score += config.recipe.source_stability_weight * variance**0.5
            history[-1].update(source_crop_variance_deg2=variance, selection_score=selection_score)
        if selection_score < best_blend:
            best_blend, selected, selected_mean = selection_score, epoch, score
            compact = (
                config.architecture == "tinyunet"
                and not config.recipe.ccc_unet
                and not config.recipe.tiny_ccc
            )
            export = compress_duplicate_edge(blended) if compact else blended
            if compact:
                folded = predict(config, export, batches[:1], compact=True)
                if np.abs(folded - predictions[: len(folded)]).max() > 2e-6:
                    raise ValueError("Duplicate-edge compression changed TinyUNet output")
            payload = dict(
                model=export.state_dict(),
                epoch=epoch,
                duplicate_edge_compressed=compact,
                architecture=config.architecture,
                **protocol,
            )
            if config.deployment_readout:
                payload["daylight_readout"] = config.deployment_readout
            atomic_write(root / "selected.pth", lambda stream: torch.save(payload, stream))
    atomic_json(
        root / "selection.json",
        dict(
            epoch=selected,
            mean=selected_mean,
            selection_score=best_blend,
            scored_extrapolation_head=historical_specialist,
            excluded=excluded,
            checkpoint_sha256=digest(root / "selected.pth"),
            history=history,
        ),
    )


def selected_model(config, root):
    seal = read_json(root / "selection.json")
    path = root / "selected.pth"
    if digest(path) != seal["checkpoint_sha256"]:
        raise ValueError("Source-selected checkpoint changed")
    saved = torch.load(path, map_location=config.device, weights_only=True)
    physical = saved.get("augmentation_contract") == PHYSICAL_CONTRACT
    if physical != config.recipe.physical_endpoints:
        raise ValueError("Deployment input endpoint order differs from the selected checkpoint")
    if saved["architecture"] != config.architecture or saved["epoch"] != seal["epoch"]:
        raise ValueError("Selected architecture or epoch differs from the requested run")
    if saved.get("daylight_readout", {}) != config.deployment_readout:
        raise ValueError("Selected checkpoint has a different fixed daylight readout")
    seed42()
    model = build_model(config.architecture, device=config.device, **config.model_kwargs, **config.deployment_readout)
    if "edge_locus.prototypes" in saved["model"]:
        model.edge_locus = IlluminantPrior(config.device)
    if "adaptive_prior.prototypes" in saved["model"]:
        model.adaptive_prior = AdaptiveIlluminantPrior(
            config.device,
            spatial="adaptive_prior.region_score.0.weight" in saved["model"],
            support_slots=saved["model"]["adaptive_prior.sensor_bank"].size(0)
            if "adaptive_prior.sensor_bank" in saved["model"]
            else 0,
        )
    if "illuminant_prior.prototypes" in saved["model"]:
        model.illuminant_prior = IlluminantPrior(
            config.device, learn_strength="illuminant_prior.strength_logit" in saved["model"]
        )
    if config.architecture == "hybridcc":
        model.to(memory_format=torch.channels_last)
    if config.architecture == "ccmnet":
        model.physical_endpoints = physical
    compact = saved["duplicate_edge_compressed"]
    if compact:
        model = compress_duplicate_edge(model)
    model.load_state_dict(saved["model"])
    return seal, model, compact


def evaluate(config, data, root):
    seal, model, compact = selected_model(config, root)
    target = data.dataset("evaluation")
    values = predict(config, model, input_batches(config, target, data.nus), compact)
    rows = [data.store.rows[i] for i in target.indices]
    if len(values) != len(rows):
        raise ValueError("Target prediction count differs from membership")
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["relative_path", "camera", "pred_r", "pred_g", "pred_b"])
    for row, value in zip(rows, values):
        writer.writerow([row["relative_path"], row["camera"], *map(float, value)])
    predictions = root / "predictions.csv"
    atomic_write(predictions, lambda stream: stream.write(buffer.getvalue().encode()))
    prediction_hash = digest(predictions)
    truth = []
    for row in rows:
        metadata = (data.store.root / row["metadata_relative"]).read_bytes()
        if hashlib.sha256(metadata).hexdigest() != row["metadata_sha256"]:
            raise ValueError("Target scoring metadata changed")
        truth.append(json.loads(metadata)["illuminant_color_raw"])
    errors = angular_errors(values, truth)
    per_camera, macro = camera_metrics(errors, [r["camera"] for r in rows])
    result = dict(
        selected_epoch=seal["epoch"],
        checkpoint_sha256=seal["checkpoint_sha256"],
        predictions_sha256=prediction_hash,
        images=len(rows),
        metrics=metrics(errors),
        per_camera=per_camera,
        camera_equal_metrics=macro,
    )
    atomic_json(root / "result.json", result)
    return result


def add_tcc(config, root, dataset, result):
    seal, model, compact = selected_model(config, root)
    if seal["checkpoint_sha256"] != result["checkpoint_sha256"]:
        raise ValueError("TCC and static evaluation require the same selected checkpoint")
    signature = dataset.input_signature()
    values = predict(config, model, tcc_batches(config, dataset), compact)
    if values.shape != (len(dataset), 3):
        raise ValueError("TCC predictions must contain one RGB triple per numbered frame")
    per_sequence = {}
    means = []
    with TemporaryDirectory(dir=root) as tmp:
        predictions = Path(tmp) / "tcc_predictions.csv"
        with predictions.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sequence", "frame", "relative_path", "pred_r", "pred_g", "pred_b"])
            for path, value in zip(dataset.frames, values):
                writer.writerow(
                    [
                        path.parent.name,
                        int(path.stem),
                        path.relative_to(dataset.split),
                        *value.tolist(),
                    ]
                )
        for directory, section in dataset.sequences.items():
            sequence = values[section]
            changes = temporal_stability(sequence)
            means.append(float(changes.mean()))
            per_sequence[directory.name] = dict(
                frames=len(sequence),
                mean_step_deg=means[-1],
                angular_variance_deg2=sequence_angular_variance(sequence),
            )
        tcc = dict(
            protocol=STABILITY_PROTOCOL,
            test_directory=str(dataset.split),
            review_manifest=config.tcc_review_manifest,
            review_sha256=dataset.review_sha256,
            inputs_stat_sha256=signature,
            camera_profile=PROFILE_SOURCE if config.architecture != "hybridcc" else None,
            sequences=len(means),
            frames=len(dataset),
            adjacent_pairs=len(dataset) - len(means),
            temporal_stability_deg=metrics(means),
            angular_variance_deg2=metrics(
                [s["angular_variance_deg2"] for s in per_sequence.values()]
            ),
            predictions_sha256=digest(predictions),
            per_sequence=per_sequence,
        )
        predictions.replace(root / predictions.name)
    atomic_json(root / "result.json", {**result, "tcc": tcc})
    return tcc
