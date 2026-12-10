"""Common output adapter, preserving each architecture's native forward API."""

from dataclasses import dataclass
from typing import Any

from colornet.models import get_model_spec


@dataclass
class Prediction:
    illuminant: Any
    probabilities: Any = None
    logits: Any = None
    filters: Any = None
    bias: Any = None
    patch_weights: Any = None
    hist_illuminant: Any = None
    spatial_illuminant: Any = None


def forward_batch(model, architecture, batch):
    """Execute one formal CUDA forward; no implicit CPU fallback or new probes."""
    spec = get_model_spec(architecture)
    required = (
        ("image_rgb",)
        if spec.input_kind == "rgb"
        else (
            "histogram",
            "model_histogram",
            "cm1",
            "cm2",
        )
    )
    missing = set(required) - set(batch)
    if missing:
        raise ValueError(f"Missing {architecture} input fields: {sorted(missing)}")
    if any(batch[key].device.type != "cuda" for key in required):
        raise ValueError("Training and formal prediction require CUDA tensors")
    if spec.input_kind == "rgb":
        output = model(batch["image_rgb"])
        return Prediction(output["Ln"], patch_weights=output["weights"])
    from colornet.training.losses import build_heatmap_logits

    extra = (
        {"frame_quality": batch["frame_quality"]}
        if getattr(model, "adaptive_prior", None) is not None
        else {}
    )
    if getattr(model, "deploy_edge_confidence", False):
        from colornet.models.edge_confidence import edge_statistics
        stats = batch.get("edge_confidence_stats")
        if stats is None:
            stats = edge_statistics(batch["histogram"][:, 1], batch.get("image_rgb"), batch.get("first_order_edges"))
        extra["edge_confidence_stats"] = stats
    if getattr(model, "spatial_context", False):
        rgb_src = batch.get("spatial_rgb")
        if rgb_src is None:
            rgb_src = batch.get("image_rgb")
        if rgb_src is None:
            raise ValueError("spatial_context TinyUNet requires image_rgb or spatial_rgb")
        extra["image_rgb"] = rgb_src
    if "region_features" in batch:
        extra["region_features"] = batch["region_features"]
    cm1, cm2 = batch["cm1"], batch["cm2"]
    if architecture == "ccmnet" and getattr(model, "physical_endpoints", False):
        # Official CCMNet get_illum_hist interpolates cm1 as D65 and cm2 as A.
        cm1, cm2 = cm2, cm1
    illuminant, probability, filters, bias, convolved = model(
        batch["histogram"],
        model_in_N=batch["model_histogram"],
        cm1=cm1,
        cm2=cm2,
        **extra,
    )
    hist_illum = getattr(model, "_last_hist_rgb", None)
    if hasattr(model, "_last_hist_rgb"):
        model._last_hist_rgb = None
    spatial_illum = getattr(model, "_last_spatial_rgb", None)
    if hasattr(model, "_last_spatial_rgb"):
        model._last_spatial_rgb = None
    return Prediction(
        illuminant,
        probability,
        build_heatmap_logits(convolved, bias),
        filters,
        bias,
        hist_illuminant=hist_illum,
        spatial_illuminant=spatial_illum,
    )
