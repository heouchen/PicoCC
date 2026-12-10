"""One raw checkpoint per completed epoch permits fully deferred source selection."""

from pathlib import Path
import copy
import random

import torch
import torch.nn.functional as F
import numpy as np

from colornet.artifacts import atomic_json, atomic_write, digest
from colornet.augmentation.calibration_pool import require_same_calibration_resume
from colornet.data.execution import EpochOrder, cuda_batch, loader
from colornet.histograms import random_crop_batch
from colornet.models import build_model
from colornet.models.daylight import shrink_to_sensor_locus, translated_grid_subpixel
from colornet.models.illuminant_prior import AdaptiveIlluminantPrior, IlluminantPrior
from colornet.models.tinyunet import robust_fuse_uv
from colornet import ops
from colornet.models.prediction import forward_batch
from colornet.training.device import seed42
from colornet.training.batches import prepare_inputs
from colornet.training.light_response import PairedReferenceLights, light_pair_loss
from colornet.training.losses import (
    angular_error_per_sample,
    gt_emd_loss,
    illuminant_heatmap_loss,
    sliced_emd_loss,
)
from colornet.training.primary_views import PrimaryViews, same_light_scene_views
from colornet.training.sampling import stream_seed
from colornet.training.schedule import epoch_lr
from colornet.training.stage2 import capture_offset, donor_crop_sources, donor_positions
from colornet.training.teacher import (
    aligned_direction_mask,
    load_spatial_teacher,
    load_teacher,
    native_teacher,
    tiny_teacher_forward,
)
from colornet.training.virtual_pairs import SameLightVirtualPairs


def load_model(config):
    seed42()
    readout = config.deployment_readout if config.recipe.train_deployed_loss else {}
    model = build_model(config.architecture, device=config.device, **config.model_kwargs, **readout)
    initial = torch.load(config.initial, map_location=config.device, weights_only=True)
    state = dict(initial["model"])
    if config.recipe.learnable_fusion and not any(k.startswith("fusion.") for k in state):
        state.update({"fusion." + k: v for k, v in model.fusion.state_dict().items()})
    model.load_state_dict(state)
    if config.recipe.source_illuminant_prior:
        model.illuminant_prior = IlluminantPrior(
            config.device, learn_strength=config.recipe.wide_brightness
        )
    if config.recipe.edge_locus:
        model.edge_locus = IlluminantPrior(config.device)
    if config.recipe.adaptive_prior_head:
        model.adaptive_prior = AdaptiveIlluminantPrior(
            config.device,
            spatial=config.recipe.patch_consensus,
            support_slots=len(config.calibrations())
            if config.recipe.calibration_extrapolation
            else 0,
        )
    if config.architecture == "hybridcc":
        model.to(memory_format=torch.channels_last)
    if config.architecture == "ccmnet":
        model.physical_endpoints = config.recipe.physical_endpoints
    return model


def optimizer_for(model, architecture, recipe):
    if architecture == "tinyunet" and recipe.spatial_context:
        hist_params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("spatial_encoder.") and not n.startswith("fusion.")
        ]
        spat_head = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and n.startswith("spatial_encoder.") and not n.startswith("spatial_encoder.backbone.")
        ]
        spat_bb = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and n.startswith("spatial_encoder.backbone.")
        ]
        fusion_params = [
            p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fusion.")
        ]
        groups = [
            {"params": hist_params, "peak": recipe.learning_rate, "weight_decay": recipe.weight_decay},
            {"params": spat_head, "peak": recipe.learning_rate, "weight_decay": 5e-5},
            {"params": spat_bb, "peak": recipe.learning_rate * recipe.backbone_lr_scale, "weight_decay": 5e-5},
            {"params": fusion_params, "peak": recipe.learning_rate * 0.5, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW([g for g in groups if g["params"]], lr=recipe.learning_rate)
    groups = []
    for backbone in (False, True):
        params = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad
            and (architecture == "hybridcc" and n.startswith("backbone.")) == backbone
        ]
        if params:
            groups.append(
                {
                    "params": params,
                    "peak": recipe.learning_rate * (recipe.backbone_lr_scale if backbone else 1),
                }
            )
    return torch.optim.AdamW(groups, lr=recipe.learning_rate, weight_decay=recipe.weight_decay)


def raw_path(root, epoch):
    return Path(root) / f"raw_{epoch:03d}.pth"


def fit(config, data, root, plan):
    model = load_model(config)
    if plan.get("parent_checkpoint"):
        reference = plan["parent_checkpoint"]
        path = Path(reference["run"]) / "selected.pth"
        if digest(path) != reference["sha256"]:
            raise ValueError("Fine-tuning parent changed after planning")
        saved = torch.load(path, map_location=config.device, weights_only=True)
        for key in ("augmentation_calibration_scope", "augmentation_calibration_modules"):
            if saved[key] != plan[key]:
                raise ValueError("Parent checkpoint calibration protocol differs")
        state = saved["model"]
        if saved.get("duplicate_edge_compressed"):
            key = "encoder.encoders.0.0.double_conv_1.conv.weight"
            w = state[key]
            half = w[:, 1:2] * 0.5
            state[key] = torch.cat((w[:, :1], half, half, w[:, 2:]), dim=1)
        if config.recipe.adaptive_prior_head and "adaptive_prior.prototypes" not in state:
            state.update(
                {"adaptive_prior." + k: v for k, v in model.adaptive_prior.state_dict().items()}
            )
        if config.recipe.edge_locus and "edge_locus.prototypes" not in state:
            state.update({"edge_locus." + k: v for k, v in model.edge_locus.state_dict().items()})
        if config.recipe.spatial_context and "spatial_encoder.wp_logT" not in state:
            state.update(
                {"spatial_encoder." + k: v for k, v in model.spatial_encoder.state_dict().items()}
            )
        if config.recipe.learnable_fusion and not any(k.startswith("fusion.") for k in state):
            state.update({"fusion." + k: v for k, v in model.fusion.state_dict().items()})
        model.load_state_dict(state)
    frozen_hist_spatial = bool(plan.get("parent_checkpoint") and config.recipe.spatial_context)
    if config.recipe.adaptive_prior_head:
        model.requires_grad_(False)
        model.adaptive_prior.requires_grad_(True)
    elif frozen_hist_spatial:
        model.requires_grad_(False)
        model.spatial_encoder.requires_grad_(True)
        if model.fusion is not None:
            model.fusion.requires_grad_(True)
    recipe = config.recipe
    teacher = load_teacher(config)
    spatial_teacher_model = load_spatial_teacher(config)
    optimizer = optimizer_for(model, config.architecture, recipe)
    amp = config.architecture == "hybridcc"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    virtual_pairs = (
        SameLightVirtualPairs(
            data.calibrations,
            config.device,
            physical_endpoints=recipe.physical_endpoints,
        )
        if recipe.virtual_scene_variance_weight
        else None
    )
    train = data.dataset("train")
    light_pairs = (
        PairedReferenceLights(
            train,
            plan["augmentation_calibration_modules"],
            shared_scenes=recipe.light_pair_scene_weight is not None,
            warm_reference_batch_size=config.batch_size if recipe.light_pair_warm_reference else None,
        )
        if recipe.light_pair_response_weight is not None
        else None
    )
    if recipe.shared_donor_fraction:
        # Request the existing training-only per-scene forward matrix from each worker.
        train.scene_pairs = True
    if recipe.source_illuminant_prior:
        model.illuminant_prior.fit_source(train)
    if recipe.adaptive_prior_head:
        model.adaptive_prior.fit_source(train)
    if recipe.edge_locus:
        model.edge_locus.fit_source(train)
    light_keys = {}
    if recipe.group_native_lights:
        for i, row in train.metadata.items():
            rgb = np.asarray(row["illuminant_color_raw"])
            rb = np.round(rgb[[0, 2]] / rgb[1], decimals=4)
            light_keys[i] = (data.store.rows[i]["camera"], *rb)
    order = EpochOrder(data.store, config.task, recipe.virtual_probability, light_keys=light_keys)
    batches = loader(train, config.batch_size, sampler=order, workers=config.workers)
    views = PrimaryViews(
        data.store,
        config.task,
        train.metadata,
        "primary_relight" if recipe.crop_consistency_weight else "primary_crop_relight",
        recipe.crop_min_scale,
        relighting_rule=recipe.relighting_rule,
        high_cct_reference_fraction=recipe.high_cct_reference_fraction,
        high_cct_gain_exponent=recipe.high_cct_gain_exponent,
        calibrations=data.calibrations,
        physical_endpoints=recipe.physical_endpoints,
    )
    resume = root / "resume.pth"
    protocol = {k: v for k, v in plan.items() if k.startswith("augmentation_")}
    binding = digest(root / "plan.json")
    history = []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        require_same_calibration_resume(state, protocol["augmentation_contract"], data.calibrations)
        if state["plan_sha256"] != binding:
            raise ValueError("Resume state belongs to a different run")
        history = state["history"]
        path = raw_path(root, len(history))
        if digest(path) != history[-1]["sha256"]:
            raise ValueError("Raw checkpoint changed")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], config.device)
    # Stage-2 self-ensembling (Mean Teacher): a per-step EMA of the spatial encoder supplies the
    # cross-view consistency target during training and is itself the exported network, so the
    # flat-basin benefit of weight averaging is obtained inside ONE end-to-end training run.
    mean_teacher = None
    mt_step = 0
    if recipe.mean_teacher_decay and frozen_hist_spatial:
        mean_teacher = copy.deepcopy(model.spatial_encoder).eval().requires_grad_(False)
        if resume.exists() and "student_model" in state:
            model.load_state_dict(state["student_model"])
            mt_step = int(state.get("mean_teacher_step", 0))
    for epoch in range(len(history), config.epochs):
        order.epoch = epoch
        views.begin_epoch(epoch)
        if light_pairs is not None:
            light_pairs.begin_epoch(epoch)
        if "high_cct_reference" in views.plan:
            high_requests = np.zeros(len(data.store.rows), dtype=bool)
            high_requests[views.plan["high_cct_reference"]["high_query_indices"]] = True
            high_virtual = 0
        pair_rng = np.random.default_rng(
            stream_seed(config.task, epoch, "same_light_virtual_pairs")
        )
        crop_rng = random.Random(stream_seed(config.task, epoch, "consistency_crop"))
        donor_rng = np.random.default_rng(stream_seed(config.task, epoch, "shared_donor_crop"))
        capture_rng = np.random.default_rng(stream_seed(config.task, epoch, "capture_black_level"))
        donor_count = donor_virtual = 0
        for group in optimizer.param_groups:
            group["lr"] = epoch_lr(
                group["peak"],
                recipe.minimum_lr,
                epoch,
                recipe.schedule_epochs,
                recipe.warmup_epochs,
            )
        model.train()
        seen, virtual, steps = 0, 0, 0
        total = torch.zeros((), device=config.device)
        for batch in batches:
            if "high_cct_reference" in views.plan:
                high_virtual += int(
                    (high_requests[batch["index"].numpy()] & batch["virtual"].numpy()).sum()
                )
            inputs, truth, cm1, cm2 = cuda_batch(
                batch,
                config.architecture,
                data.nus,
                config.device,
                primary_view=views,
                physical_endpoints=recipe.physical_endpoints,
                patch_consensus=recipe.patch_consensus,
                frame_quality=recipe.adaptive_prior_head,
                multiscale_edges=recipe.multiscale_edges,
                brightness=recipe.wide_brightness,
            )
            clean_inputs = inputs
            if recipe.capture_black_level:
                primary_rgb = capture_offset(
                    clean_inputs["image_rgb"], recipe.capture_black_level, capture_rng
                )
                inputs = prepare_inputs(
                    primary_rgb,
                    cm1,
                    cm2,
                    config.architecture,
                    brightness=recipe.wide_brightness,
                    patch_consensus=recipe.patch_consensus,
                    frame_quality=recipe.adaptive_prior_head,
                    multiscale_edges=recipe.multiscale_edges,
                )
            optimizer.zero_grad(set_to_none=True)
            if frozen_hist_spatial:
                # Stage 2: frozen TinyUNet histogram branch; boost spatial context encoder on fused + spatial loss
                # (+ bias-free structural distillation from final_v13 when teacher is provided).
                model.eval()
                model.spatial_encoder.train()
                if model.fusion is not None:
                    model.fusion.train()
                s_img = clean_inputs["image_rgb"]
                if crop_rng.random() < 0.5:
                    s_img = torch.flip(s_img, dims=(-1,))
                fuse_w = 0.35 if recipe.micro_spatial else 0.50
                spatial_teacher = getattr(teacher, "spatial_encoder", None) if teacher is not None else None
                with torch.no_grad():
                    hist_uv, hist_p, _ = model.base_distribution(inputs["model_histogram"], cm1, cm2)
                    h_var = model.histogram_variance(hist_p, hist_uv) if model.fusion is not None else None
                    mt_rgb = (
                        ops.uv_to_rgb(mean_teacher(s_img, cm1, cm2).float(), tensor=True)
                        if mean_teacher is not None
                        else None
                    )
                    if spatial_teacher is not None:
                        t_uv, t_w, t_fp, t_sal = spatial_teacher(s_img, cm1, cm2, return_details=True)[:4]
                        t_fp_n = F.normalize(t_fp.float(), dim=-1)
                        t_gram = torch.bmm(t_fp_n, t_fp_n.transpose(1, 2))
                with torch.amp.autocast("cuda", enabled=False):
                    if spatial_teacher is not None:
                        s_uv, s_w, s_fp, s_sal, s_var = model.spatial_encoder(s_img, cm1, cm2, return_details=True)
                    elif model.fusion is not None or recipe.spatial_patch_consensus_weight:
                        s_uv, s_var = model.spatial_encoder(s_img, cm1, cm2, return_variance=True)
                    else:
                        s_uv = model.spatial_encoder(s_img, cm1, cm2)
                        s_var = None
                    s_rgb = ops.uv_to_rgb(s_uv, tensor=True)
                    if model.fusion is not None:
                        f_uv = model.fusion(hist_uv, h_var, s_uv, s_var, cm1, cm2, detach_variance=True)
                    else:
                        f_uv = shrink_to_sensor_locus((1.0 - fuse_w) * hist_uv + fuse_w * s_uv, cm1, cm2, 0.10)
                    if recipe.locus_shrink:
                        f_uv = shrink_to_sensor_locus(f_uv, cm1, cm2, recipe.locus_shrink)
                    f_rgb = ops.uv_to_rgb(f_uv, tensor=True)
                    loss = (
                        angular_error_per_sample(f_rgb.float(), truth.float()).mean()
                        + angular_error_per_sample(s_rgb.float(), truth.float()).mean()
                    )
                    if recipe.spatial_patch_consensus_weight and s_var is not None:
                        p_rgb = model.spatial_encoder._last_patch_rgb.float()
                        p_w = model.spatial_encoder._last_patch_w.float().detach()
                        b_sz, n_patch = p_w.shape
                        p_gt = truth.float()[:, None, :].expand(b_sz, n_patch, 3)
                        p_ang = angular_error_per_sample(
                            p_rgb.reshape(-1, 3), p_gt.reshape(-1, 3)
                        ).reshape(b_sz, n_patch)
                        patch_loss = (p_w * p_ang).sum(dim=1).mean()
                        loss = loss + recipe.spatial_patch_consensus_weight * (
                            0.25 * patch_loss + 2.0 * s_var.float().mean()
                        )
                    if spatial_teacher is not None:
                        kl_w = (t_w * (t_w.clamp_min(1e-7).log() - s_w.clamp_min(1e-7).log())).sum(dim=1).mean()
                        s_fp_n = F.normalize(s_fp.float(), dim=-1)
                        s_gram = torch.bmm(s_fp_n, s_fp_n.transpose(1, 2))
                        gram_loss = F.smooth_l1_loss(s_gram, t_gram)
                        sal_loss = F.smooth_l1_loss(s_sal.float(), t_sal.float())
                        loss = loss + 1.2 * kl_w + 4.0 * gram_loss + 6.0 * sal_loss
                        if recipe.spatial_teacher_dir_weight:
                            t_rgb = ops.uv_to_rgb(t_uv, tensor=True)
                            t_conf = (
                                (-angular_error_per_sample(t_rgb.float(), truth.float()) / 4.0)
                                .exp()
                                .detach()
                            )
                            dir_s = (
                                t_conf * angular_error_per_sample(s_rgb.float(), t_rgb.float())
                            ).mean()
                            loss = loss + recipe.spatial_teacher_dir_weight * dir_s
                    if recipe.crop_consistency_weight:
                        crop_base = s_img
                        if recipe.shared_donor_fraction:
                            target_count = round((seen + len(truth)) * recipe.shared_donor_fraction)
                            selected = min(len(truth), target_count - donor_count)
                            anchors, donors = donor_positions(len(truth), selected, donor_rng)
                            crop_base = donor_crop_sources(
                                clean_inputs["image_rgb"],
                                truth,
                                batch,
                                views,
                                anchors,
                                donors,
                                recipe.physical_endpoints,
                            )
                            donor_count += len(anchors)
                            donor_virtual += int(batch["virtual"][anchors].sum())
                        s_crop = random_crop_batch(crop_base, recipe.crop_min_scale, crop_rng)
                        if recipe.spatial_patch_consensus_weight:
                            exp_gain = (
                                torch.empty(len(truth), 1, 1, 1, device=truth.device)
                                .uniform_(-0.25, 0.25)
                                .exp2()
                            )
                            s_crop = torch.where(
                                s_crop > 0.97, 1.0, (s_crop * exp_gain).clamp(0.0, 1.0)
                            )
                        if model.fusion is not None:
                            s_uv2, s_var2 = model.spatial_encoder(s_crop, cm1, cm2, return_variance=True)
                            f_uv2 = model.fusion(hist_uv, h_var, s_uv2, s_var2, cm1, cm2, detach_variance=True)
                        else:
                            s_uv2 = model.spatial_encoder(s_crop, cm1, cm2)
                            f_uv2 = shrink_to_sensor_locus((1.0 - fuse_w) * hist_uv + fuse_w * s_uv2, cm1, cm2, 0.10)
                        s_rgb2 = ops.uv_to_rgb(s_uv2, tensor=True)
                        if recipe.locus_shrink:
                            f_uv2 = shrink_to_sensor_locus(f_uv2, cm1, cm2, recipe.locus_shrink)
                        f_rgb2 = ops.uv_to_rgb(f_uv2, tensor=True)
                        c_gt = (
                            angular_error_per_sample(f_rgb2.float(), truth.float()).mean()
                            + angular_error_per_sample(s_rgb2.float(), truth.float()).mean()
                        )
                        s_target = mt_rgb if mt_rgb is not None else s_rgb.detach().float()
                        s_ang = angular_error_per_sample(s_rgb2.float(), s_target)
                        s_dis = (0.25 * s_ang.square() if recipe.paired_angular_variance else s_ang).mean()
                        if mt_rgb is not None:
                            # Student full view is also pulled toward the self-ensemble (two-view MT).
                            f_ang_mt = angular_error_per_sample(s_rgb.float(), mt_rgb)
                            s_dis = s_dis + 0.5 * (0.25 * f_ang_mt.square()).mean()
                        if model.fusion is not None or recipe.spatial_patch_consensus_weight:
                            f_ang = angular_error_per_sample(f_rgb2.float(), f_rgb.detach().float())
                            f_dis = (0.25 * f_ang.square() if recipe.paired_angular_variance else f_ang).mean()
                            s_dis = s_dis + 0.5 * f_dis
                        loss = loss.lerp(c_gt, 0.25) + recipe.crop_consistency_weight * s_dis
            else:
              with torch.amp.autocast("cuda", enabled=amp):
                pred = forward_batch(model, config.architecture, inputs)
                if recipe.spatial_context and pred.spatial_illuminant is not None:
                    # Strictly decoupled branch losses: histogram branch gets EXACT win_v3 gradients;
                    # when learnable_fusion is enabled, also train the unified fusion module end-to-end.
                    loss = angular_error_per_sample(pred.hist_illuminant.float(), truth.float()).mean()
                    spatial_loss = angular_error_per_sample(pred.spatial_illuminant.float(), truth.float()).mean()
                    if recipe.learnable_fusion:
                        spatial_loss = spatial_loss + angular_error_per_sample(pred.illuminant.float(), truth.float()).mean()
                else:
                    loss = angular_error_per_sample(pred.illuminant.float(), truth.float()).mean()
                    spatial_loss = None
                if recipe.adaptive_prior_head:
                    prob = pred.probabilities.detach()
                    u, v = ops.from_coord_to_uv(
                        model.input_size,
                        (prob * model.u_coord).sum((1, 2)),
                        (prob * model.v_coord).sum((1, 2)),
                    )
                    base = ops.uv_to_rgb(torch.stack((u, v), dim=1), tensor=True)
                    loss = loss + 0.25 * angular_error_per_sample(pred.illuminant, base).mean()
                if recipe.heatmap_weight:
                    loss = loss + recipe.heatmap_weight * illuminant_heatmap_loss(
                        pred.logits, truth, sigma=recipe.heatmap_sigma
                    )
                if recipe.gt_emd_weight and hasattr(model, "u_coord"):
                    loss = loss + recipe.gt_emd_weight * gt_emd_loss(
                        pred.probabilities, truth, model.u_coord, model.v_coord
                    )
                if recipe.heatmap_var_weight and hasattr(model, "histogram_variance"):
                    h_src = (
                        pred.hist_illuminant
                        if (recipe.spatial_context and pred.hist_illuminant is not None)
                        else pred.illuminant
                    )
                    log_h = h_src.float().clamp_min(ops.EPS).log()
                    h_uv = torch.stack((log_h[:, 1] - log_h[:, 0], log_h[:, 1] - log_h[:, 2]), dim=1)
                    loss = loss + recipe.heatmap_var_weight * model.histogram_variance(
                        pred.probabilities.float(), h_uv
                    ).mean()
                if recipe.crop_consistency_weight:
                    crop_source = clean_inputs["image_rgb"]
                    if recipe.shared_donor_fraction:
                        target_count = round((seen + len(truth)) * recipe.shared_donor_fraction)
                        selected = min(len(truth), target_count - donor_count)
                        anchors, donors = donor_positions(len(truth), selected, donor_rng)
                        crop_source = donor_crop_sources(
                            crop_source,
                            truth,
                            batch,
                            views,
                            anchors,
                            donors,
                            recipe.physical_endpoints,
                        )
                        donor_count += len(anchors)
                        donor_virtual += int(batch["virtual"][anchors].sum())
                    if recipe.same_light_scene_pairs:
                        crop_source = same_light_scene_views(
                            crop_source, truth, batch, data.store.rows
                        )
                    crop = random_crop_batch(crop_source, recipe.crop_min_scale, crop_rng)
                    if recipe.capture_black_level:
                        crop = capture_offset(crop, recipe.capture_black_level, capture_rng)
                    if recipe.quantized_exposure_pairs:
                        gain = (
                            torch.empty(len(crop), 1, 1, 1, device=crop.device)
                            .uniform_(-1.5, 1.5)
                            .exp2()
                        )
                        exposed = torch.where(crop > 0.95, 1.0, (crop * gain).clamp_max(1))
                        crop = (exposed * 255).round() / 255
                    crop_inputs = prepare_inputs(
                        crop,
                        cm1,
                        cm2,
                        config.architecture,
                        brightness=recipe.wide_brightness,
                        patch_consensus=recipe.patch_consensus,
                        frame_quality=recipe.adaptive_prior_head,
                        multiscale_edges=recipe.multiscale_edges,
                    )
                    if recipe.spatial_context and pred.hist_illuminant is not None:
                        # Histogram branch gets EXACT win_v3 donor/crop stability gradients.
                        second_uv, second_p, second_logits = model.base_distribution(
                            crop_inputs["model_histogram"], cm1, cm2
                        )
                        second_hist = ops.uv_to_rgb(second_uv, tensor=True)
                        h_anchor = (
                            pred.hist_illuminant.detach()
                            if recipe.clean_view_teacher
                            else pred.hist_illuminant
                        )
                        h_angles = angular_error_per_sample(second_hist, h_anchor)
                        h_dis = (
                            0.25 * h_angles.square() if recipe.paired_angular_variance else h_angles
                        ).mean()
                        crop_loss = angular_error_per_sample(second_hist, truth).mean()
                        if recipe.heatmap_weight:
                            crop_loss = crop_loss + recipe.heatmap_weight * illuminant_heatmap_loss(
                                second_logits, truth, sigma=recipe.heatmap_sigma
                            )
                        if recipe.heatmap_var_weight and hasattr(model, "histogram_variance"):
                            crop_loss = crop_loss + recipe.heatmap_var_weight * model.histogram_variance(
                                second_p.float(), second_uv.float()
                            ).mean()
                        view_weight = 0.25 if recipe.clean_view_teacher else 0.5
                        loss = loss.lerp(crop_loss, view_weight) + recipe.crop_consistency_weight * h_dis
                        # Calibrated Compact HybridCC branch gets 50% donor + 50% same-scene crop + exposure jitter.
                        use_donor = (torch.arange(len(truth), device=truth.device) % 2 == 0)[:, None, None, None]
                        s_base = torch.where(use_donor, crop_source, clean_inputs["image_rgb"])
                        s_view = random_crop_batch(s_base, 0.5, crop_rng)
                        exp_gain = (
                            torch.empty(len(truth), 1, 1, 1, device=truth.device)
                            .uniform_(-0.4, 0.4)
                            .exp2()
                        )
                        s_view = torch.where(s_view > 0.97, 1.0, (s_view * exp_gain).clamp(0.0, 1.0))
                        s_uv2 = model.spatial_encoder(s_view, cm1, cm2)
                        s_rgb2 = ops.uv_to_rgb(s_uv2, tensor=True)
                        s_angles = angular_error_per_sample(s_rgb2, pred.spatial_illuminant.detach())
                        s_dis = (0.25 * s_angles.square()).mean()
                        s_gt = angular_error_per_sample(s_rgb2, truth).mean()
                        spatial_loss = spatial_loss.lerp(s_gt, 0.25) + 0.60 * s_dis
                        second_probs = second_p
                    else:
                        second = forward_batch(model, config.architecture, crop_inputs)
                        crop_loss = angular_error_per_sample(second.illuminant, truth).mean()
                        if recipe.heatmap_weight:
                            crop_loss = crop_loss + recipe.heatmap_weight * illuminant_heatmap_loss(
                                second.logits, truth, sigma=recipe.heatmap_sigma
                            )
                        if recipe.gt_emd_weight and hasattr(model, "u_coord"):
                            crop_loss = crop_loss + recipe.gt_emd_weight * gt_emd_loss(
                                second.probabilities, truth, model.u_coord, model.v_coord
                            )
                        if recipe.heatmap_var_weight and hasattr(model, "histogram_variance"):
                            log_s = second.illuminant.float().clamp_min(ops.EPS).log()
                            s2_uv = torch.stack((log_s[:, 1] - log_s[:, 0], log_s[:, 1] - log_s[:, 2]), dim=1)
                            crop_loss = crop_loss + recipe.heatmap_var_weight * model.histogram_variance(
                                second.probabilities.float(), s2_uv
                            ).mean()
                        anchor = (
                            pred.illuminant.detach() if recipe.clean_view_teacher else pred.illuminant
                        )
                        angles = angular_error_per_sample(second.illuminant, anchor)
                        # For a pair of normalized directions each is half their
                        # separation from the normalized mean direction.
                        disagreement = (
                            0.25 * angles.square() if recipe.paired_angular_variance else angles
                        ).mean()
                        view_weight = 0.25 if recipe.clean_view_teacher else 0.5
                        loss = (
                            loss.lerp(crop_loss, view_weight)
                            + recipe.crop_consistency_weight * disagreement
                        )
                        second_probs = second.probabilities
                    if recipe.heatmap_consistency_weight:
                        p1 = (
                            pred.probabilities.detach()
                            if recipe.clean_view_teacher
                            else pred.probabilities
                        )
                        p2 = second_probs
                        mid = (0.5 * (p1 + p2)).clamp_min(1e-9)
                        js = 0.5 * (
                            (p1 * (p1.clamp_min(1e-9).log() - mid.log())).sum(dim=(1, 2))
                            + (p2 * (p2.clamp_min(1e-9).log() - mid.log())).sum(dim=(1, 2))
                        ).mean()
                        loss = loss + recipe.heatmap_consistency_weight * js
                    if recipe.heatmap_emd_weight:
                        p1 = (
                            pred.probabilities.detach()
                            if recipe.clean_view_teacher
                            else pred.probabilities
                        )
                        loss = loss + recipe.heatmap_emd_weight * sliced_emd_loss(p1, second_probs)
                    if recipe.edge_consistency_weight:
                        # Change only first- and second-order edge histograms.
                        # The full-image RAW, brightness and camera channels stay fixed.
                        f, g = inputs["model_histogram"], crop_inputs["model_histogram"]
                        h, j = inputs["histogram"], crop_inputs["histogram"]
                        altered_model_h = torch.cat((f[:, :, :1], g[:, :, 1:4], f[:, :, 4:]), dim=2)
                        if recipe.spatial_context and pred.hist_illuminant is not None:
                            alt_uv, _, _ = model.base_distribution(altered_model_h, cm1, cm2)
                            response = ops.uv_to_rgb(alt_uv, tensor=True)
                            edge_anchor = pred.hist_illuminant
                        else:
                            altered = {
                                **inputs,
                                "histogram": torch.cat((h[:, :1], j[:, 1:4], h[:, 4:]), dim=1),
                                "model_histogram": altered_model_h,
                            }
                            response = forward_batch(model, config.architecture, altered).illuminant
                            edge_anchor = pred.illuminant
                        delta = angular_error_per_sample(response, edge_anchor)
                        loss = loss + recipe.edge_consistency_weight * 0.25 * delta.square().mean()
                    if recipe.hist_linearity_weight and config.architecture == "tinyunet":
                        # CCMNet functional equation: F*(lam*H1 + (1-lam)*H2) + B = lam*L1 + (1-lam)*L2
                        f, g = inputs["model_histogram"], crop_inputs["model_histogram"]
                        n_hc = model.histogram_channels
                        lam = torch.empty(len(truth), 1, 1, 1, 1, device=truth.device).uniform_(0.25, 0.75)
                        h_mix = (lam * f[:, :, :n_hc].square() + (1.0 - lam) * g[:, :, :n_hc].square()).clamp_min(0.0).sqrt()
                        mh_mix = torch.cat((h_mix, f[:, :, n_hc:]), dim=2)
                        mix_uv, mix_p, mix_logits = model.base_distribution(mh_mix, cm1, cm2)
                        mix_rgb = ops.uv_to_rgb(mix_uv, tensor=True)
                        lam_2d = lam.view(len(truth), 1, 1)
                        # Match mixed-histogram logits to linear combination of anchor & crop logits (detached)
                        ref_logits = (lam_2d * pred.logits.detach().float() + (1.0 - lam_2d) * (
                            second_logits.detach().float() if (recipe.spatial_context and pred.hist_illuminant is not None) else second.logits.detach().float()
                        ))
                        lin_kl = F.kl_div(
                            (mix_logits.float().flatten(1) / 1.5).log_softmax(1),
                            (ref_logits.flatten(1) / 1.5).softmax(1),
                            reduction="batchmean",
                        ) * (1.5 ** 2)
                        mix_anchor = (
                            pred.hist_illuminant.detach().float()
                            if (recipe.spatial_context and pred.hist_illuminant is not None)
                            else pred.illuminant.detach().float()
                        )
                        mix_ang = angular_error_per_sample(mix_rgb.float(), mix_anchor)
                        mix_dis = (0.25 * mix_ang.square() if recipe.paired_angular_variance else mix_ang).mean()
                        loss = loss + recipe.hist_linearity_weight * (mix_dis + 0.5 * lin_kl)
                if recipe.equivariance_weight and config.architecture == "tinyunet":
                    # 1) CCMNet-inspired 2D log-chroma shift-equivariance (zero teacher):
                    # scaling RGB by diagonal gain g shifts both histogram and heatmap by (du, dv).
                    b_eq = len(truth)
                    du = torch.empty(b_eq, device=truth.device).uniform_(-0.35, 0.35)
                    dv = torch.empty(b_eq, device=truth.device).uniform_(-0.35, 0.35)
                    gain = torch.stack(((-du).exp(), torch.ones_like(du), (-dv).exp()), dim=1)
                    gain_safe = gain / gain.amax(dim=1, keepdim=True)
                    eq_rgb_in = (clean_inputs["image_rgb"] * gain_safe[:, :, None, None]).clamp(0.0, 1.0)
                    eq_truth = F.normalize(truth * gain_safe, dim=1)
                    eq_inputs = prepare_inputs(
                        eq_rgb_in,
                        cm1,
                        cm2,
                        config.architecture,
                        brightness=recipe.wide_brightness,
                        patch_consensus=recipe.patch_consensus,
                        frame_quality=recipe.adaptive_prior_head,
                        multiscale_edges=recipe.multiscale_edges,
                    )
                    eq_pred = forward_batch(model, config.architecture, eq_inputs)
                    eq_out = (
                        eq_pred.hist_illuminant
                        if (recipe.spatial_context and eq_pred.hist_illuminant is not None)
                        else eq_pred.illuminant
                    )
                    eq_gt = angular_error_per_sample(eq_out.float(), eq_truth.float()).mean()
                    if recipe.heatmap_weight:
                        eq_gt = eq_gt + recipe.heatmap_weight * illuminant_heatmap_loss(
                            eq_pred.logits, eq_truth, sigma=recipe.heatmap_sigma
                        )
                    unshifted_pred = F.normalize(eq_out.float() / gain_safe.clamp_min(1e-6), dim=1)
                    eq_anchor = (
                        pred.hist_illuminant.detach().float()
                        if (recipe.spatial_context and pred.hist_illuminant is not None)
                        else pred.illuminant.detach().float()
                    )
                    eq_ang = angular_error_per_sample(unshifted_pred, eq_anchor)
                    eq_dir_dis = (0.25 * eq_ang.square() if recipe.paired_angular_variance else eq_ang).mean()
                    low_b, high_b = ops.get_hist_boundary()
                    steps_eq = model.input_size / (high_b - low_b)
                    p_ref = translated_grid_subpixel(
                        pred.probabilities.detach().float()[:, None],
                        dv * steps_eq,
                        -du * steps_eq,
                        0.0,
                    )[:, 0]
                    p_ref = p_ref / p_ref.sum(dim=(1, 2), keepdim=True).clamp_min(1e-9)
                    p_eq = eq_pred.probabilities.float()
                    mid_eq = (0.5 * (p_ref + p_eq)).clamp_min(1e-9)
                    js_eq = 0.5 * (
                        (p_ref * (p_ref.clamp_min(1e-9).log() - mid_eq.log())).sum(dim=(1, 2))
                        + (p_eq * (p_eq.clamp_min(1e-9).log() - mid_eq.log())).sum(dim=(1, 2))
                    ).mean()
                    # 2) CCMNet/FFCC-style 2D spatial smoothness on logits (suppresses high-freq OOD overfitting):
                    loss = (
                        loss.lerp(eq_gt, 0.25)
                        + recipe.equivariance_weight * (eq_dir_dis + 1.5 * js_eq)
                    )
                if recipe.logit_smooth_weight and config.architecture == "tinyunet":
                    if getattr(model, "tiny_ccc", False) and getattr(model, "_last_ccc_F", None) is not None:
                        # Exact CCMNet/FFCC smoothness on camera-only F, B + residual anchoring
                        ff = model._last_ccc_F.float()
                        bb = model._last_ccc_B.float()
                        f_smooth = (
                            (ff[:, :, :, 1:] - ff[:, :, :, :-1]).square().mean()
                            + (ff[:, :, 1:, :] - ff[:, :, :-1, :]).square().mean()
                        )
                        b_smooth = (
                            (bb[:, :, 1:] - bb[:, :, :-1]).square().mean()
                            + (bb[:, 1:, :] - bb[:, :-1, :]).square().mean()
                        )
                        loss = loss + recipe.logit_smooth_weight * (f_smooth + b_smooth)
                        if getattr(model, "_last_res_logits", None) is not None:
                            loss = loss + 0.02 * model._last_res_logits.square().mean()
                        if getattr(model, "_last_ccc_logits", None) is not None:
                            # Keep linear F(c)*N + B_cam(c) carrying primary illuminant load
                            ccc_lg = torch.clamp(model._last_ccc_logits.float(), -100, 100)
                            ccc_p = torch.softmax(ccc_lg.flatten(1), dim=1).reshape_as(ccc_lg)
                            cu = (ccc_p * model.u_coord).sum(dim=(-1, -2))
                            cv = (ccc_p * model.v_coord).sum(dim=(-1, -2))
                            cu, cv = ops.from_coord_to_uv(model.input_size, cu, cv)
                            ccc_rgb = ops.uv_to_rgb(torch.stack((cu, cv), dim=1), tensor=True)
                            loss = loss + 0.25 * angular_error_per_sample(ccc_rgb.float(), truth.float()).mean()
                    else:
                        lg = pred.logits.float()
                        dx = lg[:, :, 1:] - lg[:, :, :-1]
                        dy = lg[:, 1:, :] - lg[:, :-1, :]
                        loss = loss + recipe.logit_smooth_weight * (dx.square().mean() + dy.square().mean())
                if virtual_pairs is not None:
                    pair_rgb, pair_truth, m1, m2 = virtual_pairs(batch, pair_rng, light_keys)
                    pair_inputs = prepare_inputs(
                        pair_rgb,
                        m1,
                        m2,
                        config.architecture,
                        patch_consensus=recipe.patch_consensus,
                        frame_quality=recipe.adaptive_prior_head,
                        multiscale_edges=recipe.multiscale_edges,
                        brightness=recipe.wide_brightness,
                    )
                    pair_pred = forward_batch(model, config.architecture, pair_inputs).illuminant
                    paired_loss = angular_error_per_sample(pair_pred, pair_truth).mean()
                    loss = 0.65 * loss + 0.35 * paired_loss
                    end = len(pair_pred) // 2 * 2
                    if end:
                        angles = angular_error_per_sample(pair_pred[:end:2], pair_pred[1:end:2])
                        loss = (
                            loss
                            + recipe.virtual_scene_variance_weight * 0.25 * angles.square().mean()
                        )
                if teacher is not None:
                    if getattr(teacher, "spatial_encoder", None) is not None and recipe.micro_spatial:
                        # Single-stage E2E bias-free structural distillation from final_v13:
                        # spatial Gram + Saliency + Patch-KL + histogram logit KL (no RGB bias leakage).
                        with torch.no_grad():
                            t = tiny_teacher_forward(teacher, clean_inputs)
                            _, t_w, t_fp, t_sal = teacher.spatial_encoder(
                                clean_inputs["image_rgb"], cm1, cm2, return_details=True
                            )
                            t_fp_n = F.normalize(t_fp.float(), dim=-1)
                            t_gram = torch.bmm(t_fp_n, t_fp_n.transpose(1, 2))
                        _, s_w, s_fp, s_sal, _ = model.spatial_encoder(
                            clean_inputs["image_rgb"], cm1, cm2, return_details=True
                        )
                        kl_w = (t_w * (t_w.clamp_min(1e-7).log() - s_w.clamp_min(1e-7).log())).sum(dim=1).mean()
                        s_fp_n = F.normalize(s_fp.float(), dim=-1)
                        s_gram = torch.bmm(s_fp_n, s_fp_n.transpose(1, 2))
                        gram_loss = F.smooth_l1_loss(s_gram, t_gram)
                        sal_loss = F.smooth_l1_loss(s_sal.float(), t_sal.float())
                        spatial_loss = (
                            (spatial_loss if spatial_loss is not None else 0.0)
                            + 1.2 * kl_w
                            + 4.0 * gram_loss
                            + 6.0 * sal_loss
                        )
                        real = torch.where(~batch["virtual"])[0].to(truth.device)
                        if len(real):
                            t_conf = (-angular_error_per_sample(t.illuminant[real], truth[real]) / 4.0).exp().detach()
                            dir_h = angular_error_per_sample(pred.hist_illuminant[real], t.illuminant[real])
                            hm_h = illuminant_heatmap_loss(pred.logits[real], t.illuminant[real])
                            loss = loss + (t_conf * 0.8 * dir_h).mean() + 0.15 * hm_h
                    elif getattr(teacher, "spatial_encoder", None) is not None:
                        t = tiny_teacher_forward(teacher, clean_inputs)
                        error = angular_error_per_sample(t.illuminant, truth)
                        confidence = (-error / 4.0).exp().detach()
                        student_rgb = (
                            pred.hist_illuminant
                            if (recipe.spatial_context and pred.hist_illuminant is not None)
                            else pred.illuminant
                        )
                        direction = angular_error_per_sample(student_rgb, t.illuminant)
                        if recipe.align_native_teacher_direction:
                            aligned = aligned_direction_mask(student_rgb, t.illuminant, truth)
                            direction = torch.where(aligned, direction, 0.0)
                        target = (t.logits.flatten(1) / 1.5).softmax(1)
                        student = (pred.logits.flatten(1) / 1.5).log_softmax(1)
                        kl = torch.nn.functional.kl_div(student, target, reduction="none").sum(1)
                        loss = loss + (confidence * (0.8 * direction + 0.5 * 1.5**2 * kl)).mean()
                    else:
                        real = torch.where(~batch["virtual"])[0].to(truth.device)
                        if len(real):
                            t = native_teacher(
                                teacher, clean_inputs, real, rebuild=recipe.multiscale_edges
                            )
                            # Reliable predictions contribute most. The GT remains
                            # the primary supervisor for both native and virtual views.
                            error = angular_error_per_sample(t.illuminant, truth[real])
                            confidence = (-error / 4.0).exp()
                            student_rgb = (
                                pred.hist_illuminant[real]
                                if (recipe.spatial_context and pred.hist_illuminant is not None)
                                else pred.illuminant[real]
                            )
                            direction = angular_error_per_sample(student_rgb, t.illuminant)
                            if recipe.align_native_teacher_direction:
                                confidence = confidence.detach()
                                aligned = aligned_direction_mask(student_rgb, t.illuminant, truth[real])
                                direction = torch.where(aligned, direction, 0.0)
                            target = (t.logits.flatten(1) / 1.5).softmax(1)
                            student = (pred.logits[real].flatten(1) / 1.5).log_softmax(1)
                            kl = torch.nn.functional.kl_div(student, target, reduction="none").sum(1)
                            loss = loss + (confidence * (0.8 * direction + 0.5 * 1.5**2 * kl)).mean()
                if (
                    spatial_teacher_model is not None
                    and getattr(spatial_teacher_model, "spatial_encoder", None) is not None
                    and recipe.micro_spatial
                ):
                    with torch.no_grad():
                        _, t_w, t_fp, t_sal = spatial_teacher_model.spatial_encoder(
                            clean_inputs["image_rgb"], cm1, cm2, return_details=True
                        )
                        t_fp_n = F.normalize(t_fp.float(), dim=-1)
                        t_gram = torch.bmm(t_fp_n, t_fp_n.transpose(1, 2))
                    _, s_w, s_fp, s_sal, _ = model.spatial_encoder(
                        clean_inputs["image_rgb"], cm1, cm2, return_details=True
                    )
                    kl_w = (t_w * (t_w.clamp_min(1e-7).log() - s_w.clamp_min(1e-7).log())).sum(dim=1).mean()
                    s_fp_n = F.normalize(s_fp.float(), dim=-1)
                    s_gram = torch.bmm(s_fp_n, s_fp_n.transpose(1, 2))
                    gram_loss = F.smooth_l1_loss(s_gram, t_gram)
                    sal_loss = F.smooth_l1_loss(s_sal.float(), t_sal.float())
                    spatial_loss = (
                        (spatial_loss if spatial_loss is not None else 0.0)
                        + 1.2 * kl_w
                        + 4.0 * gram_loss
                        + 6.0 * sal_loss
                    )
                if light_pairs is not None:
                    pair_rgb, labels, m1, m2 = light_pairs.render(batch, config.device)
                    pair_inputs = prepare_inputs(
                        pair_rgb,
                        m1,
                        m2,
                        config.architecture,
                        patch_consensus=recipe.patch_consensus,
                        frame_quality=recipe.adaptive_prior_head,
                        multiscale_edges=recipe.multiscale_edges,
                        brightness=recipe.wide_brightness,
                    )
                    pair_pred = forward_batch(model, config.architecture, pair_inputs).illuminant
                    loss = light_pair_loss(
                        loss, pair_pred, labels, recipe.light_pair_response_weight,
                        recipe.light_pair_scene_weight,
                    )
                if spatial_loss is not None:
                    loss = loss + spatial_loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if config.architecture == "tinyunet" and recipe.spatial_context:
                hist_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("spatial_encoder.")]
                spat_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("spatial_encoder.")]
                if hist_p:
                    torch.nn.utils.clip_grad_norm_(hist_p, recipe.gradient_clip, error_if_nonfinite=not amp)
                if spat_p:
                    torch.nn.utils.clip_grad_norm_(spat_p, recipe.gradient_clip, error_if_nonfinite=not amp)
            else:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), recipe.gradient_clip, error_if_nonfinite=not amp
                )
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            steps += int(scaler.get_scale() >= scale)
            if mean_teacher is not None:
                mt_step += 1
                decay = min(recipe.mean_teacher_decay, (1.0 + mt_step) / (10.0 + mt_step))
                with torch.no_grad():
                    for tp, sp in zip(mean_teacher.parameters(), model.spatial_encoder.parameters()):
                        tp.lerp_(sp.detach(), 1.0 - decay)
                    for tb, sb in zip(mean_teacher.buffers(), model.spatial_encoder.buffers()):
                        tb.copy_(sb)
            total += loss.detach() * len(truth)
            seen += len(truth)
            virtual += int(batch["virtual"].sum())
        if (seen, len(truth), virtual) != (
            len(train),
            plan["tail_images"],
            round(len(train) * recipe.virtual_probability),
        ):
            raise ValueError("Training did not satisfy the epoch protocol")
        path = raw_path(root, epoch + 1)
        export_state = model.state_dict()
        if mean_teacher is not None:
            export_state = dict(export_state)
            export_state.update(
                {"spatial_encoder." + k: v for k, v in mean_teacher.state_dict().items()}
            )
        atomic_write(
            path,
            lambda stream: torch.save({"model": export_state, **protocol}, stream),
        )
        history.append(
            dict(
                epoch=epoch + 1,
                images=seen,
                virtual_images=virtual,
                steps=steps,
                loss=float(total / seen),
                sha256=digest(path),
            )
        )
        if recipe.shared_donor_fraction:
            history[-1].update(
                shared_donor_images=donor_count,
                shared_donor_virtual_images=donor_virtual,
            )
        if light_pairs is not None:
            history[-1]["light_pairs"] = light_pairs.receipt()
        if "high_cct_reference" in views.plan:
            receipt = views.receipt()
            if receipt["relight_requests"] != receipt["planned_relight_requests"]:
                raise ValueError("High-CCT epoch has incomplete relighting coverage")
            record = receipt["high_cct_reference"]
            record.update(
                high_virtual_requests=high_virtual,
                high_native_requests=record["high_requests"] - high_virtual,
            )
            history[-1]["primary_views"] = receipt
        state = dict(
            history=history,
            plan_sha256=binding,
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
            cpu_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(config.device),
            **protocol,
        )
        if mean_teacher is not None:
            state.update(student_model=model.state_dict(), mean_teacher_step=mt_step)
        atomic_write(resume, lambda stream: torch.save(state, stream))
    if not any(record["steps"] for record in history):
        raise ValueError("No successful optimizer update in this fit")
    atomic_json(root / "training_complete.json", history)
