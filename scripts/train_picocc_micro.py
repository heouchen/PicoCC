"""Reproduce PicoCC-Micro (38,142 deployed params, 28.72M FLOPs / 14.36M MACs,
6/7 vs CCMNet & HybridCC, 7/7 vs CCMNet) from scratch with ZERO external teachers
(fixed seed 42, all_calibrated_modules).

Pipeline per task:
  1. Stage-1A (111K): SpatialLocusMiniCCMNet(width=24) trained from scratch with angular error
     + sharp low-entropy GT heatmap (0.08 * sigma=0.75).
  2. Stage-1B (25.6K): Exact TinyUNet (d2, w=16) with donor/crop/edge/JS stability losses +
     strict REAL-ONLY self-anchoring from Stage-1A + native anchor+EMA selection.
  3. Stage-2 Teacher T (253K): Frozen Stage-1B + standard SpatialContextEncoder (lr=4e-4, bb=0.1).
  4. Stage-2 High-Res Self-Teacher (48.5K, 384x384): Frozen Stage-1B + MicroSpatialEncoder(e3)
     with bias-free structural distillation from T + Mean-Teacher self-ensembling (decay=0.998).
  5. Stage-1B-Compact (15.17K, 10.06M FLOPs @ 32x32): `dw_sep_64_d01=True, hist_half_res=True`
     3-view pure functional clone of Stage-1B (warm-started from 64x64 `dw_sep_64_d01` clone).
  6. Stage-2 <30M Spatial Cloning (18.66M FLOPs @ 144x144, 22,973 params):
     - Member A (live-BN): 1-pass clean-train backbone BN recalib + 20ep gentle live-BN L2-SP=0.05 clone.
     - Member B (frozen-BN): 1-pass clean-train ALL-spatial BN recalib + 20ep frozen-BN L2-SP=0.05 clone.
     - Final PicoCC-Micro: canonical equal-weight 50/50 Model Soup of Member A & Member B (28.72M FLOPs).

Usage:
  PYTHONPATH=. python scripts/train_picocc_micro.py --tasks cube_plus nus8 gehler_shi --out-root runs/repro
"""

import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from colornet import ops
from colornet.artifacts import atomic_json, atomic_write, digest, read_json
from colornet.config import Config
from colornet.data.baseline import BaselineData
from colornet.data.execution import EpochOrder, cuda_batch, loader
from colornet.data.tcc import TCCFrames
from colornet.evaluation import add_tcc, evaluate, select
from colornet.histograms import random_crop_batch
from colornet.models import build_model
from colornet.models.prediction import forward_batch
from colornet.models.tiny_compression import compress_duplicate_edge, compressed_inputs
from colornet.training.averaging import EpochEMA
from colornet.training.batches import prepare_inputs
from colornet.training.device import configure_cuda, seed42
from colornet.training.fit import raw_path
from colornet.training.losses import angular_error_per_sample, illuminant_heatmap_loss
from colornet.training.primary_views import PrimaryViews
from colornet.training.sampling import stream_seed
from colornet.training.schedule import epoch_lr
from colornet.training.stage2 import donor_crop_sources, donor_positions
from picocc.anchor import SpatialLocusMiniCCMNet

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"
SHORT = {"cube_plus": "cube", "nus8": "nus8", "gehler_shi": "gehler_shi"}
SPATIAL_SIZE = 144
L2_SP_LAMBDA = 0.05


def run_colornet(cfg_path: Path, out_dir: Path, label: str) -> dict:
    if not (out_dir / "result.json").exists():
        print(f"=== Running {label} ===", flush=True)
        subprocess.run(
            [sys.executable, "-m", "colornet", "run", "--config", str(cfg_path), "--output", str(out_dir)],
            check=True,
            cwd=str(REPO_ROOT),
        )
    return read_json(out_dir / "result.json")


def write_teacher_manifest(cfg_path: Path, run_dir: Path, manifest_path: Path) -> Path:
    cfg = Config.load(cfg_path)
    sel = read_json(run_dir / "selection.json")
    ckpt = run_dir / "selected.pth"
    atomic_json(
        manifest_path,
        {
            "task": cfg.task,
            "architecture": "tinyunet",
            "source_selected_epoch": int(sel["epoch"]),
            "training_protocol": "all_calibrated_modules",
            "physical_endpoints": bool(cfg.recipe.physical_endpoints),
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_sha256": digest(ckpt),
            "model_kwargs": cfg.model_kwargs,
        },
    )
    return manifest_path


def _hist_clone_loss(student_pred, teacher_pred, T: float = 1.5) -> torch.Tensor:
    t_prob = (teacher_pred.logits.flatten(1) / T).softmax(1)
    t_lg = teacher_pred.logits - teacher_pred.logits.mean(dim=(1, 2), keepdim=True)
    s_lg = student_pred.logits - student_pred.logits.mean(dim=(1, 2), keepdim=True)
    kl = F.kl_div((student_pred.logits.flatten(1) / T).log_softmax(1), t_prob, reduction="none").sum(1).mean()
    mse = F.mse_loss(s_lg, t_lg)
    ang = angular_error_per_sample(student_pred.illuminant.float(), teacher_pred.illuminant.float()).mean()
    return 1.0 * ang + 1.0 * (T**2) * kl + 0.25 * mse


def _spatial_clone_loss(s_out, t_out) -> torch.Tensor:
    s_uv, s_w, s_fp, s_sal, s_var = s_out
    t_uv, t_w, t_fp, t_sal, t_var = t_out
    s_rgb = ops.uv_to_rgb(s_uv.float(), tensor=True)
    t_rgb = ops.uv_to_rgb(t_uv.float(), tensor=True)
    ang = angular_error_per_sample(s_rgb, t_rgb).mean()
    var_loss = F.l1_loss(s_var.float().clamp_min(1e-6).log(), t_var.float().clamp_min(1e-6).log())
    w_kl = F.kl_div(s_w.float().clamp_min(1e-8).log(), t_w.float().clamp_min(1e-8), reduction="none").sum(1).mean()
    fp_loss = F.smooth_l1_loss(s_fp.float(), t_fp.float())
    sal_loss = F.l1_loss(s_sal.float(), t_sal.float())
    return 1.0 * ang + 0.5 * var_loss + 0.5 * w_kl + 1.0 * fp_loss + 1.0 * sal_loss


def _uncompress_hist_sd(sd_compressed: dict) -> dict:
    out = {}
    key = "encoder.encoders.0.0.double_conv_1.conv.weight"
    for k, v in sd_compressed.items():
        if k == key:
            w = v.clone()
            out[k] = torch.cat([w[:, :1], 0.5 * w[:, 1:2], 0.5 * w[:, 1:2], w[:, 2:]], dim=1)
        else:
            out[k] = v.clone()
    return out


def train_stage1a(task: str, out_root: Path) -> Path:
    short = SHORT[task]
    pth = out_root / f"stage1a_{task}" / "anchor_w24_sharp.pth"
    if pth.exists():
        return pth
    pth.parent.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(CONFIGS / "base" / f"ccmnet_{short}_phys_all.json")
    configure_cuda(cfg.device)
    data = BaselineData(cfg)
    seed42()
    model = SpatialLocusMiniCCMNet(width=24, device=cfg.device).to(cfg.device)
    recipe = cfg.recipe
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    epoch_ema = EpochEMA(model, half_life_epochs=recipe.ema_half_life, start_epoch=recipe.ema_start)
    train_ds = data.dataset("train")
    order = EpochOrder(data.store, cfg.task, recipe.virtual_probability)
    batches = loader(train_ds, cfg.batch_size, sampler=order, workers=cfg.workers)
    views = PrimaryViews(
        data.store, cfg.task, train_ds.metadata, "primary_crop_relight", recipe.crop_min_scale,
        relighting_rule=recipe.relighting_rule, calibrations=data.calibrations, physical_endpoints=True,
    )
    print(f"=== Stage-1A SpatialLocusMiniCCMNet(w=24) / {task} ===", flush=True)
    for epoch in range(cfg.epochs):
        order.epoch = epoch
        views.begin_epoch(epoch)
        lr = epoch_lr(recipe.learning_rate, recipe.minimum_lr, epoch, cfg.epochs, recipe.warmup_epochs)
        for g in optimizer.param_groups:
            g["lr"] = lr
        model.train()
        for batch in batches:
            inputs, truth, cm1, cm2 = cuda_batch(
                batch, "ccmnet", data.nus, cfg.device, primary_view=views, physical_endpoints=True
            )
            optimizer.zero_grad(set_to_none=True)
            rgb, _, _, _, lg = model(inputs["histogram"], inputs["model_histogram"], cm1, cm2)
            loss = angular_error_per_sample(rgb.float(), truth.float()).mean()
            loss = loss + 0.08 * illuminant_heatmap_loss(lg, truth, sigma=0.75)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip)
            optimizer.step()
        epoch_ema.update(model, epoch + 1)
    torch.save({"model": {k: v.cpu() for k, v in epoch_ema.model.state_dict().items()}}, pth)
    return pth


def train_stage1b(task: str, anchor_pth: Path, out_root: Path) -> Path:
    short = SHORT[task]
    out_dir = out_root / f"stage1b_{task}"
    if (out_dir / "result.json").exists() and (out_dir / "selected.pth").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = Config.load(CONFIGS / "base" / f"tiny_{short}_d2_win_v4_notchr.json")
    plan = cfg.plan()
    atomic_json(out_dir / "plan.json", plan)
    protocol = {k: v for k, v in plan.items() if k.startswith("augmentation_")}
    configure_cuda(cfg.device)
    data = BaselineData(cfg)

    anchor_net = SpatialLocusMiniCCMNet(width=24, device=cfg.device).to(cfg.device)
    anchor_net.load_state_dict(torch.load(anchor_pth, map_location=cfg.device, weights_only=True)["model"])
    anchor_net.eval().requires_grad_(False)

    seed42()
    model = build_model("tinyunet", device=cfg.device, **cfg.model_kwargs)
    model.load_state_dict(torch.load(cfg.initial, map_location=cfg.device, weights_only=True)["model"])
    recipe = cfg.recipe
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    train_ds = data.dataset("train")
    train_ds.scene_pairs = True
    order = EpochOrder(data.store, cfg.task, recipe.virtual_probability)
    batches = loader(train_ds, cfg.batch_size, sampler=order, workers=cfg.workers)
    views = PrimaryViews(
        data.store, cfg.task, train_ds.metadata, "primary_relight", recipe.crop_min_scale,
        relighting_rule=recipe.relighting_rule,
        high_cct_reference_fraction=recipe.high_cct_reference_fraction,
        high_cct_gain_exponent=recipe.high_cct_gain_exponent,
        calibrations=data.calibrations, physical_endpoints=recipe.physical_endpoints,
    )
    print(f"=== Stage-1B TinyUNet (25.6K, REAL-ONLY self-anchor) / {task} ===", flush=True)
    completed = []
    for epoch in range(cfg.epochs):
        order.epoch = epoch
        views.begin_epoch(epoch)
        crop_rng = random.Random(stream_seed(cfg.task, epoch, "consistency_crop"))
        donor_rng = np.random.default_rng(stream_seed(cfg.task, epoch, "shared_donor_crop"))
        donor_count = seen = 0
        lr = epoch_lr(recipe.learning_rate, recipe.minimum_lr, epoch, recipe.schedule_epochs, recipe.warmup_epochs)
        for g in optimizer.param_groups:
            g["lr"] = lr
        model.train()
        for batch in batches:
            inputs, truth, cm1, cm2 = cuda_batch(
                batch, "tinyunet", data.nus, cfg.device, primary_view=views,
                physical_endpoints=recipe.physical_endpoints, brightness=recipe.wide_brightness,
            )
            optimizer.zero_grad(set_to_none=True)
            pred = forward_batch(model, "tinyunet", inputs)
            loss = angular_error_per_sample(pred.illuminant.float(), truth.float()).mean()
            loss = loss + recipe.heatmap_weight * illuminant_heatmap_loss(pred.logits, truth)

            target_count = round((seen + len(truth)) * recipe.shared_donor_fraction)
            selected = min(len(truth), target_count - donor_count)
            anchors, donors = donor_positions(len(truth), selected, donor_rng)
            crop_source = donor_crop_sources(
                inputs["image_rgb"], truth, batch, views, anchors, donors, recipe.physical_endpoints
            )
            donor_count += len(anchors)
            crop = random_crop_batch(crop_source, recipe.crop_min_scale, crop_rng)
            crop_inputs = prepare_inputs(crop, cm1, cm2, "tinyunet", brightness=recipe.wide_brightness)
            second = forward_batch(model, "tinyunet", crop_inputs)
            crop_loss = angular_error_per_sample(second.illuminant.float(), truth.float()).mean()
            crop_loss = crop_loss + recipe.heatmap_weight * illuminant_heatmap_loss(second.logits, truth)
            angles = angular_error_per_sample(second.illuminant.float(), pred.illuminant.detach().float())
            loss = loss.lerp(crop_loss, 0.25) + recipe.crop_consistency_weight * (0.25 * angles.square()).mean()

            p1, p2 = pred.probabilities.detach(), second.probabilities
            mid = (0.5 * (p1 + p2)).clamp_min(1e-9)
            js = 0.5 * (
                (p1 * (p1.clamp_min(1e-9).log() - mid.log())).sum(dim=(1, 2))
                + (p2 * (p2.clamp_min(1e-9).log() - mid.log())).sum(dim=(1, 2))
            ).mean()
            loss = loss + recipe.heatmap_consistency_weight * js

            f, g = inputs["model_histogram"], crop_inputs["model_histogram"]
            h, j = inputs["histogram"], crop_inputs["histogram"]
            altered = {
                **inputs,
                "histogram": torch.cat((h[:, :1], j[:, 1:4], h[:, 4:]), dim=1),
                "model_histogram": torch.cat((f[:, :, :1], g[:, :, 1:4], f[:, :, 4:]), dim=2),
            }
            resp = forward_batch(model, "tinyunet", altered).illuminant
            delta = angular_error_per_sample(resp.float(), pred.illuminant.float())
            loss = loss + recipe.edge_consistency_weight * 0.25 * delta.square().mean()

            real = torch.where(~batch["virtual"])[0].to(cfg.device)
            if len(real):
                with torch.no_grad():
                    a_in = prepare_inputs(inputs["image_rgb"][real], cm1[real], cm2[real], "ccmnet")
                    a_rgb, _, _, _, a_lg = anchor_net(a_in["histogram"], a_in["model_histogram"], cm1[real], cm2[real])
                    conf = (-angular_error_per_sample(a_rgb.float(), truth[real].float()) / 4.0).exp().detach()
                    target = (a_lg.flatten(1) / 1.5).softmax(1)
                direction = angular_error_per_sample(pred.illuminant[real].float(), a_rgb.float())
                student = (pred.logits[real].flatten(1) / 1.5).log_softmax(1)
                kl = F.kl_div(student, target, reduction="none").sum(1)
                loss = loss + (conf * (0.8 * direction + 0.5 * (1.5**2) * kl)).mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip)
            optimizer.step()
            seen += len(truth)

        rp = raw_path(out_dir, epoch + 1)
        atomic_write(rp, lambda s: torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch + 1, "architecture": "tinyunet", **protocol}, s))
        completed.append({"epoch": epoch + 1, "sha256": digest(rp)})

    atomic_json(out_dir / "training_complete.json", completed)
    select(cfg, data, out_dir, plan)
    res = evaluate(cfg, data, out_dir)
    if task == "cube_plus" and cfg.tcc_root:
        add_tcc(cfg, out_dir, TCCFrames(cfg.tcc_root, cfg.architecture, cfg.tcc_review_manifest), res)
    return out_dir


def train_compact_hist(
    task: str, s1_dir: Path, out_dir: Path, *, half_res: bool, warm_start_dir: Path | None, epochs: int, lr: float, ema_start: int
) -> Path:
    short = SHORT[task]
    if (out_dir / "result.json").exists() and (out_dir / "selected.pth").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    base = json.loads((CONFIGS / "base" / f"tiny_{short}_d2_win_v4_notchr.json").read_text())
    cfg_dict = copy.deepcopy(base)
    cfg_dict["initial_directory"] = str((CONFIGS / "initial").resolve())
    cfg_dict["epochs"] = epochs
    cfg_dict["recipe"]["schedule_epochs"] = epochs
    cfg_dict["recipe"]["warmup_epochs"] = 2
    cfg_dict["recipe"]["learning_rate"] = lr
    cfg_dict["recipe"]["ema_start"] = ema_start
    cfg_dict["recipe"]["dw_sep_64_d01"] = True
    cfg_dict["recipe"]["hist_half_res"] = half_res
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    cfg = Config.load(cfg_path)
    plan = cfg.plan()
    atomic_json(out_dir / "plan.json", plan)
    protocol = {k: v for k, v in plan.items() if k.startswith("augmentation_")}
    configure_cuda(cfg.device)
    device = cfg.device
    data = BaselineData(cfg)

    t_cfg = Config.load(CONFIGS / "base" / f"tiny_{short}_d2_win_v4_notchr.json")
    t_sd = torch.load(s1_dir / "selected.pth", map_location=device, weights_only=True)["model"]
    teacher = compress_duplicate_edge(build_model("tinyunet", device=device, **t_cfg.model_kwargs))
    teacher.load_state_dict(t_sd)
    teacher.eval().requires_grad_(False)

    seed42()
    model = build_model("tinyunet", device=device, **cfg.model_kwargs)
    if warm_start_dir is not None:
        ws_sd = torch.load(warm_start_dir / "selected.pth", map_location=device, weights_only=True)["model"]
        model.load_state_dict(_uncompress_hist_sd(ws_sd), strict=True)
    else:
        model.load_state_dict(torch.load(cfg.initial, map_location=device, weights_only=True)["model"], strict=True)

    recipe = cfg.recipe
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    train_ds = data.dataset("train")
    train_ds.scene_pairs = True
    order = EpochOrder(data.store, cfg.task, recipe.virtual_probability)
    batches = loader(train_ds, cfg.batch_size, sampler=order, workers=cfg.workers)
    views = PrimaryViews(
        data.store, cfg.task, train_ds.metadata, "primary_relight", recipe.crop_min_scale,
        relighting_rule=recipe.relighting_rule,
        high_cct_reference_fraction=recipe.high_cct_reference_fraction,
        high_cct_gain_exponent=recipe.high_cct_gain_exponent,
        calibrations=data.calibrations, physical_endpoints=recipe.physical_endpoints,
    )
    label = "32x32 (10.06M)" if half_res else "64x64 (40.24M)"
    print(f"=== Stage-1B-Compact {label} 3-view pure clone / {task} ===", flush=True)
    completed = []
    for epoch in range(cfg.epochs):
        order.epoch = epoch
        views.begin_epoch(epoch)
        crop_rng = random.Random(stream_seed(cfg.task, epoch, "consistency_crop"))
        donor_rng = np.random.default_rng(stream_seed(cfg.task, epoch, "shared_donor_crop"))
        donor_count = seen = 0
        cur_lr = epoch_lr(recipe.learning_rate, recipe.minimum_lr, epoch, recipe.schedule_epochs, recipe.warmup_epochs)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr
        model.train()
        for batch in batches:
            inputs, truth, cm1, cm2 = cuda_batch(
                batch, "tinyunet", data.nus, device, primary_view=views,
                physical_endpoints=recipe.physical_endpoints, brightness=recipe.wide_brightness,
            )
            optimizer.zero_grad(set_to_none=True)
            s_main = forward_batch(model, "tinyunet", inputs)
            with torch.no_grad():
                t_main = forward_batch(teacher, "tinyunet", compressed_inputs(inputs, verify_duplicate=False))

            target_count = round((seen + len(truth)) * recipe.shared_donor_fraction)
            selected = min(len(truth), target_count - donor_count)
            anchors, donors = donor_positions(len(truth), selected, donor_rng)
            crop_source = donor_crop_sources(
                inputs["image_rgb"], truth, batch, views, anchors, donors, recipe.physical_endpoints
            )
            donor_count += len(anchors)
            crop = random_crop_batch(crop_source, recipe.crop_min_scale, crop_rng)
            crop_inputs = prepare_inputs(crop, cm1, cm2, "tinyunet", brightness=recipe.wide_brightness)
            s_crop = forward_batch(model, "tinyunet", crop_inputs)
            with torch.no_grad():
                t_crop = forward_batch(teacher, "tinyunet", compressed_inputs(crop_inputs, verify_duplicate=False))

            f, g = inputs["model_histogram"], crop_inputs["model_histogram"]
            h, j = inputs["histogram"], crop_inputs["histogram"]
            altered = {
                **inputs,
                "histogram": torch.cat((h[:, :1], j[:, 1:4], h[:, 4:]), dim=1),
                "model_histogram": torch.cat((f[:, :, :1], g[:, :, 1:4], f[:, :, 4:]), dim=2),
            }
            s_edge = forward_batch(model, "tinyunet", altered)
            with torch.no_grad():
                t_edge = forward_batch(teacher, "tinyunet", compressed_inputs(altered, verify_duplicate=False))

            loss = (
                1.0 * _hist_clone_loss(s_main, t_main)
                + 0.6 * _hist_clone_loss(s_crop, t_crop)
                + 0.4 * _hist_clone_loss(s_edge, t_edge)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip)
            optimizer.step()
            seen += len(truth)

        rp = raw_path(out_dir, epoch + 1)
        atomic_write(rp, lambda s: torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch + 1, "architecture": "tinyunet", **protocol}, s))
        completed.append({"epoch": epoch + 1, "sha256": digest(rp)})

    atomic_json(out_dir / "training_complete.json", completed)
    select(cfg, data, out_dir, plan)
    evaluate(cfg, data, out_dir)
    return out_dir


def train_spatial_144(
    task: str, h32_dir: Path, v9_cfg_path: Path, v9_dir: Path, out_dir: Path, *, freeze_bn: bool
) -> Path:
    if (out_dir / "result.json").exists() and (out_dir / "selected.pth").exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = json.loads((CONFIGS / f"picocc_micro_{task}.json").read_text())
    cfg_dict["initial_directory"] = str((CONFIGS / "initial").resolve())
    cfg_dict["initialize_from_run"] = str(h32_dir.resolve())
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    cfg = Config.load(cfg_path)
    plan = cfg.plan()
    atomic_json(out_dir / "plan.json", plan)
    protocol = {k: v for k, v in plan.items() if k.startswith("augmentation_")}
    configure_cuda(cfg.device)
    device = cfg.device
    data = BaselineData(cfg)

    v9_cfg = Config.load(v9_cfg_path)
    v9_sd = torch.load(v9_dir / "selected.pth", map_location=device, weights_only=True)["model"]
    t_model = compress_duplicate_edge(build_model("tinyunet", device=device, **v9_cfg.model_kwargs))
    t_model.load_state_dict(v9_sd, strict=True)
    t_spatial = t_model.spatial_encoder.eval().requires_grad_(False)

    seed42()
    model = build_model("tinyunet", device=device, **cfg.model_kwargs)
    s1_sd = torch.load(h32_dir / "selected.pth", map_location=device, weights_only=True)["model"]
    init_sd = _uncompress_hist_sd(s1_sd)
    for k, v in v9_sd.items():
        if k.startswith("spatial_encoder.") or k.startswith("fusion."):
            init_sd[k] = v.clone()
    model.load_state_dict(init_sd, strict=True)

    # Step 1: 1-pass deterministic zero-gradient BN recalibration on clean source train set
    tr_ld_clean = DataLoader(data.dataset("train"), batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.workers)
    model.eval()
    recalib_root = model.spatial_encoder if freeze_bn else model.spatial_encoder.backbone
    saved_momenta = {}
    for name, mod in recalib_root.named_modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            saved_momenta[name] = mod.momentum
            mod.reset_running_stats()
            mod.momentum = None
            mod.train()
    with torch.no_grad():
        for batch in tr_ld_clean:
            model.spatial_encoder(
                batch["image_rgb"].to(device, non_blocking=True),
                batch["cm1"].to(device, non_blocking=True),
                batch["cm2"].to(device, non_blocking=True),
            )
    for name, mod in recalib_root.named_modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.momentum = saved_momenta[name]
    model.eval()

    trainable_prefixes = ("spatial_encoder.backbone.", "spatial_encoder.ms_ctx.", "spatial_encoder.sal.")
    anchor_pairs = []
    for name, p in model.named_parameters():
        is_tr = name.startswith(trainable_prefixes)
        p.requires_grad_(is_tr)
        if is_tr and name.startswith("spatial_encoder.backbone."):
            anchor_pairs.append((p, p.detach().clone()))

    recipe = cfg.recipe
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=recipe.learning_rate, weight_decay=0.0
    )
    train_ds = data.dataset("train")
    train_ds.scene_pairs = True
    order = EpochOrder(data.store, cfg.task, recipe.virtual_probability)
    batches = loader(train_ds, cfg.batch_size, sampler=order, workers=cfg.workers)
    views = PrimaryViews(
        data.store, cfg.task, train_ds.metadata, "primary_relight", recipe.crop_min_scale,
        relighting_rule=recipe.relighting_rule,
        high_cct_reference_fraction=recipe.high_cct_reference_fraction,
        high_cct_gain_exponent=recipe.high_cct_gain_exponent,
        calibrations=data.calibrations, physical_endpoints=recipe.physical_endpoints,
    )
    mode = "frozen-BN (all-BN recalib)" if freeze_bn else "live-BN"
    print(f"=== Stage-2 Spatial @ {SPATIAL_SIZE}x{SPATIAL_SIZE} ({mode}, L2-SP={L2_SP_LAMBDA}) / {task} ===", flush=True)
    completed = []
    for epoch in range(cfg.epochs):
        order.epoch = epoch
        views.begin_epoch(epoch)
        crop_rng = random.Random(stream_seed(cfg.task, epoch, "consistency_crop"))
        donor_rng = np.random.default_rng(stream_seed(cfg.task, epoch, "shared_donor_crop"))
        donor_count = seen = 0
        lr = epoch_lr(recipe.learning_rate, recipe.minimum_lr, epoch, recipe.schedule_epochs, recipe.warmup_epochs)
        for g in optimizer.param_groups:
            g["lr"] = lr
        model.eval()
        if not freeze_bn:
            model.spatial_encoder.backbone.train()
            model.spatial_encoder.ms_ctx.train()
            model.spatial_encoder.sal.train()
        for batch in batches:
            inputs, truth, cm1, cm2 = cuda_batch(
                batch, "tinyunet", data.nus, device, primary_view=views,
                physical_endpoints=recipe.physical_endpoints, brightness=recipe.wide_brightness,
            )
            optimizer.zero_grad(set_to_none=True)
            img = inputs["image_rgb"]
            target_count = round((seen + len(truth)) * recipe.shared_donor_fraction)
            selected = min(len(truth), target_count - donor_count)
            anchors, donors = donor_positions(len(truth), selected, donor_rng)
            crop_source = donor_crop_sources(
                img, truth, batch, views, anchors, donors, recipe.physical_endpoints
            )
            donor_count += len(anchors)
            crop = random_crop_batch(crop_source, recipe.crop_min_scale, crop_rng)

            s_main = model.spatial_encoder(img, cm1, cm2, return_details=True)
            s_crop = model.spatial_encoder(crop, cm1, cm2, return_details=True)
            with torch.no_grad():
                t_main = t_spatial(img, cm1, cm2, return_details=True)
                t_crop = t_spatial(crop, cm1, cm2, return_details=True)

            l2_sp = sum((p - p0).square().sum() for p, p0 in anchor_pairs)
            loss = (
                1.0 * _spatial_clone_loss(s_main, t_main)
                + 0.6 * _spatial_clone_loss(s_crop, t_crop)
                + L2_SP_LAMBDA * l2_sp
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], recipe.gradient_clip
            )
            optimizer.step()
            seen += len(truth)

        rp = raw_path(out_dir, epoch + 1)
        atomic_write(rp, lambda s: torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch + 1, "architecture": "tinyunet", **protocol}, s))
        completed.append({"epoch": epoch + 1, "sha256": digest(rp)})

    atomic_json(out_dir / "training_complete.json", completed)
    select(cfg, data, out_dir, plan)
    evaluate(cfg, data, out_dir)
    return out_dir


def export_soup(task: str, live_dir: Path, frozen_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict = json.loads((CONFIGS / f"picocc_micro_{task}.json").read_text())
    cfg_dict["initial_directory"] = str((CONFIGS / "initial").resolve())
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")
    cfg = Config.load(cfg_path)
    atomic_json(out_dir / "plan.json", cfg.plan())

    sd_a = torch.load(live_dir / "selected.pth", map_location="cpu", weights_only=True)
    sd_b = torch.load(frozen_dir / "selected.pth", map_location="cpu", weights_only=True)
    sel_b = read_json(frozen_dir / "selection.json")
    soup_m = {}
    for k, vb in sd_b["model"].items():
        if k.startswith("spatial_encoder.") and vb.is_floating_point():
            soup_m[k] = (0.5 * vb.float() + 0.5 * sd_a["model"][k].float()).to(vb.dtype)
        else:
            soup_m[k] = vb.clone()

    merged = dict(sd_b)
    merged["model"] = soup_m
    sel_pth = out_dir / "selected.pth"
    atomic_write(sel_pth, lambda s: torch.save(merged, s))
    sel = copy.deepcopy(sel_b)
    sel["checkpoint_sha256"] = digest(sel_pth)
    sel["model_soup"] = {"members": [str(live_dir), str(frozen_dir)], "weights": [0.5, 0.5]}
    atomic_json(out_dir / "selection.json", sel)

    data = BaselineData(cfg)
    res = evaluate(cfg, data, out_dir)
    if task == "cube_plus" and cfg.tcc_root:
        add_tcc(cfg, out_dir, TCCFrames(cfg.tcc_root, cfg.architecture, cfg.tcc_review_manifest), res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["cube_plus", "nus8", "gehler_shi"])
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "runs/picocc_micro_repro")
    args = ap.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    for task in args.tasks:
        short = SHORT[task]
        anchor_pth = train_stage1a(task, args.out_root)
        s1_dir = train_stage1b(task, anchor_pth, args.out_root)

        # Stage-2 Self Spatial Teacher (253K, zero external teacher)
        cfg_t = json.loads((CONFIGS / "base" / f"tiny_{short}_d2_final_v13.json").read_text())
        cfg_t["initialize_from_run"] = str(s1_dir.resolve())
        cfg_t["teacher_manifest"] = None
        cfg_t["initial_directory"] = str((CONFIGS / "initial").resolve())
        p_t = args.out_root / f"cfg_teacher_{task}.json"
        p_t.write_text(json.dumps(cfg_t, indent=2) + "\n", encoding="utf-8")
        out_t = args.out_root / f"teacher_{task}"
        run_colornet(p_t, out_t, f"Stage-2 Self Spatial Teacher / {task}")
        man_t = write_teacher_manifest(p_t, out_t, args.out_root / f"manifest_teacher_{task}.json")

        # Stage-2 High-Res Micro Spatial Teacher (48.5K, 384x384, Mean-Teacher)
        cfg_hr = json.loads((CONFIGS / f"picocc_micro_{task}.json").read_text())
        cfg_hr["epochs"] = 50
        cfg_hr["recipe"]["schedule_epochs"] = 50
        cfg_hr["recipe"]["warmup_epochs"] = 3
        cfg_hr["recipe"]["learning_rate"] = 0.0006
        cfg_hr["recipe"]["ema_start"] = 15
        cfg_hr["recipe"]["dw_sep_64_d01"] = False
        cfg_hr["recipe"]["hist_half_res"] = False
        cfg_hr["recipe"]["micro_spatial_backbone_size"] = 384
        cfg_hr["initialize_from_run"] = str(s1_dir.resolve())
        cfg_hr["teacher_manifest"] = str(man_t.resolve())
        cfg_hr["initial_directory"] = str((CONFIGS / "initial").resolve())
        p_hr = args.out_root / f"cfg_micro_384_{task}.json"
        p_hr.write_text(json.dumps(cfg_hr, indent=2) + "\n", encoding="utf-8")
        out_hr = args.out_root / f"micro_384_{task}"
        run_colornet(p_hr, out_hr, f"Stage-2 High-Res Micro Teacher (48.5K @ 384x384) / {task}")

        # Stage-1B-Compact: 64x64 dw_sep_64_d01 warm-start -> 32x32 hist_half_res (10.06M FLOPs)
        h64_dir = train_compact_hist(
            task, s1_dir, args.out_root / f"hist_dw64d01_64_{task}",
            half_res=False, warm_start_dir=None, epochs=120, lr=0.002, ema_start=40,
        )
        h32_dir = train_compact_hist(
            task, s1_dir, args.out_root / f"hist_dw64d01_32_{task}",
            half_res=True, warm_start_dir=h64_dir, epochs=50, lr=0.001, ema_start=20,
        )

        # Stage-2 <30M Spatial Cloning @ 144x144 (live-BN + frozen-BN) -> 50/50 Model Soup
        live_dir = train_spatial_144(
            task, h32_dir, p_hr, out_hr, args.out_root / f"spatial_144_live_{task}", freeze_bn=False
        )
        frozen_dir = train_spatial_144(
            task, h32_dir, p_hr, out_hr, args.out_root / f"spatial_144_frozen_{task}", freeze_bn=True
        )
        res = export_soup(task, live_dir, frozen_dir, args.out_root / f"picocc_micro_{task}")
        print(f"=== Finished PicoCC-Micro (38.1K, 28.72M FLOPs) / {task}: mean={res['metrics']['mean']:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
