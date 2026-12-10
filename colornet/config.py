"""Resolved baseline inputs and experiment identity, without initializing CUDA."""

from dataclasses import asdict, dataclass
from pathlib import Path
import math

from colornet.artifacts import digest, read_json
from colornet.augmentation.calibration_pool import (
    CALIBRATION_SCOPE,
    all_module_calibrations,
)
from colornet.augmentation.cross_camera import AUGMENTATION_CONTRACT, PHYSICAL_CONTRACT
from colornet.augmentation.endpoints import physical_calibration
from colornet.data.protocols import SUPPORTED_TASKS, validate_task
from colornet.data import tcc_profile
from colornet.models import MODEL_ARCHITECTURES


@dataclass(frozen=True)
class Recipe:
    schedule_epochs: int
    warmup_epochs: int
    learning_rate: float
    minimum_lr: float
    backbone_lr_scale: float
    weight_decay: float
    gradient_clip: float
    virtual_probability: float
    crop_min_scale: float
    ema_half_life: float
    ema_start: int
    crop_consistency_weight: float = 0.0
    heatmap_weight: float = 0.0
    physical_endpoints: bool = False
    clean_view_teacher: bool = False
    edge_locus: bool = False
    calibration_extrapolation: bool = False
    patch_consensus: bool = False
    adaptive_prior_head: bool = False
    multiscale_edges: bool = False
    edge_consistency_weight: float = 0.0
    virtual_scene_variance_weight: float = 0.0
    group_native_lights: bool = False
    same_light_scene_pairs: bool = False
    paired_angular_variance: bool = False
    daylight_centered: bool = False
    pure_camera_probability: float = 0.0
    source_stability_weight: float = 0.0
    wide_brightness: bool = False
    source_illuminant_prior: bool = False
    quantized_exposure_pairs: bool = False
    locus_shrink: float = 0.0
    histogram_smoothing: float = 0.0
    shared_donor_fraction: float = 0.0
    capture_black_level: float = 0.0
    high_cct_reference_fraction: float = 0.0
    high_cct_gain_exponent: float = 0.5
    deploy_cold_extension: float = 0.0
    deploy_tint_shrink: float = 0.0
    light_pair_response_weight: float | None = None
    deploy_warm_tint_damping: bool = False
    light_pair_scene_weight: float | None = None
    deploy_edge_confidence: bool = False
    deploy_axis_damping: bool = False
    train_deployed_loss: bool = False
    light_pair_warm_reference: bool = False
    align_native_teacher_direction: bool = False
    ccc_unet: bool = False
    tiny_ccc: bool = False
    net_depth: int = 2
    max_conv_depth: int = 16
    relighting_rule: str = "midpoint"
    heatmap_consistency_weight: float = 0.0
    spatial_context: bool = False
    micro_spatial: bool = False
    micro_spatial_exit_layer: int = 2
    micro_spatial_backbone_size: int = 384
    micro_spatial_pool_before: int = 0
    micro_spatial_b2_exp: int = 72
    micro_spatial_c0: int = 16
    micro_spatial_b3_exp: int = 88
    micro_spatial_ctx_size: int = 24
    decoder_pw_skip: bool = False
    dw_sep_64: bool = False
    dw_sep_64_d01: bool = False
    dw_sep_64_dec0: bool = False
    dw_sep_64_d0e1: bool = False
    dw_sep_all: bool = False
    dw_sep_ultra: bool = False
    dw_sep_3x3: bool = False
    hist_half_res: bool = False
    learnable_fusion: bool = False
    subpixel_daylight: bool = False
    heatmap_sigma: float = 1.0
    heatmap_var_weight: float = 0.0
    spatial_patch_consensus_weight: float = 0.0
    equivariance_weight: float = 0.0
    logit_smooth_weight: float = 0.0
    hist_linearity_weight: float = 0.0
    heatmap_emd_weight: float = 0.0
    gt_emd_weight: float = 0.0
    spatial_teacher_dir_weight: float = 0.0
    mean_teacher_decay: float = 0.0

    def __post_init__(self):
        if (
            type(self.mean_teacher_decay) not in (int, float)
            or not math.isfinite(self.mean_teacher_decay)
            or not 0.0 <= self.mean_teacher_decay < 1.0
        ):
            raise ValueError("mean_teacher_decay must lie in [0, 1)")
        if (
            type(self.spatial_teacher_dir_weight) not in (int, float)
            or not math.isfinite(self.spatial_teacher_dir_weight)
            or self.spatial_teacher_dir_weight < 0
        ):
            raise ValueError("spatial_teacher_dir_weight must be finite and nonnegative")
        if (
            type(self.heatmap_emd_weight) not in (int, float)
            or not math.isfinite(self.heatmap_emd_weight)
            or self.heatmap_emd_weight < 0
        ):
            raise ValueError("heatmap_emd_weight must be finite and nonnegative")
        if (
            type(self.gt_emd_weight) not in (int, float)
            or not math.isfinite(self.gt_emd_weight)
            or self.gt_emd_weight < 0
        ):
            raise ValueError("gt_emd_weight must be finite and nonnegative")
        if (
            type(self.hist_linearity_weight) not in (int, float)
            or not math.isfinite(self.hist_linearity_weight)
            or self.hist_linearity_weight < 0
        ):
            raise ValueError("hist_linearity_weight must be finite and nonnegative")
        if (
            type(self.logit_smooth_weight) not in (int, float)
            or not math.isfinite(self.logit_smooth_weight)
            or self.logit_smooth_weight < 0
        ):
            raise ValueError("logit_smooth_weight must be finite and nonnegative")
        if (
            type(self.equivariance_weight) not in (int, float)
            or not math.isfinite(self.equivariance_weight)
            or self.equivariance_weight < 0
        ):
            raise ValueError("equivariance_weight must be finite and nonnegative")
        if (
            type(self.heatmap_sigma) not in (int, float)
            or not math.isfinite(self.heatmap_sigma)
            or self.heatmap_sigma <= 0
        ):
            raise ValueError("heatmap_sigma must be finite and positive")
        if (
            type(self.heatmap_var_weight) not in (int, float)
            or not math.isfinite(self.heatmap_var_weight)
            or self.heatmap_var_weight < 0
        ):
            raise ValueError("heatmap_var_weight must be finite and nonnegative")
        if (
            type(self.spatial_patch_consensus_weight) not in (int, float)
            or not math.isfinite(self.spatial_patch_consensus_weight)
            or self.spatial_patch_consensus_weight < 0
        ):
            raise ValueError("spatial_patch_consensus_weight must be finite and nonnegative")
        if type(self.subpixel_daylight) is not bool:
            raise ValueError("subpixel_daylight must be boolean")
        if self.subpixel_daylight and not self.daylight_centered:
            raise ValueError("subpixel_daylight requires daylight_centered")
        if (
            type(self.spatial_context) is not bool
            or type(self.micro_spatial) is not bool
            or type(self.learnable_fusion) is not bool
        ):
            raise ValueError("spatial_context, micro_spatial, and learnable_fusion must be boolean")
        if self.micro_spatial and not self.spatial_context:
            raise ValueError("micro_spatial requires spatial_context")
        if (
            type(self.micro_spatial_exit_layer) is not int
            or self.micro_spatial_exit_layer not in (2, 3, 4)
        ):
            raise ValueError("micro_spatial_exit_layer must be 2, 3, or 4")
        if (
            type(self.micro_spatial_backbone_size) is not int
            or self.micro_spatial_backbone_size not in (96, 112, 128, 136, 144, 160, 192, 256, 288, 384)
        ):
            raise ValueError("micro_spatial_backbone_size must be one of 96, 112, 128, 136, 144, 160, 192, 256, 288, or 384")
        if (
            type(self.micro_spatial_pool_before) is not int
            or self.micro_spatial_pool_before not in (0, 2, 3)
        ):
            raise ValueError("micro_spatial_pool_before must be 0, 2, or 3")
        if (
            type(self.micro_spatial_b2_exp) is not int
            or self.micro_spatial_b2_exp not in (36, 40, 48, 56, 64, 72)
        ):
            raise ValueError("micro_spatial_b2_exp must be 36, 40, 48, 56, 64, or 72")
        if (
            type(self.micro_spatial_c0) is not int
            or self.micro_spatial_c0 not in (8, 12, 16)
        ):
            raise ValueError("micro_spatial_c0 must be 8, 12, or 16")
        if (
            type(self.micro_spatial_b3_exp) is not int
            or self.micro_spatial_b3_exp not in (48, 64, 88)
        ):
            raise ValueError("micro_spatial_b3_exp must be 48, 64, or 88")
        if type(self.decoder_pw_skip) is not bool:
            raise ValueError("decoder_pw_skip must be boolean")
        if type(self.dw_sep_64) is not bool:
            raise ValueError("dw_sep_64 must be boolean")
        if type(self.dw_sep_64_d01) is not bool:
            raise ValueError("dw_sep_64_d01 must be boolean")
        if type(self.dw_sep_64_dec0) is not bool:
            raise ValueError("dw_sep_64_dec0 must be boolean")
        if type(self.dw_sep_64_d0e1) is not bool:
            raise ValueError("dw_sep_64_d0e1 must be boolean")
        if type(self.dw_sep_all) is not bool:
            raise ValueError("dw_sep_all must be boolean")
        if type(self.dw_sep_ultra) is not bool:
            raise ValueError("dw_sep_ultra must be boolean")
        if type(self.dw_sep_3x3) is not bool:
            raise ValueError("dw_sep_3x3 must be boolean")
        if type(self.hist_half_res) is not bool:
            raise ValueError("hist_half_res must be boolean")
        if self.learnable_fusion and not self.micro_spatial:
            raise ValueError("learnable_fusion requires micro_spatial")
        if self.spatial_context and self.ccc_unet:
            raise ValueError("spatial_context is not combined with ccc_unet")
        if type(self.net_depth) is not int or self.net_depth not in (2, 3, 4):
            raise ValueError("TinyUNet net_depth must be 2, 3, or 4")
        if type(self.max_conv_depth) is not int or self.max_conv_depth not in (8, 12, 16, 24, 32):
            raise ValueError("TinyUNet max_conv_depth must be 8, 12, 16, 24, or 32")
        if self.relighting_rule not in ("midpoint", "stationary_source_swap", "cct_balanced_locus"):
            raise ValueError("Unsupported relighting_rule")
        if (
            type(self.heatmap_consistency_weight) not in (int, float)
            or not math.isfinite(self.heatmap_consistency_weight)
            or self.heatmap_consistency_weight < 0
        ):
            raise ValueError("Heatmap consistency weight must be finite and nonnegative")
        if type(self.ccc_unet) is not bool or type(self.tiny_ccc) is not bool:
            raise ValueError("The CCC-UNet / TinyCCC architecture switches must be boolean")
        if self.ccc_unet and self.tiny_ccc:
            raise ValueError("ccc_unet and tiny_ccc are mutually exclusive")
        if self.ccc_unet and (not self.physical_endpoints or self.daylight_centered):
            raise ValueError("CCC-UNet requires physical endpoints and no daylight-centered grid shift")
        if self.tiny_ccc and not self.physical_endpoints:
            raise ValueError("TinyCCC requires physical endpoints")
        if type(self.align_native_teacher_direction) is not bool:
            raise ValueError("The native teacher direction alignment switch must be boolean")
        if type(self.light_pair_warm_reference) is not bool or (
            self.light_pair_warm_reference and self.light_pair_scene_weight is None
        ):
            raise ValueError("Warm reference substitution requires shared light-pair scenes")
        if type(self.train_deployed_loss) is not bool or (
            self.train_deployed_loss
            and (not self.deploy_axis_damping or self.deploy_edge_confidence)
        ):
            raise ValueError("Deployed training loss requires the registered warm and final axis readouts")
        response = self.light_pair_response_weight
        if response is not None and (
            type(response) not in (int, float)
            or not math.isfinite(response)
            or response < 0
            or not self.physical_endpoints
        ):
            raise ValueError(
                "Light-pair response requires a finite nonnegative weight and physical endpoints"
            )
        scene = self.light_pair_scene_weight
        if scene is not None and (
            type(scene) not in (int, float)
            or not math.isfinite(scene)
            or scene < 0
            or response is None
        ):
            raise ValueError(
                "Light-pair scene consistency requires a nonnegative finite weight and a configured light-pair response"
            )
        if type(self.deploy_axis_damping) is not bool or (
            self.deploy_axis_damping and not self.deploy_warm_tint_damping
        ):
            raise ValueError("Final axis damping requires the warm daylight readout")
        fraction = self.high_cct_reference_fraction
        if type(fraction) not in (float, int) or not 0 <= fraction <= 1:
            raise ValueError("High-CCT reference fraction must be in [0, 1]")
        if type(self.high_cct_gain_exponent) not in (float, int) or not 0 <= self.high_cct_gain_exponent <= 1:
            raise ValueError("High-CCT gain exponent must be in [0, 1]")
        if type(self.deploy_edge_confidence) is not bool or (
            self.deploy_edge_confidence and (
                not self.deploy_warm_tint_damping or self.multiscale_edges or self.patch_consensus
            )
        ):
            raise ValueError("Edge confidence requires the warm daylight readout and unmodified single-frame edges")
        if type(self.deploy_warm_tint_damping) is not bool or (
            self.deploy_warm_tint_damping
            and (self.deploy_cold_extension, self.deploy_tint_shrink) != (0.25, 0.35)
        ):
            raise ValueError("Warm tint damping requires the registered 0.25/0.35 daylight readout")
        for value in (self.deploy_cold_extension, self.deploy_tint_shrink):
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError("Daylight readout strengths must be in [0, 1]")
        if (self.deploy_cold_extension or self.deploy_tint_shrink) and not self.physical_endpoints:
            raise ValueError("The daylight readout requires physical A/D65 matrices")
        if type(self.locus_shrink) not in (float, int) or not 0 <= self.locus_shrink < 1:
            raise ValueError("Locus shrink must be in [0, 1)")
        if self.locus_shrink and not self.physical_endpoints:
            raise ValueError("Locus shrink requires A/D65 physical endpoints")
        if type(self.histogram_smoothing) not in (float, int) or not 0 <= self.histogram_smoothing <= 1:
            raise ValueError("Histogram smoothing must be in [0, 1]")
        for value in (self.shared_donor_fraction, self.capture_black_level):
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError("Shared donor fraction and capture black level must be in [0, 1]")
        if self.shared_donor_fraction and self.same_light_scene_pairs:
            raise ValueError("Choose one source of same-light scene pairs")
        for field in ("schedule_epochs", "warmup_epochs", "ema_start"):
            if type(getattr(self, field)) is not int:
                raise ValueError(f"Expected integer {field}")
        if not 0 < self.warmup_epochs < self.schedule_epochs - 1 or self.ema_start < 1:
            raise ValueError("Invalid schedule or EMA start")
        for field in (
            "learning_rate",
            "minimum_lr",
            "backbone_lr_scale",
            "gradient_clip",
            "ema_half_life",
        ):
            if not math.isfinite(getattr(self, field)) or getattr(self, field) <= 0:
                raise ValueError(f"Require positive finite {field}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Invalid weight decay")
        for weight in (
            self.crop_consistency_weight,
            self.heatmap_weight,
            self.source_stability_weight,
            self.virtual_scene_variance_weight,
            self.edge_consistency_weight,
        ):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Regularization weights must be finite and nonnegative")
        if any(
            type(v) is not bool
            for v in (
                self.physical_endpoints,
                self.source_illuminant_prior,
                self.quantized_exposure_pairs,
                self.wide_brightness,
                self.daylight_centered,
                self.paired_angular_variance,
                self.same_light_scene_pairs,
                self.group_native_lights,
                self.multiscale_edges,
                self.adaptive_prior_head,
                self.patch_consensus,
                self.calibration_extrapolation,
                self.edge_locus,
                self.clean_view_teacher,
            )
        ):
            raise ValueError("Expected boolean regularization options")
        if (
            self.quantized_exposure_pairs
            or self.paired_angular_variance
            or self.clean_view_teacher
            or self.edge_consistency_weight
            or self.heatmap_consistency_weight
            or self.same_light_scene_pairs
            or self.shared_donor_fraction
            or self.capture_black_level
        ) and not self.crop_consistency_weight:
            raise ValueError(
                "Paired-view augmentation and variance require a positive consistency weight"
            )
        if (
            self.patch_consensus or self.calibration_extrapolation
        ) and not self.adaptive_prior_head:
            raise ValueError("This frame correction requires the frozen-backbone calibration head")
        if self.group_native_lights and self.virtual_scene_variance_weight <= 0:
            raise ValueError("Native light grouping requires a paired scene objective")
        if not 0 <= self.pure_camera_probability <= 1:
            raise ValueError("Invalid pure-camera augmentation probability")
        if not 0 <= self.virtual_probability <= 1 or not 0 < self.crop_min_scale <= 1:
            raise ValueError("Invalid augmentation probability or crop scale")


@dataclass(frozen=True)
class Config:
    architecture: str
    task: str
    seed: int
    epochs: int
    batch_size: int
    workers: int
    device: str
    data_cache: str
    nus_manifest: str
    nus_raw_root: str
    dng_info: str
    initial_directory: str
    reviewed_edges: str
    recipe: Recipe
    initialize_from_run: str | None = None
    teacher_manifest: str | None = None
    spatial_teacher_manifest: str | None = None
    tcc_root: str | None = None
    tcc_review_manifest: str | None = None

    @classmethod
    def load(cls, filename):
        path = Path(filename).resolve()
        data = read_json(path)
        for name in ("tcc_root", "tcc_review_manifest", "teacher_manifest", "spatial_teacher_manifest", "initialize_from_run"):
            if data.get(name) is not None:
                data[name] = str((path.parent / data[name]).resolve())
        for name in (
            "data_cache",
            "nus_manifest",
            "nus_raw_root",
            "dng_info",
            "initial_directory",
            "reviewed_edges",
        ):
            data[name] = str((path.parent / data[name]).resolve())
        data["recipe"] = Recipe(**data["recipe"])
        if data["device"] == "cuda":
            data["device"] = "cuda:0"
        config = cls(**data)
        if config.architecture not in MODEL_ARCHITECTURES or config.task not in SUPPORTED_TASKS:
            raise ValueError("Unknown baseline architecture or task")
        if config.seed != 42 or not (
            config.device.startswith("cuda:") and config.device[5:].isdecimal()
        ):
            raise ValueError("The baseline requires seed 42 and CUDA")
        for key, minimum in (("batch_size", 1), ("epochs", 1), ("workers", 0)):
            if type(data[key]) is not int or data[key] < minimum:
                raise ValueError(f"Invalid {key}")
        if config.recipe.adaptive_prior_head and not config.initialize_from_run:
            raise ValueError("The frozen backbone needs a trained source-selected parent")
        if (config.teacher_manifest or config.spatial_teacher_manifest) and config.architecture != "tinyunet":
            raise ValueError("Teacher distillation is a TinyUNet recipe")
        if config.recipe.align_native_teacher_direction and not config.teacher_manifest:
            raise ValueError("Aligned native directions require this task's source-selected CCMNet teacher")
        if config.epochs > config.recipe.schedule_epochs:
            raise ValueError("Training length exceeds the configured schedule")
        if config.architecture != "tinyunet" and (
            config.recipe.heatmap_weight
            or config.recipe.crop_consistency_weight
            or config.recipe.source_illuminant_prior
            or config.recipe.edge_locus
            or config.recipe.adaptive_prior_head
            or config.recipe.multiscale_edges
            or config.recipe.virtual_scene_variance_weight
            or config.recipe.source_stability_weight
            or config.recipe.daylight_centered
            or config.recipe.locus_shrink
            or config.recipe.deploy_cold_extension
            or config.recipe.deploy_tint_shrink
            or config.recipe.light_pair_response_weight is not None
            or config.recipe.histogram_smoothing
            or config.recipe.wide_brightness
            or config.recipe.ccc_unet
            or config.recipe.tiny_ccc
            or config.recipe.net_depth != 2
            or config.recipe.max_conv_depth != 16
            or config.recipe.relighting_rule != "midpoint"
            or config.recipe.heatmap_consistency_weight
            or config.recipe.spatial_context
            or config.recipe.micro_spatial
            or config.recipe.learnable_fusion
            or config.recipe.subpixel_daylight
        ):
            raise ValueError("The regularized heatmap recipe requires TinyUNet")
        return config

    @property
    def initial(self):
        if self.recipe.ccc_unet:
            name = "tiny_ccc_unet"
        elif self.recipe.tiny_ccc:
            prefix = "tiny_ccc" if self.recipe.wide_brightness else "tiny_ccc_2ch"
            name = f"{prefix}_micro_spatial" if self.recipe.micro_spatial else prefix
        elif self.recipe.micro_spatial:
            suffix = (
                f"_micro_spatial_e{self.recipe.micro_spatial_exit_layer}"
                if self.recipe.micro_spatial_exit_layer != 2
                else "_micro_spatial"
            )
            if self.recipe.micro_spatial_b2_exp != 72:
                suffix += f"_b{self.recipe.micro_spatial_b2_exp}"
            if self.recipe.micro_spatial_c0 != 16:
                suffix += f"_c{self.recipe.micro_spatial_c0}"
            if self.recipe.micro_spatial_b3_exp != 88:
                suffix += f"_b3_{self.recipe.micro_spatial_b3_exp}"
            pw = "_pwskip" if self.recipe.decoder_pw_skip else ("_dw3x3" if self.recipe.dw_sep_3x3 else ("_dwultra" if self.recipe.dw_sep_ultra else ("_dwall" if self.recipe.dw_sep_all else ("_dw64d0e1" if self.recipe.dw_sep_64_d0e1 else ("_dw64d0" if self.recipe.dw_sep_64_dec0 else ("_dw64d01" if self.recipe.dw_sep_64_d01 else ("_dw64" if self.recipe.dw_sep_64 else "")))))))
            name = f"tiny_wide_brightness_d{self.recipe.net_depth}_w{self.recipe.max_conv_depth}{pw}{suffix}"
        elif self.recipe.spatial_context:
            pw = "_pwskip" if self.recipe.decoder_pw_skip else ("_dw3x3" if self.recipe.dw_sep_3x3 else ("_dwultra" if self.recipe.dw_sep_ultra else ("_dwall" if self.recipe.dw_sep_all else ("_dw64d0e1" if self.recipe.dw_sep_64_d0e1 else ("_dw64d0" if self.recipe.dw_sep_64_dec0 else ("_dw64d01" if self.recipe.dw_sep_64_d01 else ("_dw64" if self.recipe.dw_sep_64 else "")))))))
            name = f"tiny_wide_brightness_d{self.recipe.net_depth}_w{self.recipe.max_conv_depth}{pw}_spatial"
        elif self.recipe.wide_brightness and (
            self.recipe.net_depth != 2 or self.recipe.max_conv_depth != 16 or self.recipe.decoder_pw_skip or self.recipe.dw_sep_64 or self.recipe.dw_sep_64_d01 or self.recipe.dw_sep_64_dec0 or self.recipe.dw_sep_64_d0e1 or self.recipe.dw_sep_all or self.recipe.dw_sep_ultra or self.recipe.dw_sep_3x3
        ):
            pw = "_pwskip" if self.recipe.decoder_pw_skip else ("_dw3x3" if self.recipe.dw_sep_3x3 else ("_dwultra" if self.recipe.dw_sep_ultra else ("_dwall" if self.recipe.dw_sep_all else ("_dw64d0e1" if self.recipe.dw_sep_64_d0e1 else ("_dw64d0" if self.recipe.dw_sep_64_dec0 else ("_dw64d01" if self.recipe.dw_sep_64_d01 else ("_dw64" if self.recipe.dw_sep_64 else "")))))))
            if self.recipe.max_conv_depth == 16 and not pw:
                name = f"tiny_wide_brightness_d{self.recipe.net_depth}"
            else:
                name = f"tiny_wide_brightness_d{self.recipe.net_depth}_w{self.recipe.max_conv_depth}{pw}"
        else:
            name = "tiny_wide_brightness" if self.recipe.wide_brightness else self.architecture
        return Path(self.initial_directory) / f"{name}.pth"

    @property
    def model_kwargs(self):
        if self.recipe.ccc_unet:
            options = {
                "ccc_unet": True,
                "net_depth": 4,
                "max_conv_depth": self.recipe.max_conv_depth,
                "histogram_channels": 5 if self.recipe.wide_brightness else 4,
            }
        elif self.recipe.tiny_ccc:
            options = {
                "tiny_ccc": True,
                "histogram_channels": 5 if self.recipe.wide_brightness else 4,
            }
            if self.recipe.spatial_context:
                options["spatial_context"] = True
            if self.recipe.micro_spatial:
                options["micro_spatial"] = True
                if self.recipe.micro_spatial_exit_layer != 2:
                    options["micro_spatial_exit_layer"] = self.recipe.micro_spatial_exit_layer
            if self.recipe.learnable_fusion:
                options["learnable_fusion"] = True
        else:
            options = (
                {"histogram_channels": 5, "max_conv_depth": self.recipe.max_conv_depth}
                if self.recipe.wide_brightness
                else {}
            )
            if self.recipe.net_depth != 2:
                options["net_depth"] = self.recipe.net_depth
            if self.recipe.decoder_pw_skip:
                options["decoder_pw_skip"] = True
            if self.recipe.dw_sep_64:
                options["dw_sep_64"] = True
            if self.recipe.dw_sep_64_d01:
                options["dw_sep_64_d01"] = True
            if self.recipe.dw_sep_64_dec0:
                options["dw_sep_64_dec0"] = True
            if self.recipe.dw_sep_64_d0e1:
                options["dw_sep_64_d0e1"] = True
            if self.recipe.dw_sep_all:
                options["dw_sep_all"] = True
            if self.recipe.dw_sep_ultra:
                options["dw_sep_ultra"] = True
            if self.recipe.dw_sep_3x3:
                options["dw_sep_3x3"] = True
            if self.recipe.hist_half_res:
                options["hist_half_res"] = True
            if self.recipe.spatial_context:
                options["spatial_context"] = True
            if self.recipe.micro_spatial:
                options["micro_spatial"] = True
                if self.recipe.micro_spatial_exit_layer != 2:
                    options["micro_spatial_exit_layer"] = self.recipe.micro_spatial_exit_layer
                if self.recipe.micro_spatial_backbone_size != 384:
                    options["micro_spatial_backbone_size"] = self.recipe.micro_spatial_backbone_size
                if self.recipe.micro_spatial_pool_before != 0:
                    options["micro_spatial_pool_before"] = self.recipe.micro_spatial_pool_before
                if self.recipe.micro_spatial_b2_exp != 72:
                    options["micro_spatial_b2_exp"] = self.recipe.micro_spatial_b2_exp
                if self.recipe.micro_spatial_c0 != 16:
                    options["micro_spatial_c0"] = self.recipe.micro_spatial_c0
                if self.recipe.micro_spatial_b3_exp != 88:
                    options["micro_spatial_b3_exp"] = self.recipe.micro_spatial_b3_exp
                if self.recipe.micro_spatial_ctx_size != 24:
                    options["micro_spatial_ctx_size"] = self.recipe.micro_spatial_ctx_size
            if self.recipe.learnable_fusion:
                options["learnable_fusion"] = True
        if self.recipe.daylight_centered:
            options["daylight_centered"] = True
            options["daylight_from_second_endpoint"] = self.recipe.physical_endpoints
            if self.recipe.subpixel_daylight:
                options["subpixel_daylight"] = True
        if self.recipe.locus_shrink:
            options["locus_shrink"] = self.recipe.locus_shrink
        if self.recipe.histogram_smoothing:
            options["histogram_smoothing"] = self.recipe.histogram_smoothing
        return options

    @property
    def deployment_readout(self):
        if not (self.recipe.deploy_cold_extension or self.recipe.deploy_tint_shrink):
            return {}
        return {
            "deploy_cold_extension": self.recipe.deploy_cold_extension,
            "deploy_tint_shrink": self.recipe.deploy_tint_shrink,
            **({"deploy_warm_tint_damping": True} if self.recipe.deploy_warm_tint_damping else {}),
            **({"deploy_edge_confidence": True} if self.recipe.deploy_edge_confidence else {}),
            **({"deploy_axis_damping": True} if self.recipe.deploy_axis_damping else {}),
        }

    def calibrations(self):
        library = read_json(self.dng_info)
        profile = tcc_profile.calibration()
        if tcc_profile.CAMERA in library and any(
            library[tcc_profile.CAMERA].get(key) != matrix.tolist()
            for key, matrix in profile.items()
        ):
            raise ValueError("Conflicting TCC camera profiles in the calibration library")
        library[tcc_profile.CAMERA] = profile
        matrices = all_module_calibrations(library)
        if self.recipe.physical_endpoints:
            for name, profile in library.items():
                order = None
                if "CalibrationIlluminant1" in profile or "CalibrationIlluminant2" in profile:
                    order = (
                        profile.get("CalibrationIlluminant1"),
                        profile.get("CalibrationIlluminant2"),
                    )
                matrices[name] = physical_calibration(name, matrices[name], order)
        return matrices

    def parent_checkpoint(self, modules, membership_hash):
        if self.initialize_from_run is None:
            return None
        root = Path(self.initialize_from_run)
        previous = read_json(root / "plan.json")
        epoch = read_json(root / "selection.json")
        actual = digest(root / "selected.pth")
        if (
            previous["augmentation_calibration_scope"] != CALIBRATION_SCOPE
            or previous["augmentation_calibration_modules"] != modules
            or previous["membership_sha256"] != membership_hash
            or previous["config"]["seed"] != self.seed
            or previous["config"]["task"] != self.task
            or previous["config"]["architecture"] != self.architecture
            or previous["config"]["recipe"].get("wide_brightness", False)
            != self.recipe.wide_brightness
            or previous["config"]["recipe"].get("physical_endpoints", False)
            != self.recipe.physical_endpoints
            or previous["config"]["recipe"].get("daylight_centered", False)
            != self.recipe.daylight_centered
            or previous["config"]["recipe"].get("ccc_unet", False)
            != self.recipe.ccc_unet
            or previous["config"]["recipe"].get("tiny_ccc", False)
            != self.recipe.tiny_ccc
            or previous["config"]["recipe"].get("net_depth", 2)
            != self.recipe.net_depth
            or previous["config"]["recipe"].get("max_conv_depth", 16)
            != self.recipe.max_conv_depth
            or (
                previous["config"]["recipe"].get("spatial_context", False)
                and not self.recipe.spatial_context
            )
            or actual != epoch["checkpoint_sha256"]
        ):
            raise ValueError(
                "Fine-tuning requires a matching full-calibration source-selected parent"
            )
        return {
            "run": str(root),
            "selected_epoch": epoch["epoch"],
            "sha256": actual,
            "plan_sha256": digest(root / "plan.json"),
        }

    def plan(self):
        membership = Path(self.data_cache) / "membership.json"
        document = read_json(membership)
        task = next((t for t in document["tasks"] if t["name"] == self.task), None)
        if task is None:
            raise ValueError(f"Frozen membership does not include task {self.task}")
        if document.get("seed") != 42 or task.get("seed") != 42:
            raise ValueError("Membership must use seed 42")
        validate_task(document["rows"], task)
        modules = sorted(self.calibrations())
        if not {row["camera"] for row in document["rows"]} <= set(modules):
            raise ValueError("Missing camera calibration")
        cold = read_json(self.initial.with_suffix(".json"))
        if (
            cold["trained"] is not False
            or cold["seed"] != 42
            or cold["sha256"] != digest(self.initial)
        ):
            raise ValueError("Cold initialization identity differs")
        images = len(task["train_indices"])
        package = Path(__file__).resolve().parent
        return dict(
            config=asdict(self),
            sampling="once_without_replacement_keep_tail",
            augmentation_contract=PHYSICAL_CONTRACT
            if self.recipe.physical_endpoints
            else AUGMENTATION_CONTRACT,
            augmentation_pure_camera_probability=self.recipe.pure_camera_probability,
            augmentation_calibration_scope=CALIBRATION_SCOPE,
            augmentation_calibration_modules=modules,
            train_images=images,
            batches_per_epoch=(images + self.batch_size - 1) // self.batch_size,
            tail_images=images % self.batch_size or self.batch_size,
            initial_sha256=cold["sha256"],
            parent_checkpoint=self.parent_checkpoint(modules, digest(membership)),
            teacher_manifest_sha256=digest(self.teacher_manifest)
            if self.teacher_manifest
            else None,
            spatial_teacher_manifest_sha256=digest(self.spatial_teacher_manifest)
            if self.spatial_teacher_manifest
            else None,
            membership_sha256=digest(membership),
            calibration_sha256=digest(self.dng_info),
            reviewed_edges_sha256=digest(self.reviewed_edges),
            data_receipt_sha256=digest(membership.parent / "receipt.json"),
            nus_inputs_sha256=digest(self.nus_manifest)
            if self.architecture == "hybridcc"
            else None,
            source_sha256={
                p.relative_to(package).as_posix(): digest(p) for p in sorted(package.rglob("*.py"))
            },
        )
