"""Clean inference wrapper for pre-trained PicoCC-Micro (38.1K, 28.72M FLOPs) and PicoCC-Full (253K) checkpoints."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from colornet.config import Config
from colornet.data.baseline import BaselineData
from colornet.data.tcc import TCCFrames, tcc_batches
from colornet.evaluation import input_batches, predict, selected_model
from colornet.metrics import angular_errors, metrics, sequence_angular_variance, temporal_stability
from colornet.models.prediction import forward_batch
from colornet.models.tiny_compression import compressed_inputs
from colornet.training.batches import prepare_inputs

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class PicoCCModel:
    variant: str
    task: str
    config: Config
    model: torch.nn.Module
    compact: bool
    checkpoint_dir: Path

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    @torch.inference_mode()
    def predict_tensor(self, image_rgb: torch.Tensor, cm1: torch.Tensor, cm2: torch.Tensor) -> torch.Tensor:
        """Predict illuminant RGB for a batch of linear [0, 1] RGB images (B, 3, H, W) + CM1/CM2 (B, 9)."""
        device = self.config.device
        inputs = prepare_inputs(
            image_rgb.to(device),
            cm1.to(device),
            cm2.to(device),
            "tinyunet",
            brightness=self.config.recipe.wide_brightness,
        )
        if self.compact:
            inputs = compressed_inputs(inputs, verify_duplicate=True)
        return forward_batch(self.model, "tinyunet", inputs).illuminant.float()

    def evaluate_holdout(self) -> tuple[np.ndarray, dict]:
        """Run inference on the frozen holdout split for this task."""
        import json

        data = BaselineData(self.config)
        target = data.dataset("evaluation")
        preds = predict(self.config, self.model, input_batches(self.config, target, data.nus), self.compact)
        truth = np.array(
            [
                json.loads((data.store.root / data.store.rows[i]["metadata_relative"]).read_bytes())[
                    "illuminant_color_raw"
                ]
                for i in target.indices
            ]
        )
        errs = angular_errors(preds, truth)
        return preds, metrics(errs)

    def evaluate_tcc_stability(self) -> tuple[np.ndarray, dict]:
        """Run temporal-stability-only inference on the frozen 27-video / 224-frame TCC test set (NO TCC GT)."""
        tcc_ds = TCCFrames(self.config.tcc_root, self.config.architecture, self.config.tcc_review_manifest)
        preds = predict(self.config, self.model, tcc_batches(self.config, tcc_ds), self.compact)
        steps = [float(temporal_stability(preds[sec]).mean()) for sec in tcc_ds.sequences.values()]
        variances = [sequence_angular_variance(preds[sec]) for sec in tcc_ds.sequences.values()]
        return preds, {
            "sequences": len(steps),
            "frames": len(tcc_ds),
            "temporal_stability_deg": metrics(steps),
            "angular_variance_deg2": metrics(variances),
        }


def load_picocc_model(
    variant: str = "picocc_micro",
    task: str = "cube_plus",
    root: Path = REPO_ROOT,
) -> PicoCCModel:
    """Load a migrated PicoCC checkpoint (`picocc_micro` 38.1K / 28.72M FLOPs or `picocc_full` 253K)."""
    if variant not in ("picocc_micro", "picocc_full"):
        raise ValueError(f"Unsupported variant '{variant}'. Choose 'picocc_micro' or 'picocc_full'.")
    if task not in ("cube_plus", "nus8", "gehler_shi"):
        raise ValueError(f"Unsupported task '{task}'. Choose 'cube_plus', 'nus8', or 'gehler_shi'.")
    cfg_path = root / "configs" / f"{variant}_{task}.json"
    ckpt_dir = root / "models" / variant / task
    cfg = Config.load(cfg_path)
    _, model, compact = selected_model(cfg, ckpt_dir)
    model.eval()
    return PicoCCModel(
        variant=variant,
        task=task,
        config=cfg,
        model=model,
        compact=compact,
        checkpoint_dir=ckpt_dir,
    )
