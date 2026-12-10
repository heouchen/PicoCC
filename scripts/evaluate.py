"""Fast 7-metric summary directly from archived model results and predictions (no GPU required).

Computes/verifies:
  1. Cube+ angular error (°)
  2. NUS-8 angular error (°)
  3. Shi-Gehler angular error (°)
  4. Cross-module consistency CMS-Δu'v' (×10³) via colornet.cross_module.compute_cms_duv
  5. TCC intra-sequence angular variance (°²) [temporal stability only, NO TCC GT]
  6. TCC adjacent-frame angular step (°) [temporal stability only, NO TCC GT]
  7. Deployed parameter count
"""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from colornet.cross_module import compute_cms_duv

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_csv_rgb(path: Path) -> tuple[list[str], np.ndarray]:
    paths, vals = [], []
    with path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            paths.append(row["relative_path"])
            vals.append([float(row["pred_r"]), float(row["pred_g"]), float(row["pred_b"])])
    return paths, np.asarray(vals, dtype=np.float64)


def count_ckpt_params(ckpt_path: Path) -> int:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    return sum(v.numel() for v in saved["model"].values() if v.is_floating_point())


def main() -> None:
    print("| Variant | Params | Cube+ (°) | NUS-8 (°) | Shi-Gehler (°) | CMS-Δu'v' (×10³) | TCC Var (°²) | TCC Step (°) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for variant in ("picocc_micro", "picocc_full"):
        res_cube = json.loads((REPO_ROOT / f"models/{variant}/cube_plus/result.json").read_text())
        res_nus = json.loads((REPO_ROOT / f"models/{variant}/nus8/result.json").read_text())
        res_gs = json.loads((REPO_ROOT / f"models/{variant}/gehler_shi/result.json").read_text())
        cfg_nus = json.loads((REPO_ROOT / f"configs/{variant}_nus8.json").read_text())
        nus_paths, nus_rgb = load_csv_rgb(REPO_ROOT / f"models/{variant}/nus8/predictions.csv")
        cms = compute_cms_duv(
            (nus_paths, nus_rgb),
            calibrations=cfg_nus["dng_info"],
            scene_manifest=REPO_ROOT / "configs/nus8_cross_camera_scenes.json",
        )
        # Count exact trainable parameters using Config + selected_model or checkpoint tensors
        from colornet.config import Config
        from colornet.evaluation import selected_model

        cfg_c = Config.load(REPO_ROOT / f"configs/{variant}_cube_plus.json")
        _, m, _ = selected_model(cfg_c, REPO_ROOT / f"models/{variant}/cube_plus")
        params = sum(p.numel() for p in m.parameters())
        print(
            f"| `{variant}` | {params:,} | {res_cube['metrics']['mean']:.4f} | "
            f"{res_nus['metrics']['mean']:.4f} | {res_gs['metrics']['mean']:.4f} | "
            f"{cms['cms_duv_1e3']:.4f} | {res_cube['tcc']['angular_variance_deg2']['mean']:.4f} | "
            f"{res_cube['tcc']['temporal_stability_deg']['mean']:.4f} |"
        )


if __name__ == "__main__":
    main()
