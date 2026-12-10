"""Direct inference CLI for migrated PicoCC-Micro (38,142 params, 28.72M FLOPs) and PicoCC-Full (252,966 params).

Examples:
  python scripts/infer.py --variant picocc_micro --task cube_plus --tcc --verify
  python scripts/infer.py --variant all --task all --tcc --verify
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from colornet.cross_module import compute_cms_duv
from picocc.runner import REPO_ROOT, load_picocc_model


def read_saved_predictions(csv_path: Path) -> tuple[list[str], np.ndarray]:
    paths, vals = [], []
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            paths.append(row["relative_path"])
            vals.append([float(row["pred_r"]), float(row["pred_g"]), float(row["pred_b"])])
    return paths, np.asarray(vals, dtype=np.float64)


def run_one(variant: str, task: str, *, run_tcc: bool, verify: bool) -> None:
    runner = load_picocc_model(variant, task, root=REPO_ROOT)
    preds, stat = runner.evaluate_holdout()
    msg = (
        f"[{variant:12s} | {task:10s} | {runner.num_parameters:,} params] "
        f"mean={stat['mean']:.4f}° med={stat['median']:.4f}° tri={stat['tri']:.4f}° "
        f"b25={stat['b25']:.4f}° w25={stat['w25']:.4f}°"
    )
    if verify:
        saved_paths, saved_rgb = read_saved_predictions(runner.checkpoint_dir / "predictions.csv")
        diff = float(np.abs(preds - saved_rgb).max())
        msg += f" | max_abs_diff_vs_saved={diff:.2e}"
    print(msg, flush=True)

    if task == "nus8":
        saved_paths, _ = read_saved_predictions(runner.checkpoint_dir / "predictions.csv")
        cms = compute_cms_duv(
            (saved_paths, preds),
            calibrations=runner.config.dng_info,
            scene_manifest=REPO_ROOT / "configs/nus8_cross_camera_scenes.json",
        )
        print(
            f"  -> CMS-Δu'v' (×10³): mean={cms['cms_duv_1e3']:.4f} "
            f"med={cms['cms_duv_median_1e3']:.4f} p90={cms['cms_duv_p90_1e3']:.4f} "
            f"({cms['scenes_evaluated']} scenes / {cms['images_evaluated']} imgs)",
            flush=True,
        )

    if run_tcc and task == "cube_plus":
        tcc_preds, tcc_stat = runner.evaluate_tcc_stability()
        t_msg = (
            f"  -> TCC stability ({tcc_stat['sequences']} videos / {tcc_stat['frames']} frames, NO TCC GT): "
            f"var={tcc_stat['angular_variance_deg2']['mean']:.4f}°² "
            f"step={tcc_stat['temporal_stability_deg']['mean']:.4f}°"
        )
        if verify:
            _, saved_tcc = read_saved_predictions(runner.checkpoint_dir / "tcc_predictions.csv")
            t_msg += f" | max_abs_diff_vs_saved={float(np.abs(tcc_preds - saved_tcc).max()):.2e}"
        print(t_msg, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct inference for PicoCC models.")
    ap.add_argument("--variant", choices=["picocc_micro", "picocc_full", "all"], default="picocc_micro")
    ap.add_argument("--task", choices=["cube_plus", "nus8", "gehler_shi", "all"], default="cube_plus")
    ap.add_argument("--tcc", action="store_true", help="Also run TCC temporal-stability-only inference (cube_plus).")
    ap.add_argument("--verify", action="store_true", help="Compare live inference against archived predictions.csv.")
    args = ap.parse_args()

    variants = ["picocc_micro", "picocc_full"] if args.variant == "all" else [args.variant]
    tasks = ["cube_plus", "nus8", "gehler_shi"] if args.task == "all" else [args.task]
    for v in variants:
        for t in tasks:
            run_one(v, t, run_tcc=args.tcc, verify=args.verify)


if __name__ == "__main__":
    main()
