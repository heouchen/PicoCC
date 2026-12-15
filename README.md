# PicoCC: Ultra-Lightweight Cross-Camera Color Constancy

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/Params-38.1K%20(149%20KiB%20FP32%20%7C%2037%20KiB%20INT8)-brightgreen" alt="38.1K Params">
  <img src="https://img.shields.io/badge/FLOPs-28.72M%20(14.36M%20MACs)-blueviolet" alt="28.72M FLOPs">
  <img src="https://img.shields.io/badge/Benchmarks-Cube%2B%20%7C%20NUS--8%20%7C%20Shi--Gehler%20%7C%20TCC-orange" alt="Benchmarks">
</p>

**PicoCC** is an ultra-lightweight **cross-camera color constancy (illuminant estimation)** framework designed for always-on ISP and multi-camera deployment. With only **38,142 parameters** (`149 KiB` FP32 / `37 KiB` INT8) and **28.72M FLOPs** (`14.36M` MACs), **PicoCC** delivers strong cross-camera angular accuracy, markedly tighter **cross-module chromaticity consistency (`Raw / Res CMS-Δu'v'`)**, and **smooth video temporal stability (`TCC` & calibrated NUS-8 pseudo-video)** at **19.2× fewer FLOPs** than **CCMNet** (*ICCV 2025*) and **8.0× fewer FLOPs** than **HybridCC** (*ECCV 2026*), trained with **zero external teachers**.

<p align="center">
  <img src="assets/figures/fig1_pareto.png" alt="PicoCC Compute-Consistency-Accuracy Pareto Frontier" width="100%">
</p>

---

## Main Results (Paper Tables & Figures)

All unified experiments are evaluated under the frozen **8,913-image leave-one-dataset-out (LODO)** `all_calibrated_modules` protocol (`seed=42`) with **10,000-draw paired bootstrap** 95% confidence intervals. Lower is better (`↓`) for every metric.

### Table 1: Cross-Camera Comparison Across 13 Statistical and Learning-Based Methods

| Method | Calib. | Weights / Params ↓ | FLOPs ↓ | Cube+ (°) ↓ | NUS-8 (°) ↓ | Shi-Gehler (°) ↓ | Raw CMS-Δu'v' (×10³) ↓ | Res CMS-Δu'v' (×10³) ↓ | TCC Var (°²) ↓ | TCC Step (°) ↓ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Parameter-Free Statistical Methods (Unified Evaluation Protocol)* | | | | | | | | | | |
| White Patch | None | — | — | 4.85 | 7.35 | 6.98 | 27.98 | 7.81 | 20.35 | 3.78 |
| Shades of Gray (*p*=6) | None | — | — | 2.73 | 4.27 | 4.88 | 15.22 | 11.08 | 12.84 | 2.42 |
| Gray World | None | — | — | 3.49 | 4.11 | 4.73 | <u>9.67</u> | **4.78** | 9.06 | 1.21 |
| 2nd-Order Gray Edge | None | — | — | 2.81 | 3.95 | 4.24 | 12.95 | 5.86 | 9.97 | 1.66 |
| 1st-Order Gray Edge | None | — | — | 3.19 | 3.55 | 4.06 | 10.44 | <u>5.47</u> | 8.12 | 1.26 |
| *Prior Cross-Camera Learning Methods† (Published LODO Benchmarks, without Intel-TAU)* | | | | | | | | | | |
| Quasi-Unsupervised | None | 622 MB | — | 2.69 | 3.00 | 3.46 | — | — | — | — |
| Cross-Dataset CC | None | — | — | 2.47 | 3.08 | 2.87 | — | — | — | — |
| FFCC (LODO) | None | 0.22 MB | — | 2.69 | 2.87 | 2.95 | — | — | — | — |
| SIIE | None | 10.3 MB | — | 2.14 | — | 2.77 | — | — | — | — |
| C5 | Bank | 2.09 MB | — | 1.92 | 2.54 | 2.50 | — | — | — | — |
| *State-of-the-Art Cross-Camera Learning Methods (Unified 8,913-Image LODO Protocol)* | | | | | | | | | | |
| **CCMNet** (*ICCV'25*) | CCM | 3.60 MiB / 942.5K | 551.0M | 1.68 | 2.32 | 2.41 | 10.37 | 6.54 | 5.17 | <u>0.99</u> |
| **HybridCC** (*ECCV'26*) | None | <u>1.07 MiB / 280.5K</u> | <u>228.9M</u> | <u>1.63</u> | **2.26** | **2.21** | 10.12 | 6.80 | <u>4.28</u> | 1.75 |
| **`PicoCC` (Ours)** | CCM | **149 KiB / 38.1K** | **28.7M** | **1.62** | **2.26** | <u>2.34</u> | **6.79** | 5.83 | **2.18** | **0.98** |

> **Highlights vs. SOTA**:
> - **24.7× smaller / 19.2× fewer FLOPs** than CCMNet (`7/7` favorable point estimates vs. CCMNet); **7.4× smaller / 8.0× fewer FLOPs** than HybridCC (`6/7` vs. both).
> - **Cross-Module Consistency**: **-34.5% / -32.9%** Raw `CMS-Δu'v'` (`6.79` vs. `10.37 / 10.12`) and **-10.9% / -14.3%** GT-Residual `CMS-Δu'v'` (`5.83` vs. `6.54 / 6.80`) among accurate neural models.
> - **Video Temporal Stability**: **-57.8% / -49.1%** `TCC Var` (`2.18` vs. `5.17 / 4.28°²`) and **-43.8%** `TCC Step` vs. HybridCC (`0.98°` vs. `1.75°`).

---

### Table 2: Ablation Study — (A) Dual-Branch & Planckian-Envelope Fusion, (B) Training & Progressive Compression

| Group | Variant / Topology | Params | FLOPs | Cube+ (°) ↓ | NUS-8 (°) ↓ | Shi-Gehler (°) ↓ | Raw CMS ↓ | Res CMS ↓ | TCC Var ↓ | TCC Step ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **(A) Fusion** | Histogram Branch Only | 15.2K | 10.1M | **1.61** | 2.27 | 2.41 | 7.64 | <u>5.73</u> | 3.88 | <u>1.09</u> |
| **(A) Fusion** | Spatial Branch Only | 23.0K | 18.7M | 1.96 | 2.52 | 2.49 | 7.05 | 6.96 | 6.19 | 1.69 |
| **(A) Fusion** | Fixed 0.50 Linear Average | 38.1K | 28.7M | 1.68 | 2.28 | <u>2.34</u> | <u>6.94</u> | 5.89 | <u>3.38</u> | 1.14 |
| **(A) Fusion** | Precision-Weighted Only ($w_{\text{fuse}}$) | 38.1K | 28.7M | <u>1.62</u> | **2.26** | **2.33** | 6.97 | **5.72** | 3.67 | 1.20 |
| **(A) Fusion** | **Full `PicoCC` (+ Planckian Envelope)** | 38.1K | 28.7M | <u>1.62</u> | **2.26** | <u>2.34</u> | **6.79** | 5.83 | **2.18** | **0.98** |
| **(B) Training** | 38.1K From-Scratch (30 ep, direct) | 38.1K | 28.7M | 1.96 | 2.42 | 2.48 | 6.89 | — | 4.77 | 1.19 |
| **(B) Training** | Teacher-L (`64²` dense + `384²`, Phase I) | 48.5K | 201.9M | <u>1.62</u> | **2.24** | <u>2.30</u> | 6.89 | — | **1.93** | <u>0.96</u> |
| **(B) Training** | PicoCC-Mid (`64²` DW-Sep + mid-res) | 38.1K | <u>98.8M</u> | **1.61** | <u>2.25</u> | **2.29** | 6.98 | — | <u>1.95</u> | **0.95** |
| **(B) Training** | PicoCC-Single (`32²` + `144²`, single clone) | 38.1K | **28.7M** | 1.63 | 2.26 | 2.34 | <u>6.80</u> | — | 2.15 | 0.97 |
| **(B) Training** | **`PicoCC` (`32²` + `144²`, 50/50 Model Soup)** | 38.1K | **28.7M** | <u>1.62</u> | 2.26 | 2.34 | **6.79** | 5.83 | 2.18 | 0.98 |

---

### Table 3: Memory Footprint, `batch=1` FP32 Latency, and Zero-Calibration INT8 PTQ

| Method | Weights (FP32 / INT8) ↓ | FLOPs ↓ | GPU (ms, RTX 4070 SUPER) ↓ | ORT CPU 1T / 4T (ms) ↓ |
| :--- | ---: | ---: | ---: | ---: |
| **CCMNet** | 3.60 MiB / 920 KiB | 551.0M | 4.33 | — *(10.33 / 6.19 eager)* |
| **HybridCC** | <u>1.07 MiB / 274 KiB</u> | <u>228.9M</u> | **1.63** | **5.93 / 3.30** |
| **`PicoCC` (Ours)** | **149 KiB / 37 KiB** | **28.7M** | <u>3.26</u> | <u>8.34 / 5.68</u> |

- **Zero-Calibration Per-Channel INT8 PTQ (`37 KiB` weights)**: Cube+ `1.68°`, NUS-8 `2.30°`, Shi-Gehler `2.33°`, Raw `CMS-Δu'v'` `6.79`, Res `CMS-Δu'v'` `5.86`.

<details>
<summary><strong>Paired-Bootstrap 95% CIs (10,000 Draws) & Full Angular Error Quantiles</strong></summary>

#### Paired-Bootstrap Gains (`Δ [95% CI]`, 10,000 Draws)

| Metric | `PicoCC` vs. CCMNet | `PicoCC` vs. HybridCC |
| :--- | :--- | :--- |
| **Cube+ (°)** | **`-0.0536`** `[-0.1053, -0.0039]` | `-0.0051` `[-0.0665, +0.0557]` |
| **NUS-8 (°)** | `-0.0552` `[-0.1282, +0.0143]` | `-0.0004` `[-0.0667, +0.0661]` |
| **Shi-Gehler (°)** | `-0.0658` `[-0.2478, +0.1142]` | `+0.1307` `[-0.0082, +0.2757]` |
| **Raw CMS-Δu'v' (×10³)** | **`-3.5797`** `[-3.9745, -3.1869]` | **`-3.3273`** `[-3.6984, -2.9403]` |
| **TCC Var (°²)** | **`-2.9881`** `[-6.8717, -0.1414]` | **`-2.1022`** `[-4.2857, -0.0302]` |
| **TCC Step (°)** | `-0.0074` `[-0.1639, +0.1558]` | **`-0.7672`** `[-1.1534, -0.4458]` |

*(Bold deltas denote 95% confidence intervals strictly below zero. Complete JSON reports are archived in [`results/`](results/).)*

<p align="center">
  <img src="assets/figures/fig_supp_bootstrap_forest.png" alt="Paired-Bootstrap 95% CI Forest Plot" width="100%">
</p>

#### Full Angular Error Quantile Breakdown of `PicoCC`

| Benchmark | Images | Mean (°) | Median (°) | Tri-mean (°) | Best 25% (°) | Worst 25% (°) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cube+** | 1,707 | 1.6229 | 1.1575 | 1.2469 | 0.3766 | 3.6977 |
| **NUS-8** | 1,736 | 2.2619 | 1.8174 | 1.9152 | 0.6334 | 4.6611 |
| **Shi-Gehler** | 568 | 2.3408 | 1.4877 | 1.6454 | 0.5724 | 5.5676 |

</details>

---

## Qualitative Visual Comparisons

### Cross-Module Color Consistency on Matched NUS-8 Multi-Camera Scenes

Left: white-balanced renderings across 4 representative camera modules (DNG ColorMatrix inversion + D65 adaptation). Right: device-independent CIE 1976 $(u', v')$ scatter across all 7–8 cameras in each scene (solid markers = 4 shown cameras; translucent markers = remaining cameras; legend = Raw `CMS-Δu'v'` $\times 10^{-3}$).

<p align="center">
  <img src="assets/figures/fig3_qualitative_cms.png" alt="Qualitative Multi-Camera Consistency on NUS-8" width="96%">
</p>

### Video Temporal Stability on TCC Sequences

Top: frame previews; middle: adjacent-frame angular step $\Delta\theta_t$; bottom: 2D log-chroma $(u, v)$ trajectories. `PicoCC` avoids HybridCC's frame-to-frame spikes and CCMNet's intra-video drift without any temporal state.

<p align="center">
  <img src="assets/figures/fig4_qualitative_tcc.png" alt="Video Temporal Stability on TCC" width="90%">
</p>

---

## Architecture & Self-Bootstrapped Compression Pipeline

`PicoCC` fuses a half-resolution (`32×32`) **CCM-conditioned log-chroma histogram branch** (`15.17K` params, `10.06M` FLOPs) with a `144×144` **micro spatial context branch** (`22.97K` params, `18.66M` FLOPs) via **precision-weighted Planckian-envelope fusion**, totaling **38,142 parameters** and **28.72M FLOPs**:

<p align="center">
  <img src="assets/figures/fig2_architecture.jpg" alt="PicoCC Architecture Overview" width="92%">
</p>

### Zero-External-Teacher Two-Phase Pipeline ([`scripts/train_picocc.py`](scripts/train_picocc.py))

1. **Stage-1A (`111K`) — Low-Entropy Self-Anchor**: Trains `SpatialLocusMiniCCMNet(width=24)` with angular error + sharp low-entropy GT heatmap supervision (`σ = 0.75`).
2. **Stage-1B (`25.6K`) — Stabilized Histogram Core**: Trains `TinyUNet(d2, w=16)` with donor/crop/edge/JS stability losses, real-only anchoring from Stage-1A, and native anchor + EMA selection.
3. **Stage-2 Internal Spatial Teacher (`253K`)**: Freezes Stage-1B and attaches `SpatialContextEncoder` to learn full spatial context representations.
4. **Stage-2 High-Res Micro Teacher (`48.5K`, `384×384`, `201.9M` FLOPs)**: Trains `MicroSpatialEncoder(e3)` via structural distillation with Mean-Teacher EMA (`decay = 0.998`).
5. **Stage-1B-Compact (`15.17K`, `10.06M` FLOPs @ `32×32`)**: 3-view pure functional cloning of Stage-1B into a half-resolution depthwise-separable `dw_sep_64_d01` histogram network.
6. **Stage-2 `<30M` Spatial Cloning & 50/50 Model Soup (`22.97K`, `18.66M` FLOPs @ `144×144`)**: Trains two complementary `L2-SP` clones (live-BN backbone recalibrated + frozen-BN all-spatial recalibrated) and merges them via an equal-weight **50/50 Model Soup** into the final **`PicoCC`** (`28.72M` FLOPs).

---

## Pretrained Models

Pretrained `PicoCC` checkpoints, archived predictions, and SHA-256 verification manifests for all three cross-camera leave-one-dataset-out benchmarks are included directly in [`models/picocc/`](models/picocc/):

| Model | Deployed Size | Checkpoints Included |
| :--- | :--- | :--- |
| **`PicoCC`** | `38,142` params (`149 KiB` FP32) · `28.72M` FLOPs | `models/picocc/{cube_plus, nus8, gehler_shi}/selected.pth` |

---

## Installation

```bash
# Python >= 3.10 and PyTorch >= 2.4 are required
pip install -e .

# Optional: install test dependencies
pip install -e ".[dev]"
```

---

## Quick Start

### 1. Fast 7-Metric Evaluation (No GPU Required)

```bash
PYTHONPATH=. python scripts/evaluate.py
```

### 2. Direct Inference & Bit-Exact Verification

```bash
# Verify PicoCC (38.1K, 28.72M FLOPs) on Cube+ and TCC temporal stability
PYTHONPATH=. python scripts/infer.py --task cube_plus --tcc --verify

# Verify PicoCC across Cube+, NUS-8 (+ CMS-Δu'v'), Shi-Gehler, and TCC
PYTHONPATH=. python scripts/infer.py --task all --tcc --verify
```

### 3. Python Inference API

```python
import torch
from picocc import load_picocc_model

# Load pretrained PicoCC
runner = load_picocc_model(task="cube_plus")
print(f"Deployed parameters: {runner.num_parameters:,}")  # 38,142 (28.72M FLOPs)

# 1) Direct tensor inference on linear [0, 1] RGB images (B, 3, H, W) + camera CCMs (B, 9)
image_rgb = torch.rand(1, 3, 256, 256)
cm1 = torch.eye(3).reshape(1, 9)
cm2 = torch.eye(3).reshape(1, 9)
illuminant_rgb = runner.predict_tensor(image_rgb, cm1, cm2)

# 2) Frozen holdout benchmark evaluation
preds, holdout_metrics = runner.evaluate_holdout()
```

### 4. Training from Scratch

```bash
PYTHONPATH=. python scripts/train_picocc.py --tasks cube_plus nus8 gehler_shi
```

### 5. Unit Tests

```bash
PYTHONPATH=. PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/
```

---

## Repository Structure

```text
PicoCC/
├── assets/figures/           # High-res PNG/JPG paper figures rendered directly in this README
├── picocc/                   # High-level PicoCC anchor & inference API (load_picocc_model)
├── colornet/                 # Histograms, cross-camera augmentation, TinyUNet, CMS-Δu'v' & Mean-Teacher trainer
├── configs/                  # Standalone inference configs, base templates, cross-camera & TCC manifests
├── models/
│   └── picocc/               # Pretrained 38,142-param (28.72M FLOPs) weights & archived predictions
├── results/                  # Full 7-metric paired-bootstrap JSON reports, FLOPs & summary markdown
├── scripts/
│   ├── evaluate.py           # Fast 7-metric summary from archived predictions (CPU-friendly)
│   ├── infer.py              # Live inference & bit-exact verification against archived predictions
│   └── train_picocc.py       # End-to-end training & compression reproduction pipeline
└── tests/                    # Protocol, workflow, cross-module (CMS-Δu'v'), and TCC unit tests
```

---

## Acknowledgements & Baselines

This repository includes upstream reference implementations and evaluation protocols for fair, reproducible comparison against:

- **CCMNet** — Dongyoung Kim, Mahmoud Afifi, Dongyun Kim, Michael S. Brown, and Seon Joo Kim, *"CCMNet: Leveraging Calibrated Color Correction Matrices for Cross-Camera Color Constancy"*, ICCV 2025 ([`DY112/CCMNet`](https://github.com/DY112/CCMNet)). See [`colornet/vendor/ccmnet_native/UPSTREAM.md`](colornet/vendor/ccmnet_native/UPSTREAM.md) for provenance and CC BY-NC 4.0 license details.
- **HybridCC** — Oguzhan Ulucan, Diclehan Ulucan, and Marc Ebner, *"Multi-Block-Attention-based Color Constancy"*, ECCV 2026 ([`OguzhanUlucan/HybridCC`](https://github.com/OguzhanUlucan/HybridCC)). See [`colornet/hybridcc/UPSTREAM.md`](colornet/hybridcc/UPSTREAM.md) for provenance and CC BY-NC 4.0 license details.
