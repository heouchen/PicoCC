# PicoCC: Ultra-Lightweight Cross-Camera Color Constancy

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c" alt="PyTorch 2.4+">
  <img src="https://img.shields.io/badge/Params-38.1K-brightgreen" alt="38.1K Params">
  <img src="https://img.shields.io/badge/FLOPs-28.72M%20(14.36M%20MACs)-blueviolet" alt="28.72M FLOPs">
  <img src="https://img.shields.io/badge/Benchmarks-Cube%2B%20%7C%20NUS--8%20%7C%20Shi--Gehler%20%7C%20TCC-orange" alt="Benchmarks">
</p>

**PicoCC** is an **ultra-lightweight cross-camera color constancy (illuminant estimation)** framework designed for real-world ISP and multi-camera deployment. With only **38,142 parameters** and **28.72M FLOPs** (`14.36M` MACs), **PicoCC** simultaneously delivers strong cross-camera angular accuracy, dramatically improved **cross-module chromaticity consistency (`CMS-Δu'v'`)**, and **rock-solid video temporal stability (`TCC`)** at a fraction of the compute budget of **CCMNet** and **HybridCC**.

---

## Why PicoCC?

Existing cross-camera color constancy models face an acute trade-off between **compute cost**, **cross-camera consistency**, and **video stability**:

- **Official CCMNet** (*ICCV 2025*, `942.5K` params, `551.00M` FLOPs) generalizes to unseen sensors using ISP Color Correction Matrices (CCMs), but its heavy footprint limits on-device deployment and it exhibits substantial cross-module chromaticity drift (`CMS-Δu'v' = 10.37 × 10⁻³`) and intra-video variance (`TCC Var = 5.17°²`).
- **Official HybridCC** (*ECCV 2026*, `280.5K` params, `228.85M` FLOPs) reduces parameter count via MobileNetV3-Small + multi-block self-attention and improves single-frame accuracy, yet still requires **8.0× more FLOPs** than `PicoCC`, shows high cross-camera color shift (`10.12 × 10⁻³`), and suffers from pronounced frame-to-frame video flicker (`TCC Step = 1.75°`, `TCC Var = 4.28°²`).

**PicoCC (`38.1K` params / `28.72M` FLOPs) resolves this trade-off:**

| Dimension | `PicoCC` Advantage |
| :--- | :--- |
| **Parameter Efficiency** | **24.7× smaller** than CCMNet (`4.05%`) · **7.4× smaller** than HybridCC (`13.60%`) |
| **Compute Efficiency** | **19.2× fewer FLOPs** than CCMNet (`5.21%`) · **8.0× fewer FLOPs** than HybridCC (`12.55%`) |
| **Cross-Module Consistency** | **-34.5%** `CMS-Δu'v'` vs CCMNet (`6.79` vs `10.37`) · **-32.9%** vs HybridCC (`10.12`) |
| **Video Temporal Stability** | **-57.8%** `TCC Var` vs CCMNet (`2.18` vs `5.17`) · **-49.1%** `TCC Var` & **-43.8%** `TCC Step` vs HybridCC |
| **Overall 7-Metric Score** | **7/7 full sweep vs CCMNet** · **6/7 wins vs both CCMNet & HybridCC** |

---

## Main Results

All models are evaluated under the unified `all_calibrated_modules` protocol (`seed=42`) with **10,000-draw paired bootstrap** significance testing. Lower is better (`↓`) for every metric.

### 1. Seven-Metric Comparison vs. Official CCMNet & HybridCC

| Model | Params ↓ | FLOPs ↓ | Cube+ (°) ↓ | NUS-8 (°) ↓ | Shi-Gehler (°) ↓ | CMS-Δu'v' (×10³) ↓ | TCC Var (°²) ↓ | TCC Step (°) ↓ | Wins vs Both |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`PicoCC`** | **38,142** | **28.72M** | **1.6229** | **2.2619** | 2.3408 | **6.7901** | **2.1784** | **0.9837** | **6/7** *(7/7 vs CCMNet)* |
| *Official CCMNet* | 942,487 | 551.00M | 1.6765 | 2.3171 | 2.4066 | 10.3698 | 5.1665 | 0.9911 | — |
| *Official HybridCC* | 280,457 | 228.85M | 1.6280 | 2.2623 | **2.2101** | 10.1174 | 4.2806 | 1.7509 | — |

### 2. Paired-Bootstrap Gains (`Δ [95% CI]`, 10,000 Draws)

| Metric | `PicoCC` vs CCMNet | `PicoCC` vs HybridCC |
| :--- | :--- | :--- |
| **Cube+ (°)** | **`-0.0536`** `[-0.1053, -0.0039]` | `-0.0051` `[-0.0665, +0.0557]` |
| **NUS-8 (°)** | `-0.0552` `[-0.1282, +0.0143]` | `-0.0004` `[-0.0667, +0.0661]` |
| **Shi-Gehler (°)** | `-0.0658` `[-0.2478, +0.1142]` | `+0.1307` `[-0.0082, +0.2757]` |
| **CMS-Δu'v' (×10³)** | **`-3.5797`** `[-3.9745, -3.1869]` | **`-3.3273`** `[-3.6984, -2.9403]` |
| **TCC Var (°²)** | **`-2.9881`** `[-6.8717, -0.1414]` | **`-2.1022`** `[-4.2857, -0.0302]` |
| **TCC Step (°)** | `-0.0074` `[-0.1639, +0.1558]` | **`-0.7672`** `[-1.1534, -0.4458]` |
| **Deployed Params** | **`-904,345`** (`4.05%`) | **`-242,315`** (`13.60%`) |

*(Bold deltas denote 95% confidence intervals strictly below zero. Complete JSON reports are archived in [`results/`](results/).)*

<details>
<summary><strong>Full Angular Error Breakdown (Mean / Median / Tri-mean / Best 25% / Worst 25%)</strong></summary>

| Benchmark | Images | Mean (°) | Median (°) | Tri-mean (°) | Best 25% (°) | Worst 25% (°) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cube+** | 1,707 | 1.6229 | 1.1575 | 1.2469 | 0.3766 | 3.6977 |
| **NUS-8** | 1,736 | 2.2619 | 1.8174 | 1.9152 | 0.6334 | 4.6611 |
| **Shi-Gehler** | 568 | 2.3408 | 1.4877 | 1.6454 | 0.5724 | 5.5676 |

</details>

> **Evaluation Protocols**:
> - **FLOPs / MACs**: Measured per single-image forward pass using `torch.utils.flop_counter.FlopCounterMode` at each model's native deployment resolution (`14.36M` MACs / `28.72M` FLOPs for `PicoCC`: `10.06M` histogram + `18.66M` spatial).
> - **Cross-Module Consistency (`CMS-Δu'v' × 10³`)**: Computed via `colornet.cross_module.compute_cms_duv` over the 252 frozen multi-camera NUS-8 scenes (`1,672` images in `configs/nus8_cross_camera_scenes.json`).
> - **Video Temporal Stability (`TCC`)**: Evaluated on `27` frozen videos (`224` frames, `197` adjacent pairs) strictly under a **temporal-stability-only** protocol (intra-sequence direction variance and adjacent-frame angular step); TCC illuminant ground truth is never read.

---

## Architecture & Training Pipeline

`PicoCC` fuses a compact **CCM-conditioned log-chroma histogram branch** with an unpruned **micro spatial context branch**, reaching **38,142 parameters** and **28.72M FLOPs**:

```mermaid
flowchart LR
    A["Linear RAW Image + Camera CCMs (CM1, CM2)"] --> B["Half-Res 32x32 Histogram Branch<br/>dw_sep_64_d01 TinyUNet<br/>15.17K params · 10.06M FLOPs"]
    A --> C["144x144 Spatial Branch<br/>MicroSpatialEncoder (exit=3)<br/>22.97K params · 18.66M FLOPs"]
    B --> D["Precision-Weighted Chromaticity Fusion"]
    C --> D
    D --> E["Estimated Illuminant RGB<br/>Total: 38,142 params · 28.72M FLOPs"]
```

### Multi-Stage Compression & Stabilization Pipeline

[`scripts/train_picocc.py`](scripts/train_picocc.py) executes a self-contained **6-stage training and compression pipeline**:

1. **Stage-1A (`111K`) — Low-Entropy Anchor**: Trains `SpatialLocusMiniCCMNet(width=24)` with angular error + sharp low-entropy GT heatmap supervision (`σ = 0.75`).
2. **Stage-1B (`25.6K`) — Stable Histogram Core**: Trains `TinyUNet(d2, w=16)` with donor/crop/edge/JS stability losses, real-only anchoring from Stage-1A, and native anchor + EMA selection.
3. **Stage-2 Intermediate Spatial Model (`253K`)**: Freezes Stage-1B and attaches `SpatialContextEncoder` to learn full spatial context representations.
4. **Stage-2 High-Res Spatial Model (`48.5K`, `384×384`)**: Trains `MicroSpatialEncoder(e3)` via bias-free structural distillation with Mean-Teacher EMA (`decay = 0.998`).
5. **Stage-1B-Compact (`15.17K`, `10.06M` FLOPs @ `32×32`)**: 3-view pure functional cloning of Stage-1B into a half-resolution depthwise-separable `dw_sep_64_d01` histogram network.
6. **Stage-2 `<30M` Spatial Cloning & 50/50 Model Soup (`22.97K`, `18.66M` FLOPs @ `144×144`)**: Trains two complementary `L2-SP` clones (live-BN backbone recalibrated + frozen-BN all-spatial recalibrated) and merges them via a canonical equal-weight **50/50 Model Soup** into the final **`PicoCC`** (`28.72M` FLOPs).

---

## Pretrained Models

Pretrained `PicoCC` checkpoints, archived predictions, and SHA-256 verification manifests for all three cross-camera leave-one-dataset-out benchmarks are included directly in [`models/picocc/`](models/picocc/):

| Model | Deployed Size | Checkpoints Included |
| :--- | :--- | :--- |
| **`PicoCC`** | `38,142` params · `28.72M` FLOPs | `models/picocc/{cube_plus, nus8, gehler_shi}/selected.pth` |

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

Recompute the 7-metric summary directly from the archived predictions and checkpoints:

```bash
PYTHONPATH=. python scripts/evaluate.py
```

### 2. Direct Inference & Bit-Exact Verification

Run live inference using the included pretrained weights and verify outputs against archived predictions (`predictions.csv` / `tcc_predictions.csv`):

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

Reproduce the full `PicoCC` pipeline end-to-end across all three benchmarks:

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
├── picocc/                   # High-level PicoCC anchor & inference API (load_picocc_model)
├── colornet/                 # Histograms, cross-camera augmentation, TinyUNet, CMS-Δu'v' & Mean-Teacher trainer
├── configs/                  # Standalone inference configs, base templates, cross-camera & TCC manifests
├── models/
│   └── picocc/               # Pretrained 38,142-param (28.72M FLOPs) weights & archived predictions
├── results/                  # Full 7-metric paired-bootstrap JSON reports, FLOPs & summary markdown
├── scripts/
│   ├── evaluate.py           # Fast 7-metric summary from archived predictions (CPU-friendly)
│   ├── infer.py              # Live inference & bit-exact verification against archived predictions
│   └── train_picocc.py # End-to-end training & compression reproduction pipeline
└── tests/                    # Protocol, workflow, cross-module (CMS-Δu'v'), and TCC unit tests
```

---

## Acknowledgements & Baselines

This repository includes upstream reference implementations and evaluation protocols for fair, reproducible comparison against:

- **CCMNet** — Dongyoung Kim, Mahmoud Afifi, Dongyun Kim, Michael S. Brown, and Seon Joo Kim, *"CCMNet: Leveraging Calibrated Color Correction Matrices for Cross-Camera Color Constancy"*, ICCV 2025 ([`DY112/CCMNet`](https://github.com/DY112/CCMNet)). See [`colornet/vendor/ccmnet_native/UPSTREAM.md`](colornet/vendor/ccmnet_native/UPSTREAM.md) for provenance and CC BY-NC 4.0 license details.
- **HybridCC** — Oguzhan Ulucan, Diclehan Ulucan, and Marc Ebner, *"Multi-Block-Attention-based Color Constancy"*, ECCV 2026 ([`OguzhanUlucan/HybridCC`](https://github.com/OguzhanUlucan/HybridCC)). See [`colornet/hybridcc/UPSTREAM.md`](colornet/hybridcc/UPSTREAM.md) for provenance and CC BY-NC 4.0 license details.
