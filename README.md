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
- **Zero-Calibration Per-Channel INT8 PTQ (`37 KiB` weights)**: Cube+ `1.68°`, NUS-8 `2.30°`, Shi-Gehler `2.33°`, Raw `CMS-Δu'v'` `6.79`, Res `CMS-Δu'v'` `5.86`.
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
