The file `official.py` is copied byte for byte from
https://github.com/OguzhanUlucan/HybridCC/blob/324f992867d413d437e6a1c00fb10e3758495100/cc/model/hybridcc.py.

Copyright (c) 2026 Oguzhan Ulucan, Diclehan Ulucan, and Marc Ebner.
The upstream file is licensed under CC BY-NC 4.0, as stated in its header.
The original project license is available at
https://github.com/OguzhanUlucan/HybridCC/blob/324f992867d413d437e6a1c00fb10e3758495100/LICENSE.
Changes belong in separate files so the reference stays verifiable.

Reference construction uses the upstream `configs/train.yaml` model settings:
block=32, exit_layer=8, backbone_encoder_dim=64, stat_encoder_dim=64,
cp_hidden=64, two mixing blocks, two attention heads. The complete model has
280,457 parameters including all frozen parameters. ImageNet initialization
does not alter this count.
