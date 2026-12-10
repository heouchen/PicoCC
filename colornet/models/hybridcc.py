"""Unmodified official HybridCC; experimental attention replacements are excluded."""

from colornet.hybridcc.official import HYBRID as HybridCC


def build(*, device, **kwargs):
    defaults = {"pretrained": False, "sat_thresh": 0.97, "mix_dropout": 0.1}
    defaults.update(kwargs)
    return HybridCC(**defaults).to(device)
