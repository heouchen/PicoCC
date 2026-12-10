"""Explicit input contracts; importing the registry does not initialize CUDA."""

from dataclasses import asdict, dataclass
from importlib import import_module


@dataclass(frozen=True)
class ModelSpec:
    name: str
    module: str
    input_kind: str
    fingerprint: str
    histogram_channels: int
    supports_heatmap_loss: bool
    implementation: str

    def to_dict(self):
        return asdict(self)


_SPECS = {
    "ccmnet": ModelSpec(
        "ccmnet",
        "colornet.models.ccmnet",
        "histogram",
        "blackbody",
        2,
        True,
        "official_2c388a212dd7818501f34c5857c010b646fa4356",
    ),
    "tinyunet": ModelSpec(
        "tinyunet",
        "colornet.models.tinyunet",
        "histogram",
        "colorchecker_illuminants",
        4,
        True,
        "local_depth2_width8",
    ),
    "hybridcc": ModelSpec(
        "hybridcc",
        "colornet.models.hybridcc",
        "rgb",
        "none",
        0,
        False,
        "official_324f992867d413d437e6a1c00fb10e3758495100",
    ),
}
MODEL_ARCHITECTURES = tuple(_SPECS)


def get_model_spec(name):
    # The historical spelling remains an input alias, not a fourth architecture.
    name = "tinyunet" if name == "unet" else name
    try:
        return _SPECS[name]
    except KeyError as error:
        raise ValueError(
            f"Unsupported architecture {name!r}; choose {MODEL_ARCHITECTURES}"
        ) from error


def build_model(name, *, device, **kwargs):
    spec = get_model_spec(name)
    return import_module(spec.module).build(device=device, **kwargs)
