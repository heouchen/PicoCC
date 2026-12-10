"""The three supported architecture families, with lazy construction."""

from .registry import MODEL_ARCHITECTURES, build_model, get_model_spec

__all__ = ["MODEL_ARCHITECTURES", "build_model", "get_model_spec"]
