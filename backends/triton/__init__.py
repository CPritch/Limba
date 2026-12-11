"""Limba Python backends (Reference PyTorch + optional Fused Triton GPU)."""

from .limba_torch import LIMBA_MAX_M, LimbaConfig, LimbaTorch

try:
    from .limba_triton import LimbaTriton
except ImportError:
    LimbaTriton = None  # type: ignore[assignment,misc]

__all__ = ["LIMBA_MAX_M", "LimbaConfig", "LimbaTorch", "LimbaTriton"]
