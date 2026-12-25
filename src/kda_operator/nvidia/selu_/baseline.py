"""Expose the timed PyTorch reference from the original CUDA harness."""

from .references.pytorch.oracle import run

__all__ = ["run"]
