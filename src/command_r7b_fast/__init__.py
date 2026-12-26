"""Extreme Apple Silicon MLX & Metal inference engine for Cohere Command R7B Arabic."""

from .engine import CommandR7BEngine, FastCohere2Model, GenerationResult

__all__ = ["CommandR7BEngine", "FastCohere2Model", "GenerationResult"]
__version__ = "0.1.0"
