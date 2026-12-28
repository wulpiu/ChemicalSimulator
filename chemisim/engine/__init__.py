"""Вычислительное ядро: SoA-состояния, JIT-ядра, Верле, spatial hash, LOD."""
from . import soa, kernels, world, reactions, lods
from .world import World
from .lods import LODManager, Mode

__all__ = ["World", "LODManager", "Mode", "soa", "kernels", "world",
           "reactions", "lods"]
