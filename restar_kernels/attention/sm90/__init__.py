# ReSTAR contributors modified this Sol-Attention file to export the dynamic SM90 kernel builder.
"""Hopper backend."""

from .kernel import make_dynamic_kernel, make_kernel

__all__ = ["make_dynamic_kernel", "make_kernel"]
