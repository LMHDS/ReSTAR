"""Compatibility namespace for the vendored InfinityStar model."""
from pathlib import Path
__path__ = [str(Path(__file__).resolve().parents[1] / "models/infinitystar/infinity")]
