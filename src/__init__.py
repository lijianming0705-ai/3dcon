"""Bauhinia-4B: Scarcity-Aware 4B Collaborative Distillation & Multi-Path Self-Enhancing 3D Reconstruction."""

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHE_ROOT = _REPO_ROOT / ".cache"

for _env_key, _sub in (
    ("TMP", "tmp"),
    ("TEMP", "tmp"),
    ("PIP_CACHE_DIR", "pip"),
    ("TORCH_HOME", "torch"),
    ("HF_HOME", "hf"),
):
    os.environ.setdefault(_env_key, str(_CACHE_ROOT / _sub))

__all__ = ["__version__"]
__version__ = "0.1.0"
