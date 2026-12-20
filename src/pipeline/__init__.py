"""
Bauhinia-4B Pipeline Package (`src/pipeline`).

Enforces D:\\Dev\\3dcon\\.cache environment boundaries for the 3-runtime bridge
(3dgs_py312, base, Blender 5.3.1) and lazily exports streaming, canonicalization,
metrics, multi-format export, and Blender GTA 5-pillar audit utilities so this
package is safely importable from any of the 3 runtimes.
"""
from __future__ import annotations

import ctypes
import importlib
import os
from pathlib import Path

PROJECT_ROOT = Path(r"D:\Dev\3dcon")
CACHE_ROOT = PROJECT_ROOT / ".cache"

PYTHON_3DGS = Path(r"C:\Users\admin\.conda\envs\3dgs_py312\python.exe")
PYTHON_BASE = Path(r"C:\ProgramData\miniconda3\python.exe")
BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
IFC_DEPS_DIR = Path(r"D:\Dev\bim\MFS_Rebuild\work\deps")

SKILL_SCRIPTS_DIR = Path(r"C:\Users\admin\.codex\skills\architectural-3d-reconstruction\scripts")
VALIDATE_GTA_SCRIPT = SKILL_SCRIPTS_DIR / "validate_gta_standards.py"
PACK_3MF_SCRIPT = SKILL_SCRIPTS_DIR / "pack_multicolor_3mf.py"


def ensure_d_cache_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Ensure TMP/TEMP/PIP_CACHE_DIR/TORCH_HOME/HF_HOME point under D:\\Dev\\3dcon\\.cache."""
    tmp_dir = CACHE_ROOT / "tmp"
    pip_dir = CACHE_ROOT / "pip"
    torch_dir = CACHE_ROOT / "torch"
    hf_dir = CACHE_ROOT / "hf"
    for d in (CACHE_ROOT, tmp_dir, pip_dir, torch_dir, hf_dir):
        d.mkdir(parents=True, exist_ok=True)

    target = env if env is not None else os.environ
    target["TMP"] = str(tmp_dir)
    target["TEMP"] = str(tmp_dir)
    target["PIP_CACHE_DIR"] = str(pip_dir)
    target["TORCH_HOME"] = str(torch_dir)
    target["HF_HOME"] = str(hf_dir)
    return target


ensure_d_cache_env()


from ctypes import wintypes


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _query_process_memory_counters() -> _PROCESS_MEMORY_COUNTERS_EX | None:
    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    fn = getattr(k32, "K32GetProcessMemoryInfo", None)
    if fn is None:
        fn = ctypes.windll.psapi.GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    fn.restype = wintypes.BOOL

    pmc = _PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
    handle = k32.GetCurrentProcess()
    if fn(handle, ctypes.byref(pmc), pmc.cb):
        return pmc
    return None


def get_peak_rss_bytes() -> int:
    """Return process peak working set (RSS) in bytes on Windows without external psutil."""
    pmc = _query_process_memory_counters()
    return int(pmc.PeakWorkingSetSize) if pmc is not None else 0


def get_current_rss_bytes() -> int:
    """Return current working set (RSS) in bytes on Windows."""
    pmc = _query_process_memory_counters()
    return int(pmc.WorkingSetSize) if pmc is not None else 0


_LAZY_EXPORTS = {
    "stream_pointcloud": (".ingest", "stream_pointcloud"),
    "adaptive_voxel_pitch": (".ingest", "adaptive_voxel_pitch"),
    "get_pointcloud_metadata": (".ingest", "get_pointcloud_metadata"),
    "subsample_pointcloud": (".ingest", "subsample_pointcloud"),
    "canonicalize_pointcloud": (".canonicalize", "canonicalize_pointcloud"),
    "render_top_ortho": (".canonicalize", "render_top_ortho"),
    "render_facade_slab": (".canonicalize", "render_facade_slab"),
    "save_canonical_orthos": (".canonicalize", "save_canonical_orthos"),
    "evaluate_reconstruction": (".metrics", "evaluate_reconstruction"),
    "run_open3d_baselines": (".metrics", "run_open3d_baselines"),
    "BauhiniaBundle": (".exporters", "BauhiniaBundle"),
    "export_all_formats": (".exporters", "export_all_formats"),
    "run_blender_gta_audit": (".blender_gta_audit", "run_blender_gta_audit"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PROJECT_ROOT",
    "CACHE_ROOT",
    "PYTHON_3DGS",
    "PYTHON_BASE",
    "BLENDER_EXE",
    "IFC_DEPS_DIR",
    "VALIDATE_GTA_SCRIPT",
    "PACK_3MF_SCRIPT",
    "ensure_d_cache_env",
    "get_peak_rss_bytes",
    "get_current_rss_bytes",
    *_LAZY_EXPORTS.keys(),
]
