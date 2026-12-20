"""Bauhinia-4B test suite package initialization.

Enforces D:\\Dev\\3dcon\\.cache environment variables before any test imports
torch, transformers, open3d, or tempfile consumers so C: is never written to.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(r"D:\Dev\3dcon")
CACHE_ROOT = REPO_ROOT / ".cache"
TMP_DIR = CACHE_ROOT / "tmp"
PIP_CACHE_DIR = CACHE_ROOT / "pip"
TORCH_HOME = CACHE_ROOT / "torch"
HF_HOME = CACHE_ROOT / "hf"


def enforce_d_drive_cache() -> None:
    """Force all temp/cache env vars and Python tempfile onto D:\\Dev\\3dcon\\.cache."""
    for d in (CACHE_ROOT, TMP_DIR, PIP_CACHE_DIR, TORCH_HOME, HF_HOME):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["TMP"] = str(TMP_DIR)
    os.environ["TEMP"] = str(TMP_DIR)
    os.environ["TMPDIR"] = str(TMP_DIR)
    os.environ["PIP_CACHE_DIR"] = str(PIP_CACHE_DIR)
    os.environ["TORCH_HOME"] = str(TORCH_HOME)
    os.environ["HF_HOME"] = str(HF_HOME)
    tempfile.tempdir = str(TMP_DIR)

    repo_str = str(REPO_ROOT)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)


enforce_d_drive_cache()


def has_module(name: str) -> bool:
    """Check module availability without importing heavy packages prematurely."""
    return importlib.util.find_spec(name) is not None


class _ProcessMemoryCounters(ctypes.Structure):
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
    ]


def get_peak_rss_gb() -> float:
    """Return current process Peak Working Set (RSS) in GiB on Windows."""
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = _ProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(_ProcessMemoryCounters)
    ok = k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    if not ok:
        raise OSError("K32GetProcessMemoryInfo failed")
    return pmc.PeakWorkingSetSize / (1024.0**3)
