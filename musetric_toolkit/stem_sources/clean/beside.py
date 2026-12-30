from __future__ import annotations

import ctypes
import os

THREADS, IDLE_CLASS, BELOW_NORMAL_CLASS, LEAST_COMMIT_GB = (4, 64, 16384, 6.0)


class MemoryState(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        *(
            (name, ctypes.c_uint64)
            for name in (
                "ram",
                "ram_free",
                "commit",
                "commit_free",
                "space",
                "space_free",
                "extended",
            )
        ),
    ]


def free_commit_gb() -> float:
    state = MemoryState(size=ctypes.sizeof(MemoryState))
    if not ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(
        ctypes.byref(state)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return state.commit_free / 2**30


def give_way(priority: int = IDLE_CLASS, least_gb: float = LEAST_COMMIT_GB) -> None:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), priority):
        raise ctypes.WinError(ctypes.get_last_error())
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(THREADS)
    if (free := free_commit_gb()) < least_gb:
        raise SystemExit(
            f"only {free:.1f} GB of commit are free, {least_gb:g} are asked: not started"  # noqa: E501
        )
