from __future__ import annotations

import ctypes
import os
import sys
import time

from musetric_toolkit.stem_training.manifest import DATA

OUT = DATA / "first-training" / "markers"
MOVES = OUT / "solo-moves.jsonl"
MEMORY_GIB, MEMORY_LOOK_S = (10, 30)


def memory() -> dict[str, dict[str, float]]:
    if sys.platform != "win32":
        free = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        return {"physical": {"free": free, "ours": 0.0}}
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.K32GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    )
    whole, ours = ((ctypes.c_uint64 * 8)(64), (ctypes.c_uint64 * 9)(72))
    if not kernel.GlobalMemoryStatusEx(whole) or not kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ours, 72
    ):
        raise ctypes.WinError()
    places = {
        "physical": (whole[2], ours[2], ours[1]),
        "commit": (whole[4], ours[7], ours[8]),
    }
    return {
        name: {
            what: size / 2**30
            for what, size in zip(("free", "ours", "peak"), sizes, strict=False)
        }
        for name, sizes in places.items()
    }


def enough(told: dict[str, dict[str, float]]) -> bool:
    return all(place["free"] + place["ours"] >= MEMORY_GIB for place in told.values())


def wait_for_memory(until: float) -> None:
    while not enough(memory()) and time.monotonic() < until:
        time.sleep(MEMORY_LOOK_S)
