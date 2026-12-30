from __future__ import annotations

import argparse
import ctypes
import subprocess
import time

from musetric_toolkit.stem_training.manifest import say

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOOK_SECONDS = 20
CONTEXT_GIB, GROWTH_GIB, SPARE_GIB = (0.4, 0.25, 2.5)


def free_gib() -> float:
    asked = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    told = subprocess.run(  # noqa: S603
        asked,
        capture_output=True,
        text=True,
        check=True,
        creationflags=CREATE_NO_WINDOW,
    ).stdout
    return float(told.split()[0]) / 1024


def promised_gib() -> float:
    told = (ctypes.c_uint64 * 8)(64)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(told):
        raise ctypes.WinError()
    return told[4] / 2**30


def beside(most_gib: float) -> float:
    return most_gib + CONTEXT_GIB + GROWTH_GIB + SPARE_GIB


def waited_for(need: float, seconds: float) -> tuple[bool, float]:
    until = time.monotonic() + seconds
    while (free := free_gib()) < need and time.monotonic() < until:
        time.sleep(LOOK_SECONDS)
    return (free >= need, round(free, 1))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Is there room on the card, which others use too? "
            "Looks until the memory asked for is free, prints "
            "what is free, and ends with 1 if it is still short "
            "when the time is up."
        ),
        epilog=f"A job beside a training starts only if "
        f"{SPARE_GIB:g} GiB stay free with both at their highest: beside() adds to the most the job may take {CONTEXT_GIB:g} for the driver and {GROWTH_GIB:g} by which a training still grows. On 2026-12-28 a training and a trial fell together in the driver when 1 GiB was left.",  # noqa: E501
    )
    parser.add_argument("need", type=float, help="GiB that have to be free")
    parser.add_argument(
        "--wait", type=float, default=600, help="seconds to go on looking"
    )
    args = parser.parse_args(argv)
    ready, free = waited_for(args.need, args.wait)
    say(
        f"{time.strftime('%H:%M:%S')} {free} GiB free, {args.need:g} asked: {('go' if ready else 'too little')}",  # noqa: E501
        flush=True,
    )
    raise SystemExit(0 if ready else 1)


if __name__ == "__main__":
    main()
