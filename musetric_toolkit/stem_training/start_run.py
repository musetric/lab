from __future__ import annotations

import argparse
import importlib.util
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path
from typing import IO

from musetric_toolkit.stem_training.manifest import say

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "musetric_toolkit.stem_training"
LOCK, OUTPUT = "running.lock", "output.log"
LOOK_S, BEGINS_IN_S = 0.2, 60
NICE = 10
BELOW_NORMAL, NO_WINDOW, NEW_GROUP, OUT_OF_THE_JOB = (
    0x4000,
    0x08000000,
    0x200,
    0x01000000,
)


def full_name(module: str) -> str:
    return module if "." in module else f"{PACKAGE}.{module}"


def command_of_module(module: str, *arguments: str) -> list[str]:
    return [sys.executable, "-P", "-X", "utf8", "-m", full_name(module), *arguments]


def surroundings(code: Path = ROOT) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(code)}


def held(file: IO) -> bool:
    file.seek(0)
    try:
        if sys.platform == "win32":
            import msvcrt  # noqa: PLC0415

            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def is_running(run: Path) -> bool:
    if not (run / LOCK).exists():
        return False
    with (run / LOCK).open("a+b") as file:
        return not held(file)


def inside(run: Path, module: str, arguments: list[str]) -> None:
    with (run / LOCK).open("a+b") as file:
        if not held(file):
            raise SystemExit(f"{run} is run by another process")
        if sys.platform != "win32":
            os.nice(NICE)
        sys.argv = [module, *arguments]
        runpy.run_module(full_name(module), run_name="__main__", alter_sys=True)


def detached(command: list[str], output: IO) -> subprocess.Popen:
    given = {
        "stdout": output,
        "stderr": output,
        "stdin": subprocess.DEVNULL,
        "env": surroundings(),
    }
    if sys.platform != "win32":
        return subprocess.Popen(command, start_new_session=True, **given)  # noqa: S603
    flags = BELOW_NORMAL | NO_WINDOW | NEW_GROUP
    try:
        return subprocess.Popen(  # noqa: S603
            command, creationflags=flags | OUT_OF_THE_JOB, **given
        )  # noqa: RUF100, S603
    except PermissionError:
        say(
            "this terminal keeps its processes together: the run ends when it is closed"
        )
        return subprocess.Popen(command, creationflags=flags, **given)  # noqa: S603


def start(run: Path, module: str, arguments: list[str]) -> int:
    if importlib.util.find_spec(full_name(module)) is None:
        raise SystemExit(f"there is no module {full_name(module)}")
    run.mkdir(parents=True, exist_ok=True)
    if is_running(run):
        raise SystemExit(f"{run} is running already")
    with (run / OUTPUT).open("ab") as output:
        begun = detached(
            command_of_module(
                "start_run",
                str(run.resolve()),
                "--inside",
                "--module",
                module,
                "--",
                *arguments,
            ),
            output,
        )
    until = time.monotonic() + BEGINS_IN_S
    while begun.poll() is None and not is_running(run) and time.monotonic() < until:
        time.sleep(LOOK_S)
    if begun.poll():
        raise SystemExit(f"{module} ended with {begun.returncode}, see {run / OUTPUT}")
    return begun.pid


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Start a run that goes on without this terminal: hidden, below the usual"
            f" priority, with all it says added to {OUTPUT} in its folder. A second"
            " start of the same folder is refused while the first one lives."
        )
    )
    parser.add_argument("run", type=Path, help="folder of the run, outside git")
    parser.add_argument(
        "--module",
        default="train",
        help="a program of this folder, or the full name of a module",
    )
    parser.add_argument(
        "--with-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="whether the program is given the folder as its first argument",
    )
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "arguments", nargs="*", help="after --, the arguments of the program"
    )
    args = parser.parse_args(argv)
    if args.inside:
        inside(args.run, args.module, args.arguments)
        return
    first = [str(args.run.resolve())] if args.with_run else []
    pid = start(args.run, args.module, [*first, *args.arguments])
    say(f"started, process {pid}")


if __name__ == "__main__":
    main()
