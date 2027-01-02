# ruff: noqa: S603, S607
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
from pathlib import Path

from musetric_toolkit.apple_devices.iphone.runner_channel import (
    DEV,
    DONE,
    Answer,
    Command,
    Runner,
    find_runner,
    hold,
    launch,
    locked_refusal,
    no_answer,
    refused,
    send,
    shot_path,
    show,
    usage,
)

USAGE = """\
drive.zsh start [SECONDS]                       the runner, for 3600 s, 21600 at most
drive.zsh stop
drive.zsh ping                                  which allowed app is in front
drive.zsh tree                                  labelled elements of the app in front
drive.zsh tap LABEL
drive.zsh tapAt X Y                             0 to 1 of the screen
drive.zsh press X Y SECONDS                     held without moving, 0.05 to 10 s
drive.zsh drag X1 Y1 X2 Y2 HOLD VELOCITY AFTER  hold, move, hold, lift
                                                slow|default|fast|points a second
drive.zsh pinch web|LABEL SCALE VELOCITY        apart: above 1 and 0; together: below
drive.zsh turn portrait|left|right              as if the phone were held that way
drive.zsh wait LABEL SECONDS                    until the label exists, 0.5 to 120 s
drive.zsh screenshot [NAME]
drive.zsh launch|activate BUNDLE_ID             Musetric Dev or the interrupter
"""
LAUNCHES = ("launch", "activate")
GESTURES = ("tap", "tapAt", "press", "drag", "pinch", "turn")
CHANNEL = (*GESTURES, "ping", "tree", "wait", "screenshot", "stop")
TEST = "only-testing:PhoneDriveUITests/Drive/testDrive"
NUMBER = re.compile(r"[0-9]+(\.[0-9]+)?")
LONGEST_START = 21600
LAUNCH_SECONDS = 20
KEEPER = Path(__file__).parents[1] / "keep" / "phone.zsh"


def wait_for(name: str, args: list[str]) -> float:
    places = {"press": [2], "drag": [4, 6], "wait": [len(args) - 1]}.get(name, [])
    held = [args[place] for place in places if 0 <= place < len(args)]
    return float(os.environ.get("DRIVE_TIMEOUT", "10")) + sum(
        float(seconds) for seconds in held if NUMBER.fullmatch(seconds)
    )


def start_refusal(runner: Runner, builds: list[Path]) -> Answer | None:
    if len(builds) != 1:
        return refused("no single build of drive; run build.zsh drive")
    if not (Path(os.environ["DEVICE_SIGNS"]) / "iphone").is_dir():
        return refused("take the sign iphone first")
    if subprocess.run(["pgrep", "-f", TEST], capture_output=True, check=False).stdout:
        return refused("the runner is started already")
    locked = locked_refusal(runner, "a start")
    if locked:
        return locked
    if subprocess.run([KEEPER, "ping"], capture_output=True, check=False).returncode:
        return refused("the keeper does not answer, so iOS could ask for the passcode")
    return None


def start(runner: Runner, args: list[str]) -> Answer:
    seconds = args[0] if args else "3600"
    if not seconds.isdecimal() or int(seconds) > LONGEST_START:
        usage(USAGE)
    builds = list(runner.folder.glob("build/Build/Products/*.xctestrun"))
    refusal = start_refusal(runner, builds)
    if refusal:
        return refusal
    environment = os.environ | {
        "TEST_RUNNER_DRIVE_SECONDS": seconds,
        "TEST_RUNNER_DRIVE_IDLE": os.environ.get("DRIVE_IDLE", "900"),
    }
    log = runner.folder / "drive.log"
    with log.open("a") as out:
        process = subprocess.Popen(
            [
                "xcodebuild",
                "test-without-building",
                "-xctestrun",
                builds[0],
                "-destination",
                f"platform=iOS,id={runner.udid}",
                f"-{TEST}",
            ],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
    return {"done": True, "error": None, "pid": process.pid, "log": str(log)}, DONE


def answer(runner: Runner, name: str, args: list[str]) -> Answer:
    if name == "start":
        return start(runner, args)
    needs_unlocked = name in GESTURES or name in LAUNCHES
    refusal = locked_refusal(runner, name) if needs_unlocked else None
    if refusal:
        return refusal
    if name in LAUNCHES:
        return launch(runner, name, args, LAUNCH_SECONDS)
    wait = wait_for(name, args)
    if name == "screenshot":
        shot = shot_path(runner, args)
        return asyncio.run(send(runner, Command(name, [], wait, shot)))
    return asyncio.run(send(runner, Command(name, args, wait)))


def main() -> None:
    name, *args = sys.argv[1:] or [""]
    if name not in (*CHANNEL, *LAUNCHES, "start"):
        usage(USAGE)
    interrupter = f"{os.environ['BUNDLE_PREFIX']}.Interrupter"
    runner = find_runner("drive", "PhoneDriveUITests", (DEV, interrupter))
    with hold(runner) as held:
        reply, code = (
            answer(runner, name, args)
            if held
            else no_answer("another drive.zsh command holds the channel")
        )
    show(reply)
    sys.exit(code)


if __name__ == "__main__":
    main()
