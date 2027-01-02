from __future__ import annotations

import asyncio
import os
import re
import sys
from typing import Any

from pymobiledevice3.services.os_trace import OsTraceService

from musetric_toolkit.apple_devices.iphone.runner_channel import (
    DEV,
    NO_ANSWER,
    Answer,
    Command,
    Runner,
    connect,
    exchange,
    find_runner,
    hold,
    launch,
    locked_refusal,
    no_answer,
    send,
    shot_path,
    show,
    usage,
)

USAGE = """\
phone.zsh ping                        the app in front, media volume, output route
phone.zsh volume up N [--from STEP]   N presses, 1 to 16; STEP when it cannot be read
phone.zsh volume down N
phone.zsh home
phone.zsh siri [What time is it]
phone.zsh screenshot [NAME]
phone.zsh launch|activate BUNDLE_ID   Settings or Musetric Dev
phone.zsh tree                        labelled elements of the app in front
phone.zsh tap LABEL
phone.zsh tapAt X Y                   0 to 1 of the screen
phone.zsh swipe up|down|left|right
phone.zsh toggle LABEL on|off
phone.zsh card                        the media card: its button, times and slider
phone.zsh cardTap Play|Pause          its button, only when it shows that one
phone.zsh controlCenter open [END] [fast|default|slow] | close | first | page K
phone.zsh coverSheet open [END] [fast|default|slow] | close
phone.zsh springboard                 SpringBoard's types, identifiers and frames
"""
VOLUME = ("volumeUp", "volumeDown")
NEEDS_UNLOCKED = (
    "home",
    "swipe",
    "tap",
    "tapAt",
    "toggle",
    "controlCenter",
    "coverSheet",
)
CHANNEL = (
    *VOLUME,
    *NEEDS_UNLOCKED,
    "ping",
    "siri",
    "screenshot",
    "tree",
    "card",
    "cardTap",
    "springboard",
)
LAUNCHES = ("launch", "activate")
MEDIA_VOLUME = re.compile(
    r"systemVolumeDidChange for category 'Audio/Video' to ([0-9]+(?:\.[0-9]+)?)"
)
VOLUME_STEPS = 16


def parse(argv: list[str]) -> tuple[str, list[str]]:
    match argv:
        case ["volume", "up", count]:
            return "volumeUp", [count]
        case ["volume", "up", count, "--from", step]:
            return "volumeUp", [count, step]
        case ["volume", "down", count]:
            return "volumeDown", [count]
        case [name, *args] if name in CHANNEL or name in LAUNCHES:
            return name, args
    usage(USAGE)


async def watch_volume(lockdown: Any, steps: list[int]) -> None:
    listing = OsTraceService(lockdown)
    processes = (await listing.get_pid_list()).get("Payload", {})
    await listing.close()
    pids = [
        int(pid)
        for pid, info in processes.items()
        if info.get("ProcessName") == "audiomxd"
    ]
    async for entry in OsTraceService(lockdown).syslog(pid=pids[0] if pids else -1):
        found = MEDIA_VOLUME.search(entry.message or "")
        if found:
            steps.append(round(float(found.group(1)) * VOLUME_STEPS))


async def send_volume(runner: Runner, command: Command) -> Answer:
    steps: list[int] = []
    try:
        lockdown = await connect(runner)
    except Exception as error:
        return no_answer(f"no channel to the phone: {error!r}")
    watcher = asyncio.create_task(watch_volume(lockdown, steps))
    try:
        await asyncio.sleep(0.5)
        reply, code = await exchange(lockdown, runner, command)
        if code != NO_ANSWER:
            await asyncio.sleep(1)
            failure = watcher.exception() if watcher.done() else None
            reply["log"] = {"steps": steps, "error": failure and repr(failure)}
        return reply, code
    finally:
        watcher.cancel()


def answer(runner: Runner, name: str, args: list[str]) -> Answer:
    wait = float(os.environ.get("PHONE_TIMEOUT", "10"))
    refusal = locked_refusal(runner, name) if name in NEEDS_UNLOCKED else None
    if refusal:
        return refusal
    if name in LAUNCHES:
        return launch(runner, name, args, max(wait, 10))
    if name in VOLUME:
        return asyncio.run(send_volume(runner, Command(name, args, wait)))
    if name == "screenshot":
        shot = shot_path(runner, args)
        return asyncio.run(send(runner, Command(name, [], wait, shot)))
    return asyncio.run(send(runner, Command(name, args, wait)))


def main() -> None:
    name, args = parse(sys.argv[1:])
    runner = find_runner("keep", "PhoneKeepUITests", ("com.apple.Preferences", DEV))
    with hold(runner) as held:
        reply, code = (
            answer(runner, name, args)
            if held
            else no_answer("another phone.zsh command holds the channel")
        )
    show(reply)
    sys.exit(code)


if __name__ == "__main__":
    main()
