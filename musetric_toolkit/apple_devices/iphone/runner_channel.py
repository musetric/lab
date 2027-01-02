# ruff: noqa: S603
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from pymobiledevice3.lockdown import create_using_usbmux
from pymobiledevice3.services.house_arrest import HouseArrestService

if TYPE_CHECKING:
    from collections.abc import Iterator

DEV = "com.musetric.client.dev"
DONE, REFUSED, NO_ANSWER = 0, 1, 2
QUEUE_SECONDS = 30
COMMAND = "/Documents/command.json"
RESULT = "/Documents/result.json"
SCREENSHOT = "/Documents/screenshot.png"
SCREENSHOT_NOTE = (
    "it may show notifications of the phone's owner: "
    "keep it local and delete it after reading"
)

Reply = dict[str, Any]
Answer = tuple[Reply, int]


@dataclass(frozen=True)
class Runner:
    udid: str
    bundle: str
    folder: Path
    apps: tuple[str, ...]


@dataclass(frozen=True)
class Command:
    name: str
    args: list[str]
    wait: float
    shot: Path | None = None


def refused(why: str) -> Answer:
    return {"done": False, "error": f"refused: {why}"}, REFUSED


def no_answer(why: str) -> Answer:
    return {"done": False, "error": why}, NO_ANSWER


def find_runner(name: str, scheme: str, apps: tuple[str, ...]) -> Runner:
    return Runner(
        udid=os.environ["IPHONE_UDID"],
        bundle=f"{os.environ['BUNDLE_PREFIX']}.{scheme}.xctrunner",
        folder=Path(os.environ["APPLE_DEVICES_HOME"]) / name,
        apps=apps,
    )


def shot_path(runner: Runner, args: list[str]) -> Path:
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    name = Path(args[0]).name if args else stamp
    return runner.folder / "shots" / f"{name.removesuffix('.png')}.png"


@contextmanager
def hold(runner: Runner) -> Iterator[bool]:
    runner.folder.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + QUEUE_SECONDS
    with (runner.folder / "channel.lock").open("w") as handle:
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if time.monotonic() > deadline:
                    yield False
                    return
                time.sleep(0.1)
            else:
                yield True
                return


def is_locked(udid: str) -> bool | None:
    command = ["xcrun", "devicectl", "device", "info", "lockState", "--device", udid]
    try:
        run = subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=False
        )
    except subprocess.TimeoutExpired:
        return None
    found = re.search(r"passcodeRequired: (true|false)", run.stdout)
    return None if found is None else found.group(1) == "true"


def locked_refusal(runner: Runner, name: str) -> Answer | None:
    state = is_locked(runner.udid)
    if state is None:
        return refused("devicectl did not say whether the phone is locked")
    if state:
        return refused(f"the phone is locked, and {name} could ask for the passcode")
    return None


def launch(runner: Runner, name: str, args: list[str], wait: float) -> Answer:
    if len(args) != 1 or args[0] not in runner.apps:
        return refused(f"{name} takes only {' or '.join(runner.apps)}")
    command = ["xcrun", "devicectl", "device", "process", "launch", "--quiet"]
    command += ["--device", runner.udid, "--timeout", str(int(wait))]
    if name == "launch":
        command.append("--terminate-existing")
    try:
        run = subprocess.run(
            [*command, args[0]],
            capture_output=True,
            text=True,
            timeout=wait + 15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return no_answer("devicectl did not answer")
    if run.returncode:
        return {"done": False, "error": (run.stderr or run.stdout).strip()}, REFUSED
    return {"done": True, "error": None, "app": args[0], "via": "devicectl"}, DONE


async def connect(runner: Runner) -> Any:
    return await create_using_usbmux(serial=runner.udid, autopair=False)


async def put(afc: HouseArrestService, request_id: str, command: Command) -> None:
    request = {
        "id": request_id,
        "command": command.name,
        "args": command.args,
        "expires": time.time() + command.wait,
    }
    await afc.rm(RESULT, force=True)
    await afc.set_file_contents(f"{COMMAND}.part", json.dumps(request).encode())
    await afc.rename(f"{COMMAND}.part", COMMAND)


async def take(afc: HouseArrestService, request_id: str, wait: float) -> Reply | None:
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        await asyncio.sleep(0.1)
        if not await afc.exists(RESULT):
            continue
        try:
            reply = json.loads(await afc.get_file_contents(RESULT))
        except ValueError:
            continue
        if reply.get("id") == request_id:
            await afc.rm(RESULT, force=True)
            return reply
    return None


async def fetch_shot(afc: HouseArrestService, shot: Path) -> Reply:
    shot.parent.mkdir(parents=True, exist_ok=True)
    shot.write_bytes(await afc.get_file_contents(SCREENSHOT))
    await afc.rm(SCREENSHOT, force=True)
    return {"path": str(shot), "note": SCREENSHOT_NOTE}


async def exchange(lockdown: Any, runner: Runner, command: Command) -> Answer:
    async with await HouseArrestService.create(lockdown, runner.bundle) as afc:
        request_id = uuid.uuid4().hex[:12]
        reply = None
        try:
            await put(afc, request_id, command)
            reply = await take(afc, request_id, command.wait)
            if reply is None:
                why = (
                    "the runner took the command and may still run it"
                    if not await afc.exists(COMMAND)
                    else "nobody took the command; is the runner started?"
                )
                return no_answer(f"no answer in {command.wait:g} s: {why}")
            if command.shot and reply.get("done"):
                reply |= await fetch_shot(afc, command.shot)
            return reply, DONE if reply.get("done") else REFUSED
        finally:
            if reply is None:
                with suppress(Exception):
                    await afc.rm(COMMAND, force=True)


async def send(runner: Runner, command: Command) -> Answer:
    try:
        lockdown = await connect(runner)
        return await exchange(lockdown, runner, command)
    except Exception as error:
        return no_answer(f"no channel to the phone: {error!r}")


def show(reply: Reply) -> None:
    elements = reply.pop("elements", None)
    text = json.dumps(reply, ensure_ascii=False)
    if elements is not None:
        rows = ",\n  ".join(json.dumps(row, ensure_ascii=False) for row in elements)
        text = f'{text[:-1]}, "elements": [\n  {rows}\n]}}'
    sys.stdout.write(f"{text}\n")


def usage(text: str) -> NoReturn:
    sys.stderr.write(text)
    sys.exit(NO_ANSWER)
