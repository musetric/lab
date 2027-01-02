# ruff: noqa: S603, S607
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from pathlib import Path

USAGE = "usage: install.zsh [inspector] [keep] | --remove\n"
SCRIPTS = {"inspector": "inspector/serve.zsh", "keep": "keep/supervise.zsh"}
PORT = "9333"
AGENTS = Path.home() / "Library" / "LaunchAgents"
DOMAIN = f"gui/{os.getuid()}"


def label_of(name: str) -> str:
    return f"com.musetric.phone-{name}"


def plist_path(name: str) -> Path:
    return AGENTS / f"{label_of(name)}.plist"


def keeper_build(home: Path) -> str:
    builds = list(home.glob("keep/build/Build/Products/*.xctestrun"))
    if len(builds) != 1:
        sys.exit("no single build of the keeper; run build.zsh keep")
    return str(builds[0])


def agent(name: str, home: Path) -> dict[str, object]:
    log = str(home / name / f"{name}.log")
    environment = {
        "IPHONE_UDID": os.environ["IPHONE_UDID"],
        "PHONE_PYTHON": os.environ["PHONE_PYTHON"],
        "LABEL": label_of(name),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
    }
    if name == "keep":
        environment["XCTESTRUN"] = keeper_build(home)
    else:
        environment["PORT"] = PORT
    script = (Path(__file__).parent / SCRIPTS[name]).read_text()
    return {
        "Label": label_of(name),
        "ProgramArguments": ["/bin/zsh", "-c", script],
        "EnvironmentVariables": environment,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "ProcessType": "Interactive" if name == "inspector" else "Standard",
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }


def unload(name: str) -> None:
    subprocess.run(
        ["launchctl", "bootout", f"{DOMAIN}/{label_of(name)}"],
        capture_output=True,
        check=False,
    )


def install(name: str, home: Path) -> None:
    plist = agent(name, home)
    (home / name).mkdir(parents=True, exist_ok=True)
    unload(name)
    plist_path(name).write_bytes(plistlib.dumps(plist))
    subprocess.run(["launchctl", "bootstrap", DOMAIN, plist_path(name)], check=True)
    sys.stdout.write(f"{label_of(name)}: loaded, log {plist['StandardOutPath']}\n")


def remove(name: str) -> None:
    unload(name)
    plist_path(name).unlink(missing_ok=True)
    sys.stdout.write(f"{label_of(name)}: removed\n")


def main() -> None:
    names = sys.argv[1:]
    if names == ["--remove"]:
        for name in SCRIPTS:
            remove(name)
        return
    if any(name not in SCRIPTS for name in names):
        sys.exit(USAGE)
    for name in names or SCRIPTS:
        install(name, Path(os.environ["APPLE_DEVICES_HOME"]))


if __name__ == "__main__":
    main()
