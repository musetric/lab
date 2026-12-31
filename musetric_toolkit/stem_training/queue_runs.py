from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

from musetric_toolkit.stem_training.card import (
    CREATE_NO_WINDOW,
    beside,
    promised_gib,
    waited_for,
)
from musetric_toolkit.stem_training.start_run import (
    ROOT,
    command_of_module,
    surroundings,
)

RUN_GIB, CHECK_GIB, PROMISED_GIB, WAIT_SECONDS = 8.0, 5.0, 10.0, 600


def exported(folder: Path, commit: str) -> Path:
    code = folder / "code" / commit
    if not (code / "COMMIT").exists():
        held = subprocess.run(  # noqa: S603
            ["git", "-C", str(ROOT), "archive", commit],  # noqa: S607
            capture_output=True,
            check=True,
            creationflags=CREATE_NO_WINDOW,
        ).stdout
        code.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(held)) as archive:
            archive.extractall(code, filter="data")
        (code / "COMMIT").write_text(commit + "\n", encoding="utf-8", newline="\n")
    return code


def told(folder: Path, row: dict) -> None:
    with (folder / "done.jsonl").open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **row}) + "\n")


def may_begin(entry: dict) -> bool:
    return "after" not in entry or (
        Path(entry["after"]).exists() and promised_gib() >= PROMISED_GIB
    )


def next_entry(folder: Path) -> dict | None:
    path, done = folder / "queue.jsonl", folder / "done.jsonl"
    ended = (
        {
            json.loads(line)["name"]
            for line in done.read_text(encoding="utf-8").splitlines()
            if '"ended"' in line
        }
        if done.exists()
        else set()
    )
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if (
                line.strip()
                and (entry := json.loads(line))["name"] not in ended
                and may_begin(entry)
            ):
                return entry
    return None


def ran(code: Path, output: Path, module: str, *arguments: str) -> int:
    with output.open("ab") as file:
        return subprocess.run(  # noqa: S603
            command_of_module(module, *arguments),
            stdout=file,
            stderr=file,
            stdin=subprocess.DEVNULL,
            env=surroundings(code),
            creationflags=CREATE_NO_WINDOW,
            check=False,
        ).returncode


def has_room(folder: Path, entry: dict, need: float, what: str) -> bool:
    ready, free = waited_for(need, WAIT_SECONDS)
    if not ready:
        told(
            folder,
            {"name": entry["name"], "short": what, "free_gib": free, "asked_gib": need},
        )
    return ready


def need_of(entry: dict) -> float:
    return beside(entry["gib"]) if "gib" in entry else RUN_GIB


def run_entry(folder: Path, entry: dict) -> None:
    if not has_room(folder, entry, need_of(entry), "run"):
        if "after" not in entry:
            (folder / "HOLD").touch()
        return
    code, run = exported(folder, entry["commit"]), folder / entry["name"]
    run.mkdir(parents=True, exist_ok=True)
    told(folder, {"name": entry["name"], "begun": entry["commit"]})
    begun = time.monotonic()
    if "module" in entry:
        trained = ran(code, run / "output.log", entry["module"], *entry["arguments"])
        checked = 0
    else:
        trained = ran(code, run / "output.log", "train", str(run), *entry["arguments"])
        room = trained == 0 and has_room(folder, entry, CHECK_GIB, "check")
        checked = ran(code, run / "check.log", "check", str(run)) if room else None
    told(
        folder,
        {
            "name": entry["name"],
            "ended": trained,
            "checked": checked,
            "minutes": round((time.monotonic() - begun) / 60, 1),
        },
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the entries of queue.jsonl in a folder one after another: name,"
            " commit and arguments of the training, or of the program that module"
            " names. An entry that may stand beside a training names in gib the most"
            " it takes of the card, and begins only if the rule of card.py leaves"
            " enough free with both at their highest. An entry that reads beside a"
            " training may name in after the file it waits for, such as weights that"
            " are still to come: the queue passes over it until the file is there and"
            f" {PROMISED_GIB:g} GiB of promised memory are free, and looks again"
            " instead of setting HOLD when the card is short. Each runs from the code"
            " of its commit, exported beside the runs, so the working tree may change"
            " meanwhile. A run that fails does not stop the next. New lines may be"
            " added at any time. Before a run and before its check it looks for room"
            " on the card, which others use too: if a run finds too little for ten"
            " minutes, it is not begun, done.jsonl says so and HOLD is set; a check"
            " that finds too little is left out and has to be made by hand. A file"
            " HOLD makes it wait before the next entry, END ends it there."
        )
    )
    parser.add_argument(
        "folder", type=Path, help="folder of the queue and its runs, outside git"
    )
    args = parser.parse_args(argv)
    folder = args.folder.resolve()
    (folder / "queue.pid").write_text(str(os.getpid()), encoding="utf-8")
    while not (folder / "END").exists():
        entry = None if (folder / "HOLD").exists() else next_entry(folder)
        if entry is None:
            time.sleep(10)
            continue
        try:
            run_entry(folder, entry)
        except Exception as error:
            told(folder, {"name": entry["name"], "ended": -1, "error": repr(error)})


if __name__ == "__main__":
    main()
