import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

MANIFEST = "checksums.sha256"
ENTRY = re.compile(r"([a-fA-F0-9]{64}) [ *](.+)")
POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\r?\n"
    rb"oid sha256:([a-f0-9]{64})\r?\nsize [0-9]+\r?\n?"
)
POINTER_LIMIT = 1024


@dataclass(frozen=True)
class Entry:
    name: str
    digest: str

    def inspect(self, root: Path, *, verify: bool) -> str:
        path = root / self.name
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Path leaves the dataset: {self.name}")
        if not path.is_file():
            return "missing"
        with path.open("rb") as stream:
            if path.stat().st_size <= POINTER_LIMIT:
                pointer = POINTER.fullmatch(stream.read(POINTER_LIMIT + 1))
                if pointer:
                    if pointer[1].decode("ascii") != self.digest:
                        return "mismatch"
                    return "pointer"
                stream.seek(0)
            if not verify:
                return "present"
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
            return "verified" if actual == self.digest else "mismatch"


def read_manifest(root: Path) -> list[Entry]:
    entries = []
    seen = set()
    source = root / MANIFEST
    if not source.resolve().is_relative_to(root):
        raise ValueError(f"{MANIFEST} leaves the dataset")
    with source.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            match = ENTRY.fullmatch(line.rstrip("\n"))
            if not match:
                raise ValueError(f"{MANIFEST}:{number}: invalid SHA-256 entry")
            digest, name = match.groups()
            check_name(name)
            key = name.casefold()
            if key in seen:
                raise ValueError(f"{MANIFEST}:{number}: duplicate path {name}")
            seen.add(key)
            entries.append(Entry(name, digest.lower()))
    if not entries:
        raise ValueError(f"{MANIFEST} is empty")
    return entries


def check_name(name: str) -> None:
    if (
        name.casefold() == MANIFEST
        or PureWindowsPath(name).anchor
        or "\\" in name
        or ":" in name
        or any(part.casefold() in {"", ".", "..", ".git"} for part in name.split("/"))
    ):
        raise ValueError(f"Invalid dataset path: {name}")


@dataclass
class Report:
    counts: Counter[str]
    issues: dict[str, str]


def inspect_dataset(folder: Path, *, verify: bool) -> Report:
    root = folder.resolve(strict=True)
    report = Report(Counter(), {})
    for entry in read_manifest(root):
        state = entry.inspect(root, verify=verify)
        report.counts[state] += 1
        if state in {"mismatch", "missing"} or (verify and state == "pointer"):
            report.issues[entry.name] = state
    return report
