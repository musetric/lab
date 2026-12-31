import json
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

STEM_PROJECT = Path(os.environ.get("MUSETRIC_STEM_PROJECT", Path.cwd())).resolve()
STEM_AUDIO = Path(
    os.environ.get("MUSETRIC_STEM_AUDIO", STEM_PROJECT / "audio")
).resolve()


def _location(name: str, default: str) -> str:
    override = os.environ.get("MUSETRIC_STEM_" + name.upper())
    if override is not None:
        return override
    settings = STEM_PROJECT / "tools" / "locations.settings.json"
    if "MUSETRIC_STEM_PROJECT" not in os.environ or not settings.is_file():
        return default
    value = json.loads(settings.read_text(encoding="utf8")).get(name)
    if value is None:
        return default
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"Expected an absolute path for {name} in {settings}")
    return value


def adjacent_probe(ffmpeg: str | Path) -> str:
    file = Path(ffmpeg)
    return str(file.with_name("ffprobe" + file.suffix))


STEM_ASSETS = Path(_location("assets", str(STEM_PROJECT / "assets"))).resolve()
FFMPEG = _location("ffmpeg", "ffmpeg")
FFPROBE = _location("ffprobe", adjacent_probe(FFMPEG))


def probe_for(ffmpeg: str | Path) -> str:
    return FFPROBE if Path(ffmpeg) == Path(FFMPEG) else adjacent_probe(ffmpeg)


def room_path(file: str) -> Path:
    relative = Path(
        file.replace("\\", "/").removeprefix("tmp/separation/from-scratch/")
    )
    if relative.anchor or ".." in relative.parts:
        raise ValueError("A room recording must be relative to the audio folder")
    return STEM_AUDIO / relative


PAGE = "musetric_toolkit/stem_sources/readme.md"


def project_file(file: Path, holds: str) -> Path:
    if not file.is_file():
        raise SystemExit(
            f"{file} is missing. It holds {holds}. Its form stands in {PAGE}. "
            f"MUSETRIC_STEM_PROJECT names the project, now {STEM_PROJECT}"
        )
    return file


@dataclass(frozen=True)
class Catalog:
    file: Path
    holds: str

    @cached_property
    def entries(self) -> dict:
        found = project_file(self.file, self.holds)
        return json.loads(found.read_text(encoding="utf8"))

    def check(self) -> None:
        project_file(self.file, self.holds)

    def __getitem__(self, name: str) -> object:
        if name not in self.entries:
            raise SystemExit(f"{self.file} lacks {name}. It holds {self.holds}")
        return self.entries[name]

    def numbered(self, name: str, first: int, last: int) -> tuple:
        return tuple(self[f"{name}_{at}"] for at in range(first, last + 1))


def catalog(group: str, name: str, holds: str) -> Catalog:
    return Catalog(STEM_PROJECT / "tools" / group / f"{name}.settings.json", holds)
