import json
import os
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


def catalog(group: str, name: str) -> dict:
    source = STEM_PROJECT / "tools" / group / (name + ".settings.json")
    if not source.is_file():
        return {}
    return json.loads(source.read_text(encoding="utf8"))
