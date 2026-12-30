from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from musetric_toolkit.stem_training.clean_sides import CLEANED, FOLDER, cut_by, sha_of
from musetric_toolkit.stem_training.manifest import DATA, say
from musetric_toolkit.stem_training.never_noise import LAYER, LEAST_ASKED_S
from musetric_toolkit.stem_training.review import GOOD, LOOKED_AT, LOOKERS


def look_at(  # noqa: PLR0913
    cleaned: Path,
    by: str,
    verdict: str,
    at: str,
    notes_percent: float | None = None,
    no_band_in_s: float | None = None,
    no_beat_in_s: float | None = None,
) -> dict:
    told = cut_by(cleaned)
    if not told.get("cut_by"):
        raise SystemExit(f"{cleaned}: nobody knows which version cut it")
    return {
        "song": cleaned.parent.parent.name,
        "stem": cleaned.parent.name,
        "sound": sha_of(cleaned),
        "commit": told["cut_by"],
        "by": by,
        "verdict": verdict,
        "at": at,
    } | (
        {}
        if notes_percent is None
        else {
            "notes_percent": notes_percent,
            "no_band_in_s": no_band_in_s,
            "no_beat_in_s": no_beat_in_s,
        }
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=f"Write down what the {' or the '.join(LOOKERS)} saw "
        f"in cut voices, each for himself. A voice cut by an accepted version teaches the noise network only when both said {GOOD}. The last look of each at a file holds."  # noqa: E501
    )
    parser.add_argument("by", choices=LOOKERS)
    parser.add_argument("verdict", help=f"{GOOD}, or what is wrong")
    parser.add_argument("voices", nargs="+", help="song/stem")
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument(
        "--notes",
        type=float,
        help=f"a look at the noise that was taken, "
        f"{LAYER}, and not at "
        f"the voice: how much of it is notes during the singing, in percent, as critique/top/notes.py counts it; without such a look the layer teaches no noise",  # noqa: E501
    )
    parser.add_argument(
        "--no-band-in",
        type=float,
        metavar="SECONDS",
        help=f"with --notes: seconds of rests in which "
        f"critique/band/along.py looked for the band in that noise and said no; under {LEAST_ASKED_S:.0f} s the layer teaches no noise",  # noqa: E501
    )
    parser.add_argument(
        "--no-beat-in",
        type=float,
        metavar="SECONDS",
        help=f"with --notes: seconds of rests that were folded at the "
        f"beat of the song, of a metronome or of drums, and hold no stroke; under {LEAST_ASKED_S:.0f} s the layer teaches no noise",  # noqa: E501
    )
    args = parser.parse_args(argv)
    if (
        len({value is None for value in (args.notes, args.no_band_in, args.no_beat_in)})
        > 1
    ):
        raise SystemExit(
            "a look at the noise tells all three: how much of it "
            "is notes, and in how many seconds the band and the "
            "beat were looked for and not found"
        )
    looks = [
        look_at(
            args.folder / voice / (CLEANED if args.notes is None else LAYER),
            args.by,
            args.verdict,
            f"{datetime.now():%Y-%m-%d %H:%M}",
            args.notes,
            args.no_band_in,
            args.no_beat_in,
        )
        for voice in args.voices
    ]
    with (DATA / LOOKED_AT).open("a", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(look, ensure_ascii=False) + "\n" for look in looks)
    say(
        "\n".join(
            f"{look['song']} {look['stem']} {look['commit']}, the {look['by']}: {look['verdict']}"  # noqa: E501
            for look in looks
        )
    )


if __name__ == "__main__":
    main()
