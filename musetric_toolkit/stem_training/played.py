from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.coverage_map import mean, percent, table
from musetric_toolkit.stem_training.coverage_probe import (
    HALF,
    HEARD,
    LOUD_PART,
    RATE,
    SOLO_GAIN,
    densest,
    leveled,
    looped,
    power,
)
from musetric_toolkit.stem_training.false_voice import PARTS, false_voice
from musetric_toolkit.stem_training.manifest import say, setting
from musetric_toolkit.stem_training.markers import OUT
from musetric_toolkit.stem_training.moving_takes import (
    NOTHING_HELD,
    SURE,
    WORKERS,
    followed,
    goes_together,
    measured,
    ranks,
)
from musetric_toolkit.stem_training.separate import DATA
from musetric_toolkit.stem_training.solo_probe import (
    BAND,
    HELD_AT_LEAST_S,
    LINE,
    ON_NOTES,
    OTHER_THAN_FX,
    SOLO_S,
    THREADS,
    UNTOUCHED,
    SoloProbe,
    bands_of_the_probe,
    kept_at,
    points,
    rows_of,
    singer_of_the_probe,
    solo_layout,
    take_the_card,
    waited_until,
    with_error,
)
from musetric_toolkit.stem_training.tuning import (
    HARD,
    SOFT,
    Run,
    cut_up,
    halfway,
    line_of,
    movement,
    on_notes,
    periods_of,
    read_along,
    resampled,
    shifts,
    sings_a_line,
    sung_in,
    tuned,
)
from musetric_toolkit.stem_training.voice_levels import read, run_idle

TAKES, STRETCHES, MADE = (
    OUT / "urmp-takes.json",
    OUT / "urmp-stretches.jsonl",
    OUT / "urmp-made",
)
TRACK = re.compile(
    r"Au(?:Sep_(?P<place>\d)_(?P<kind>[a-z]+)|Mix)_(?P<piece>\d\d)_(?P<title>[A-Za-z0-9]+)"
)
KINDS = {
    "vn": "violin",
    "va": "viola",
    "vc": "cello",
    "db": "double bass",
    "fl": "flute",
    "ob": "oboe",
    "cl": "clarinet",
    "sax": "saxophone",
    "bn": "bassoon",
    "tpt": "trumpet",
    "hn": "horn",
    "tbn": "trombone",
    "tba": "tuba",
}
LEFT_OUT, SAME = ("24", "25"), 0.999
MOVES_FROM, BOWS_AND_FLUTES = 7.5, ("violin", "viola", "cello", "flute")
COUNTED_FROM, HELD_IN_BOTH_S, MOST, LEAST, DENSEST = (
    3,
    2,
    "moves most",
    "moves least",
    "densest",
)
PARTS_OF_MOVEMENT = ("height", "line", "held_s", "moves", "vibrato", "rate")
RIVALS = {
    "height": "the height",
    "line": "how clear the pitch is",
    "held_s": "how long notes are held",
}
EVENLY, THERE_AND_BACK = "evenly", "there and back"
MEASURES = ("takes", "stilled", "still ones", "code alone", "moments", "pieces")


def folder() -> Path:
    return DATA / setting("played", "urmp", "the folder with urmp-sound or urmp in it")


def files_of(root: Path) -> tuple[dict[tuple, Path], dict[str, Path]]:
    tracks, mixes = {}, {}
    for path in sorted(
        [*root.glob("urmp-sound/Dataset/*/Au*.wav"), *root.glob("urmp/*__Au*.wav")]
    ):
        if (
            (told := TRACK.search(path.name))
            and "._" not in path.name
            and told["piece"] not in LEFT_OUT
        ):
            if told["kind"]:
                tracks.setdefault((told["kind"], told["piece"], told["place"]), path)
            else:
                mixes.setdefault(told["piece"], path)
    return tracks, mixes


def alike(one: np.ndarray, other: np.ndarray) -> bool:
    return len(one) == len(other) and float(one @ other) >= SAME * float(
        np.sqrt((one @ one) * (other @ other))
    )


def joined(pairs: list[tuple], every: list) -> dict:
    first = {one: one for one in every}
    for one, other in pairs:
        to, gone = first[one], first[other]
        first = {name: to if found == gone else found for name, found in first.items()}
    return first


def takes_of(root: Path) -> list[dict]:
    tracks, _ = files_of(root)
    kept: list[tuple[tuple, np.ndarray, list]] = []
    for sign, path in tracks.items():
        wave = (
            sf.read(path, dtype="float32", always_2d=True)[0].mean(1).astype(np.float64)
        )
        for (kind, _, _), had, pieces in kept:
            if kind == sign[0] and alike(had, wave):
                pieces.append(sign[1])
                break
        else:
            kept.append((sign, wave, [sign[1]]))
    group = joined(
        [(pieces[0], piece) for _, _, pieces in kept for piece in pieces[1:]],
        sorted({piece for _, piece, _ in tracks}),
    )
    return [
        {
            "name": f"{kind}-{piece}-{place}",
            "kind": KINDS[kind],
            "group": group[piece],
            "pieces": pieces,
            "file": tracks[kind, piece, place].relative_to(DATA).as_posix(),
            "sha256": (
                hashlib.sha256(tracks[kind, piece, place].read_bytes()).hexdigest()
            ),
        }
        for (kind, piece, place), _, pieces in kept
    ]


@cache
def takes() -> list[dict]:
    if not TAKES.exists():
        TAKES.write_text(json.dumps(takes_of(folder()), indent=1), encoding="utf-8")
    return json.loads(TAKES.read_text(encoding="utf-8"))


def chosen(notes: list, seconds: float) -> dict[str, int]:
    found = {}
    for at in range(int(seconds) - SOLO_S + 1):
        inside = [
            note for note in notes if at <= note[0] and note[0] + note[1] <= at + SOLO_S
        ]
        if sum(note[1] for note in inside) >= HELD_IN_BOTH_S:
            found[at] = halfway(
                np.array([note[3] for note in inside]),
                np.array([note[1] for note in inside]),
            )
    if not found:
        return {}
    liveliest = [at for at, moves in found.items() if moves == max(found.values())]
    pairs = [
        (moves, most, at)
        for most in liveliest
        for at, moves in found.items()
        if abs(at - most) >= SOLO_S
    ]
    return (
        {MOST: min(pairs)[1], LEAST: min(pairs)[2]} if pairs else {MOST: liveliest[0]}
    )


def cut(file: str, at: int, microphone: int | None = None) -> torch.Tensor:
    wave = read(DATA / file)[:, at * RATE : (at + SOLO_S) * RATE]
    return leveled(wave if microphone is None else wave[[microphone, microphone]])


def stretches_of(take: dict) -> list[dict]:
    return stretches_in(take, followed("", "take", {"take": take["file"]})["notes"])


def stretches_in(take: dict, notes: list) -> list[dict]:
    rows = []
    for where, at in chosen(notes, sf.info(DATA / take["file"]).duration).items():
        wave = cut(take["file"], at, take.get("microphone")).double().numpy()
        line = line_of(wave.mean(0))
        told = {
            "height": (
                float(np.median(line.hertz[line.voiced])) if line.voiced.any() else 0.0
            ),
            "line": sings_a_line(wave),
            **(movement(wave) or NOTHING_HELD),
        }
        rows.append(
            {
                "take": take["name"],
                "where": where,
                "at": at,
                **{part: round(told[part], 3) for part in PARTS_OF_MOVEMENT},
            }
        )
    return rows or [{"take": take["name"], "where": None}]


def followed_takes() -> list[dict]:
    lively, others = (
        [take for take in takes() if (take["kind"] in BOWS_AND_FLUTES) == twice]
        for twice in (True, False)
    )
    had = {row["take"] for row in rows_of(STRETCHES)}
    if asked := [take for take in lively if take["name"] not in had]:
        with ProcessPoolExecutor(WORKERS) as pool:
            for rows in pool.map(stretches_of, asked):
                with STRETCHES.open("a", encoding="utf-8") as file:
                    file.writelines(json.dumps(row) + "\n" for row in rows)
    of = {take["name"]: take for take in lively}
    twice = [
        {**of[row["take"]], **row, "name": f"{row['take']} {row['where']}"}
        for row in rows_of(STRETCHES)
        if row["where"]
    ]
    rows = measured([{**take, "player": take["group"]} for take in others], SOLO_S)
    return twice + [
        {
            **take,
            "take": take["name"],
            "where": DENSEST,
            **{part: row[part] for part in PARTS_OF_MOVEMENT},
        }
        for take, row in zip(others, rows, strict=False)
    ]


def sings(take: dict) -> bool:
    return take["line"] >= LINE and take["held_s"] >= HELD_AT_LEAST_S


def made_of(name: str, wave: torch.Tensor) -> tuple[float, dict[str, torch.Tensor]]:
    path = MADE / f"{name.replace(' ', '-')}.npz"
    if not path.exists():
        made = tuned(wave.double().numpy(), (HARD, SOFT), read_along)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            stands=on_notes(made[0][HARD], made[1]) if made else 0.0,
            **(
                {way: made[0][way].astype(np.float32) for way in (HARD, SOFT)}
                if made
                else {}
            ),
        )
    with np.load(path) as kept:
        return float(kept["stands"]), {
            way: torch.from_numpy(kept[way]) for way in (HARD, SOFT) if way in kept
        }


def evenly(fine: np.ndarray, cut: list[Run], scale: np.ndarray) -> np.ndarray:
    sung = [run for run in cut if run.voiced]
    middle = halfway(
        np.abs(np.concatenate([shifts(run, scale, SOFT) for run in sung])),
        np.concatenate([periods_of(run) for run in sung]),
    )
    return read_along(
        fine,
        cut,
        [np.full(len(run.marks), middle) if run.voiced else np.zeros(1) for run in cut],
    )


def code_alone(wave: np.ndarray) -> dict[str, np.ndarray] | None:
    fine, cut, scale = sung_in(wave)
    if scale is None:
        return None
    moves = [shifts(run, scale, SOFT) if run.voiced else np.zeros(1) for run in cut]
    sung = [(run, move) for run, move in zip(cut, moves, strict=False) if run.voiced]
    marks, amounts = np.concatenate([run.marks for run, _ in sung]), np.concatenate(
        [move for _, move in sung]
    )
    there = read_along(fine, cut, moves)
    again = cut_up(there.mean(0), line_of(resampled(there, wave.shape[1]).mean(0)))
    back = read_along(
        there,
        again,
        [
            -np.interp(run.marks, marks, amounts) if run.voiced else np.zeros(1)
            for run in again
        ],
    )
    made = {
        EVENLY: resampled(evenly(fine, cut, scale), wave.shape[1]),
        THERE_AND_BACK: resampled(back, wave.shape[1]),
    }
    return {
        way: again * np.sqrt(np.square(wave).mean() / np.square(again).mean())
        for way, again in made.items()
    }


class Played(SoloProbe):
    def over_bands(self, name: str, laid: dict[str, torch.Tensor], **more) -> None:
        for band in bands_of_the_probe():
            for way, wave in laid.items():
                about = {"part": "take", "name": name, "band": band, "way": way}
                if not self.asked(**about):
                    continue
                if not self.may_go_on():
                    return
                voice, played, alone, _ = solo_layout(
                    self.singer(singer_of_the_probe()), wave
                )
                loud = power(wave)
                before = self.reference(band, singer_of_the_probe(), wave.shape[1])[
                    ..., alone
                ]
                heard, _ = self.solo_heard(
                    voice,
                    (played,),
                    looped(self.band(band), voice.shape[1]),
                    before,
                    alone,
                    loud > LOUD_PART * loud.max(),
                )
                self.keep({**about, **heard, **more})

    def moments(self, take: dict) -> None:
        wave = self.wave(take)
        for band in bands_of_the_probe():
            about = {
                "part": "moments",
                "name": take["name"],
                "band": band,
                "way": UNTOUCHED,
            }
            if not self.asked(**about):
                continue
            if not self.may_go_on():
                return
            voice, played, alone, _ = solo_layout(
                self.singer(singer_of_the_probe()), wave
            )
            under, loud = looped(self.band(band), voice.shape[1]), power(wave)
            before = self.reference(band, singer_of_the_probe(), wave.shape[1])[
                ..., alone
            ]
            found = self.near(voice + played + under, alone.start, alone.stop)
            more = power(found[OTHER_THAN_FX].sum(0)) - power(
                before[OTHER_THAN_FX].sum(0)
            )
            sounds = loud > LOUD_PART * loud.max()
            against = 10 * torch.log10(
                loud.clamp(min=1e-12) / power(under[:, alone]).clamp(min=1e-12)
            )
            self.keep(
                {
                    **about,
                    "heard": "".join(
                        "-" if not there else "1" if voiced else "0"
                        for there, voiced in zip(
                            sounds, more > HEARD * loud, strict=False
                        )
                    ),
                    "against": [round(float(db), 1) for db in against],
                }
            )

    def code_alone(self, take: dict) -> None:
        if any(
            self.asked(part="take", name=take["name"], band=band, way=way)
            for band in bands_of_the_probe()
            for way in (EVENLY, THERE_AND_BACK)
        ) and (made := code_alone(self.wave(take).double().numpy())):
            self.over_bands(
                take["name"],
                {
                    way: torch.from_numpy(wave.astype(np.float32))
                    for way, wave in made.items()
                },
            )

    def wave(self, take: dict) -> torch.Tensor:
        wave = SOLO_GAIN * (
            cut(take["file"], take["at"], take.get("microphone"))
            if "at" in take
            else leveled(densest(read(DATA / take["file"]), SOLO_S))
        )
        return wave[:, : wave.shape[1] // HALF * HALF]

    def take(self, take: dict) -> None:
        self.over_bands(take["name"], {UNTOUCHED: self.wave(take)})

    def made(self, take: dict) -> tuple[float, dict[str, torch.Tensor]]:
        return made_of(take["name"], self.wave(take))

    def stilled(self, take: dict, ways: tuple[str, ...] = (HARD, SOFT)) -> None:
        if not self.asked(part="not stilled", name=take["name"]) or not any(
            self.asked(part="take", name=take["name"], band=band, way=way)
            for band in bands_of_the_probe()
            for way in ways
        ):
            return
        stands, laid = self.made(take)
        if stands < ON_NOTES:
            return self.keep(
                {
                    "part": "not stilled",
                    "name": take["name"],
                    "on_notes": round(stands, 3),
                }
            )
        self.over_bands(
            take["name"], {way: laid[way] for way in ways}, on_notes=round(stands, 3)
        )

    def piece(self, number: str, file: str) -> None:
        if not self.asked(part="piece", name=number):
            return
        wave = leveled(read(DATA / file))
        stems = torch.zeros(BAND + 1, *wave.shape)
        stems[BAND] = wave
        self.keep(
            {
                "part": "piece",
                "name": number,
                **{
                    what: value
                    for what, value in false_voice(stems, self.separate(wave)).items()
                    if what != "at"
                },
            }
        )


def one_by_one(takes: list[dict], what: str) -> np.ndarray:
    units = {}
    for take in takes:
        units.setdefault((take["kind"], take["group"]), []).append(take[what])
    return np.array([mean(units[unit]) for unit in sorted(units)])


def kinds_of(takes: list[dict]) -> np.ndarray:
    return np.array(
        [kind for kind, _ in sorted({(take["kind"], take["group"]) for take in takes})]
    )


def within(
    one: np.ndarray, other: np.ndarray, third: np.ndarray, kinds: np.ndarray
) -> float:
    ways = np.stack(
        [*(kinds == kind for kind in np.unique(kinds)), ranks(third)], 1
    ).astype(float)
    one, other = (
        ranks(values) - ways @ np.linalg.lstsq(ways, ranks(values), rcond=None)[0]
        for values in (one, other)
    )
    whole = np.sqrt((one @ one) * (other @ other))
    return float(one @ other / whole) if whole > 1e-9 else 0.0  # noqa: PLR2004


def whole_takes(rows: list[dict]) -> dict[tuple[str, str], float]:
    held = {}
    for row in rows:
        if row["part"] == "take":
            held.setdefault((row["name"], row["way"]), {})[row["band"]] = row["heard"]
    return {
        sign: mean(over.values())
        for sign, over in held.items()
        if len(over) == len(bands_of_the_probe())
    }


def heard_takes(rows: list[dict], followed: list[dict]) -> list[dict]:
    whole = whole_takes(rows)
    return [
        {
            **take,
            "heard": whole[take["name"], UNTOUCHED],
            **{way: whole.get((take["name"], way)) for way in (HARD, SOFT)},
        }
        for take in followed
        if sings(take) and (take["name"], UNTOUCHED) in whole
    ]


def apart(one: np.ndarray, other: np.ndarray) -> str:
    if not len(one) or not len(other):
        return "-"
    (first, error), (second, beside) = with_error(one), with_error(other)
    return f"{100 * (first - second):+.1f} ± {100 * np.hypot(error, beside):.1f}"


def takes_told(heard: list[dict]) -> str:
    lines = []
    for title, some in (
        ("all instruments", heard),
        (
            "violins, violas, cellos, flutes",
            [take for take in heard if take["kind"] in BOWS_AND_FLUTES],
        ),
        *(
            (kind, [take for take in heard if take["kind"] == kind])
            for kind in dict.fromkeys(KINDS.values())
        ),
    ):
        moving, still = (
            [take for take in some if (take["moves"] >= MOVES_FROM) == moves]
            for moves in (True, False)
        )
        if some:
            one, other = one_by_one(moving, "heard"), one_by_one(still, "heard")
            lines.append(
                [
                    title,
                    f"{len(moving)}, {len(one)}",
                    f"{len(still)}, {len(other)}",
                    percent(float(one.mean())) if len(one) else "-",
                    percent(float(other.mean())) if len(other) else "-",
                    apart(one, other),
                    sum(take["heard"] >= 0.5 for take in moving),  # noqa: PLR2004
                    sum(take["heard"] >= 0.5 for take in still),  # noqa: PLR2004
                ]
            )
    return table(
        [
            "Instrument",
            "moving takes, counted as",
            "still takes, counted as",
            "moving, heard as a voice",
            "still, heard as a voice",
            "moving less still",
            "moving, a voice half of the time",
            "still, a voice half of the time",
        ],
        lines,
    )


def beside_told(heard: list[dict], others: dict[str, list[dict]]) -> str:
    lines = []
    for other, there in others.items():
        of = {take["name"]: take["heard"] for take in there}
        both = [
            {
                **take,
                "there": of[take["name"]],
                "more": take["heard"] - of[take["name"]],
            }
            for take in heard
            if take["name"] in of
        ]
        for title, some in (
            ("all", both),
            *(
                (kind, [take for take in both if take["kind"] == kind])
                for kind in dict.fromkeys(KINDS.values())
            ),
        ):
            if some and len(units := one_by_one(some, "more")) >= COUNTED_FROM:
                lines.append(
                    [
                        other,
                        title,
                        f"{len(some)}, {len(units)}",
                        *(
                            f"{100 * float(one_by_one(some, what).mean()):.1f}"
                            for what in ("heard", "there")
                        ),
                        points(units),
                        sum(take["more"] > 0.02 for take in some),  # noqa: PLR2004
                        sum(take["more"] < -0.02 for take in some),  # noqa: PLR2004
                    ]
                )
    return table(
        [
            "Beside",
            "instrument",
            "stretches, counted as",
            "heard as a voice, %",
            "there, %",
            "here less there",
            "stretches with more",
            "with less",
        ],
        lines,
    )


def within_told(heard: list[dict]) -> str:
    some = [take for take in heard if take["kind"] in BOWS_AND_FLUTES]
    moves, share, kinds = (
        one_by_one(some, "moves"),
        one_by_one(some, "heard"),
        kinds_of(some),
    )
    found, chance = goes_together(moves, share, kinds)
    gaps = [
        float(one.mean() - other.mean())
        for kind in BOWS_AND_FLUTES
        if len(
            one := one_by_one(
                [
                    take
                    for take in some
                    if take["kind"] == kind and take["moves"] >= MOVES_FROM
                ],
                "heard",
            )
        )
        and len(
            other := one_by_one(
                [
                    take
                    for take in some
                    if take["kind"] == kind and take["moves"] < MOVES_FROM
                ],
                "heard",
            )
        )
    ]
    rivals = ", ".join(
        f"{within(moves, share, one_by_one(some, rival), kinds):+.2f} with {name}"
        " taken out"
        for rival, name in RIVALS.items()
    )
    return (
        f"Within the four instruments, {len(moves)} counted: movement and share heard"
        f" as a voice {found:+.2f}, as much by chance in {100 * chance:.1f}% (the bar"
        f" is {100 * SURE:.0f}%); {rivals}. They are heard as a voice"
        f" {percent(float(share.mean()))} of the time. "
        + (
            f"Moving less still within each of {len(gaps)} instruments, their mean:"
            f" {100 * mean(gaps):+.1f} points."
            if gaps
            else "No instrument has both."
        )
    )


def itself_told(heard: list[dict]) -> str:
    of = {(take["take"], take["where"]): take for take in heard}
    pairs = [
        {
            **of[name, MOST],
            "more": of[name, MOST]["heard"] - of[name, LEAST]["heard"],
            "cents": of[name, MOST]["moves"] - of[name, LEAST]["moves"],
        }
        for name, where in of
        if where == MOST and (name, LEAST) in of
    ]
    if len(pairs) < 2:  # noqa: PLR2004
        return "Too few takes with two stretches."
    lines = []
    for title, some in (
        ("all", pairs),
        (
            f"those whose lively stretch moves by {MOVES_FROM} cents or more",
            [pair for pair in pairs if pair["moves"] >= MOVES_FROM],
        ),
    ):
        if some:
            lines.append(
                [
                    title,
                    f"{len(some)}, {len(units := one_by_one(some, 'more'))}",
                    f"{mean(pair['moves'] for pair in some):.1f}",
                    f"{mean(pair['cents'] for pair in some):.1f}",
                    points(units),
                    sum(pair["more"] > 0.02 for pair in some),  # noqa: PLR2004
                    sum(pair["more"] < -0.02 for pair in some),  # noqa: PLR2004
                ]
            )
    return table(
        [
            "A take against itself",
            "takes, counted as",
            "moves, lively, cents",
            "more than the still stretch, cents",
            "heard as a voice, lively less still",
            "takes with more",
            "with less",
        ],
        lines,
    )


def stilled_told(heard: list[dict], rows: list[dict]) -> str:
    some = [
        {
            **take,
            "less hard": take[HARD] - take["heard"],
            "less soft": take[SOFT] - take["heard"],
        }
        for take in heard
        if take["moves"] >= MOVES_FROM
        and take[HARD] is not None
        and take[SOFT] is not None
    ]
    out = [row["name"] for row in rows if row["part"] == "not stilled"]
    if not some:
        return "No moving take was tuned."
    means = " to ".join(
        percent(
            float(
                one_by_one([{**take, "of": take[what]} for take in some], "of").mean()
            )
        )
        for what in ("heard", SOFT, HARD)
    )
    return (
        f"{len(some)} moving takes, counted as {len(one_by_one(some, 'less hard'))}, as"
        f" they are, soft and hard: {means}. Hard less untouched"
        f" {points(one_by_one(some, 'less hard'))}, soft less untouched"
        f" {points(one_by_one(some, 'less soft'))}. Left out:"
        f" {', '.join(out) or 'none'}."
    )


def lost_when_hard(heard: list[dict]) -> str:
    lines = []
    for title, moves in (("moving", True), ("still", False)):
        some = [
            {**take, "less": take[HARD] - take["heard"]}
            for take in heard
            if take["kind"] in BOWS_AND_FLUTES
            and (take["moves"] >= MOVES_FROM) == moves
            and take[HARD] is not None
        ]
        if some:
            before, after = (
                float(one_by_one(some, what).mean()) for what in ("heard", HARD)
            )
            lines.append(
                [
                    title,
                    f"{len(some)}, {len(one_by_one(some, 'less'))}",
                    percent(before),
                    percent(after),
                    points(one_by_one(some, "less")),
                    percent(1 - after / before) if before else "-",
                ]
            )
    return table(
        [
            "Tuned hard",
            "stretches, counted as",
            "heard as a voice before",
            "after",
            "after less before",
            "of it lost",
        ],
        lines,
    )


def pieces_told(rows: list[dict], group: dict[str, str]) -> str:
    pieces = [row for row in rows if row["part"] == "piece"]
    of = {}
    for row in pieces:
        of.setdefault(group[row["name"]], []).append(row)
    lines = []
    for title, value in (
        *((part, lambda row, part=part: row["heard"][part]) for part in PARTS),
        ("any voice, within 10 dB", lambda row: row["loud"]),
    ):
        middle, error = with_error([mean(map(value, some)) for some in of.values()])
        lines.append([title, f"{100 * middle:.1f} ± {100 * error:.1f}"])
    most = sorted(pieces, key=lambda row: -row["heard"]["any voice"])[:8]
    return (
        table([f"{len(pieces)} pieces, {len(of)} groups", "of the seconds, %"], lines)
        + "\n\nThe most: "
        + ", ".join(
            f"{row['name']} {percent(row['heard']['any voice'])}" for row in most
        )
    )


def each_told(heard: list[dict]) -> str:
    return table(
        [
            "Take",
            "instrument",
            "group",
            "moves, cents",
            "vibrato, cents",
            "heard as a voice",
            "soft",
            "hard",
        ],
        [
            [
                take["name"],
                take["kind"],
                take["group"],
                f"{take['moves']:.1f}",
                f"{take['vibrato']:.0f}",
                *(
                    percent(take[way]) if take[way] is not None else "-"
                    for way in ("heard", SOFT, HARD)
                ),
            ]
            for take in sorted(heard, key=lambda take: -take["heard"])
            if take["heard"] >= 0.02 or take["moves"] >= MOVES_FROM  # noqa: PLR2004
        ],
    )


def main(argv: list[str] | None = None) -> None:  # noqa: C901
    parser = argparse.ArgumentParser(
        description=(
            "Whether an instrument with a played vibrato is heard as a voice: chamber"
            " pieces with every player on a track. Without a measure it prints what the"
            " kept rows say."
        )
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument("--measure", nargs="+", choices=MEASURES, default=[])
    parser.add_argument(
        "--beside",
        type=Path,
        nargs="+",
        default=[],
        help="weights whose kept rows these are set against, stretch by stretch",
    )
    parser.add_argument(
        "--card",
        action="store_true",
        help="on the card, by its rules, instead of on the processor",
    )
    parser.add_argument("--minutes", type=float, default=600)
    parser.add_argument(
        "--threads", type=int, choices=range(1, THREADS + 1), default=THREADS
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="only find the takes and their movement, without a network",
    )
    args = parser.parse_args(argv)
    run_idle()
    torch.set_num_threads(args.threads)
    until = waited_until(args.minutes)
    followed = followed_takes()
    if args.follow:
        some = [take for take in followed if sings(take)]
        for take in some:
            if take["moves"] >= MOVES_FROM:
                made_of(take["name"], Played.wave(None, take))
        return say(
            table(
                [
                    "Instrument",
                    "stretches",
                    "with held notes",
                    "moving",
                    "groups with a moving take",
                    "groups with a still one",
                ],
                [
                    [
                        kind,
                        sum(take["kind"] == kind for take in followed),
                        len(own := [take for take in some if take["kind"] == kind]),
                        sum(take["moves"] >= MOVES_FROM for take in own),
                        len(
                            {
                                take["group"]
                                for take in own
                                if take["moves"] >= MOVES_FROM
                            }
                        ),
                        len(
                            {
                                take["group"]
                                for take in own
                                if take["moves"] < MOVES_FROM
                            }
                        ),
                    ]
                    for kind in KINDS.values()
                ],
            )
        )
    if args.card:
        take_the_card()
    out = OUT / f"played-{kept_at(args.weights).name}"
    probe = Played(
        args.weights, out, torch.device("cuda" if args.card else "cpu"), until
    )
    group = {piece: take["group"] for take in takes() for piece in take["pieces"]}
    asked = {
        "takes": [(probe.take, take) for take in followed if sings(take)],
        "stilled": [
            (probe.stilled, take)
            for take in followed
            if sings(take) and take["moves"] >= MOVES_FROM
        ],
        "still ones": [
            (probe.stilled, take, (HARD,))
            for take in followed
            if sings(take)
            and take["kind"] in BOWS_AND_FLUTES
            and take["moves"] < MOVES_FROM
        ],
        "code alone": [
            (probe.code_alone, take)
            for take in followed
            if sings(take) and take["moves"] >= MOVES_FROM
        ],
        "moments": [(probe.moments, take) for take in followed if sings(take)],
        "pieces": [
            (probe.piece, number, path.relative_to(DATA).as_posix())
            for number, path in files_of(folder())[1].items()
        ],
    }
    for what in args.measure:
        begun = time.monotonic()
        for job, *of in asked[what]:
            if not probe.may_go_on():
                raise SystemExit(f"stopped in {what}")
            job(*of)
        say(
            time.strftime("%H:%M:%S"),
            what,
            f"measured in {(time.monotonic() - begun) / 60:.1f} minutes",
            flush=True,
        )
    rows = rows_of(out)
    if heard := heard_takes(rows, followed):
        if args.beside:
            say(
                beside_told(
                    heard,
                    {
                        f"{weights.parent.name}, {int(weights.stem.removeprefix('weights-')):,}": heard_takes(  # noqa: E501
                            rows_of(OUT / f"played-{kept_at(weights).name}"), followed
                        )
                        for weights in args.beside
                    },
                ),
                "",
                sep="\n",
            )
        say(
            takes_told(heard),
            within_told(heard),
            itself_told(heard),
            stilled_told(heard, rows),
            lost_when_hard(heard),
            each_told(heard),
            sep="\n\n",
        )
    if any(row["part"] == "piece" for row in rows):
        say("", pieces_told(rows, group), sep="\n")


if __name__ == "__main__":
    main()
