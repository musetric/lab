# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfilt
from scipy.stats import gamma

from musetric_toolkit.stem_sources.eyes import pause_music, pauses
from musetric_toolkit.stem_sources.eyes.pauses import RATE
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_sources.rounds import noise_bank

SETTINGS = catalog(
    "eyes",
    "pause_noise",
    "the songs whose band holds the singer and the songs that test the cleaner",
)
HERE = STEM_PROJECT / "tools" / "eyes"
WAITS = "a look at the sheets"
PURE, NO_VOICE = ("pure", "no-voice")
ONLY_FOR = {
    PURE: "Pure noise: may be learned from as the truth of the noise stem.",
    NO_VOICE: (
        "Only for the cleaner that works on a voice alone. A "
        "piece that holds the band, that was not asked for it, "
        "or whose track has a leak elsewhere (holds: band or "
        "not asked, leak_elsewhere: true) may never become a "
        "truth of the noise stem: sound from the headphones is "
        "an extra noisy double and no noise (the listener, "
        "2026-12-28)."
    ),
}
LEAST_SECONDS, TOUCH = (0.1, 0.02)
VOICE_IN_IT = {
    "another voice",
    "voice",
    "breath",
    "echo",
    "reverb",
    "tail",
    "t/k/p",
    "unknown",
    "whistle",
}
SONG_IN_IT = {*VOICE_IN_IT, "band", "click", "knock", "rustle", "other"}
SLOW, HIGH_PASS, ALIKE, SHARED_ENERGY = (4, 500.0, 0.7, 0.25)
TONE_SIZES, TONE_HZ, AROUND = ((16384, 4096), (40.0, 9000.0), 31)
CRITICAL_HZ, CRITICAL_SHARE, HEARD_DB, WINDOW_WIDTH = (100.0, 0.2, -6.0, 1.0)
WHINE, WHINE_OFF_HZ = (1000.0, 4.0)
FALSE_PER_LINE, LEAST_TONE_DB = (1e-07, 6.0)
MAINS, MAINS_TO_HZ, OFF_HZ, OFF_SHARE = ((50.0, 60.0), 1500.0, 1.5, 0.012)
PREDICTED, MOVES, WORTH_A_LEVEL = (6.0, 5.0, 4.0)
LEAK_UNDER_NOISE_DB = 20.0
LONGEST_TAIL_S, TAIL_FOR_SURE_S, SINKS_DB = (2.0, 0.3, 3.0)
TAIL_FROM_HZ, LOUD_STEP_S, LOUD_BEFORE_DB = (150, 0.02, 10.0)


def cleaner_tests() -> list[str]:
    return SETTINGS["cleaner_tests"]


def touching(piece: dict, places: list[tuple[float, float]]) -> bool:
    return any(
        (
            piece["from"] < last + TOUCH and first - TOUCH < piece["to"]
            for first, last in places
        )
    )


def spectrum(waves: list[np.ndarray], size: int) -> tuple[np.ndarray, float]:
    total, count = (np.zeros(size // 2 + 1), 0.0)
    for wave in waves:
        own = min(size, len(wave))
        starts = range(0, len(wave) - own + 1, max(1, own // 2))
        shape = np.hanning(own)
        for start in starts:
            total += (
                np.abs(np.fft.rfft(wave[start : start + own] * shape, size)) ** 2
                / (shape**2).sum()
            )
        count += (len(wave) - own) / own * 1.9 + 1
    return (total / max(count, 1), count)


def is_mains(hertz: float, bin_hz: float) -> bool:
    if hertz > MAINS_TO_HZ:
        return False
    off = max(OFF_HZ, bin_hz, OFF_SHARE * hertz)
    return any(
        abs(hertz - round(hertz / base) * base) <= off
        for base in MAINS
        if hertz > base / 2
    )


def is_whine(hertz: float, bin_hz: float) -> bool:
    return hertz > WHINE / 2 and abs(hertz - round(hertz / WHINE) * WHINE) <= max(
        WHINE_OFF_HZ, bin_hz
    )


def lone_tones(waves: list[np.ndarray], size: int) -> list[tuple[float, float]]:
    power, count = spectrum(waves, size)
    bin_hz, wide = (
        RATE / size,
        max(1.0, size / max(min(len(wave), size) for wave in waves)),
    )
    around = round(AROUND * wide) // 2 * 2 + 1
    lowest = max(TONE_HZ[0], around / 2 * bin_hz)
    noise = (
        median_filter(power, around, mode="nearest") / np.log(2)
        if count < 2
        else median_filter(power, around, mode="nearest") * count / gamma.median(count)
    )
    over, least = (
        power / (noise + 1e-30),
        max(gamma.isf(FALSE_PER_LINE, count) / count, 10 ** (LEAST_TONE_DB / 10)),
    )
    lobe, found = (max(2, round(2 * wide)), [])
    for line in np.flatnonzero(over > least):
        hertz = float(line * bin_hz)
        if (
            not lowest < hertz < TONE_HZ[1]
            or over[line]
            < over[max(0, line - around // 2) : line + around // 2 + 1].max()
        ):
            continue
        if is_mains(hertz, bin_hz * wide) or is_whine(hertz, bin_hz * wide):
            continue
        tone = (
            float((over[line - lobe : line + lobe + 1] - 1).clip(0).sum())
            * bin_hz
            / WINDOW_WIDTH
        )
        beside = 10 * np.log10(tone / max(CRITICAL_HZ, CRITICAL_SHARE * hertz))
        if beside >= HEARD_DB:
            found.append((round(hertz, 1), round(float(beside), 1)))
    return sorted(found, key=lambda tone: -tone[1])


def tones_in(waves: list[np.ndarray]) -> list[tuple[float, float]]:
    long = [wave for wave in waves if len(wave) >= TONE_SIZES[0]]
    return (lone_tones(long, TONE_SIZES[0]) if long else []) or lone_tones(
        waves, TONE_SIZES[1]
    )


def slowed(wave: np.ndarray) -> np.ndarray:
    return sosfilt(
        butter(4, HIGH_PASS, "highpass", fs=RATE / SLOW, output="sos"),
        resample_poly(wave, 1, SLOW),
    ).astype("float32")


class Track:

    def __init__(self, wave: np.ndarray):
        self.wave = wave
        self.size = 1 << int(np.ceil(np.log2(len(wave) + RATE)))
        self.spectrum = np.fft.rfft(wave, self.size)
        self.energy = np.concatenate([[0.0], np.cumsum(wave.astype("float64") ** 2)])

    def copies(
        self, piece: np.ndarray, own_at: int | None
    ) -> list[tuple[float, float]]:
        size, own = (len(piece), float((piece.astype("float64") ** 2).sum()))
        if len(self.wave) <= size or own <= 0:
            return []
        across = np.fft.irfft(
            self.spectrum * np.fft.rfft(piece, self.size).conj(), self.size
        )[: len(self.wave) - size]
        theirs = (
            self.energy[size : len(self.wave)] - self.energy[: len(self.wave) - size]
        )
        alike = np.where(
            theirs > SHARED_ENERGY * own,
            across / np.sqrt(np.maximum(theirs, 1e-20) * own),
            0,
        )
        if own_at is not None:
            alike[max(0, own_at - size) : own_at + size] = 0
        found = []
        while alike.max() > ALIKE and len(found) < 12:
            at = int(alike.argmax())
            found.append((at * SLOW / RATE, float(alike[at])))
            alike[max(0, at - size) : at + size] = 0
        return found


def once(pieces: list[dict], tracks: dict[str, Track]) -> tuple[list[dict], list[dict]]:
    kept, copies = ([], [])
    for piece in sorted(pieces, key=lambda piece: piece["from"] - piece["to"]):
        if any(
            (
                piece["track"] == name
                and piece["from"] < last
                and (first < piece["to"])
                for other in kept
                for name, first, last in other["copied"]
            )
        ):
            copies.append(piece)
            continue
        first, last = (round(piece[end] * RATE / SLOW) for end in ("from", "to"))
        wave = tracks[piece["track"]].wave[first:last]
        copied = [
            (name, at, at + piece["to"] - piece["from"])
            for name, track in tracks.items()
            for at, _ in track.copies(wave, first if name == piece["track"] else None)
        ]
        kept.append({**piece, "copied": copied})
    return (kept, copies)


def limited(pieces: list[dict], left: float) -> tuple[list[dict], float]:
    kept, over = ([], 0.0)
    for piece in sorted(pieces, key=lambda piece: piece["from"] - piece["to"]):
        long = min(piece["to"] - piece["from"], left)
        if long >= LEAST_SECONDS:
            kept.append({**piece, "to": round(piece["from"] + long, 2)})
            left -= long
        over += piece["to"] - piece["from"] - max(long, 0) * (long >= LEAST_SECONDS)
    return (sorted(kept, key=lambda piece: piece["from"]), over)


def heard_in(
    wave: np.ndarray, other: np.ndarray, pieces: list[dict], loud: float, by_level: bool
) -> dict:
    places = [(piece["from"], piece["to"]) for piece in pieces]
    other = np.resize(other, len(wave)) if len(other) < len(wave) / 2 else other
    found = {
        "predicted": pause_music.predicted(
            *(
                resample_poly(each, 160, 441).astype("float32")
                for each in (wave, other)
            ),
            places,
            WORTH_A_LEVEL,
        ),
        "moves": None,
    }
    if by_level:
        mask = (
            pause_music.mask_of(places, len(wave), RATE)[pauses.HOP // 2 :: pauses.HOP]
            > 0.99
        )
        found["moves"] = pause_music.moves_together(
            pause_music.levels(wave, loud),
            pause_music.levels(other, pauses.noise.loudness(other)),
            mask,
        )
    return found


def is_heard(found: dict) -> bool:
    return any(
        (
            found[way] is not None and found[way]["score"] >= least
            for way, least in (("predicted", PREDICTED), ("moves", MOVES))
        )
    )


def marked(
    folder: Path, owner: Path, own: Path
) -> dict[tuple[str, str], list[tuple[float, float, str]]]:
    out = defaultdict(list)
    for row in json.loads(own.read_text(encoding="utf-8")):
        out[row["song"], row["track"]].append((row["from"], row["to"], row["kind"]))
    for path in sorted((folder.parent / "near").glob("marks-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line.strip() else {}
            if row.get("kind") in SONG_IN_IT:
                out[row["song"], row["track"]].append(
                    (float(row["from"]), float(row["to"]), row["kind"])
                )
    for row in json.loads(owner.read_text(encoding="utf-8")):
        if "from" in row and "breath" in row["kinds"]:
            out[row["song"], row["track"]].append(
                (float(row["from"]), float(row["to"]), "breath")
            )
    return out


def level_at(wave: np.ndarray, hertz: float, rate: int) -> float:
    shape = np.hanning(len(wave))
    return float(
        20
        * np.log10(
            np.abs(
                (
                    wave
                    * shape
                    * np.exp(-2j * np.pi * hertz * np.arange(len(wave)) / rate)
                ).sum()
            )
            / shape.sum()
            + 1e-12
        )
    )


def may_be_a_tail(wave: np.ndarray, rate: int, tones: list, since: float) -> bool:
    if not tones or since > LONGEST_TAIL_S:
        return False
    half = len(wave) // 2
    return since < TAIL_FOR_SURE_S or any(
        level_at(wave[:half], tone[0], rate) - level_at(wave[-half:], tone[0], rate)
        > SINKS_DB
        for tone in tones
    )


def still_falls(before: np.ndarray, wave: np.ndarray, rate: int) -> bool:
    heard = np.square(
        sosfilt(
            butter(2, TAIL_FROM_HZ, "highpass", fs=rate, output="sos"),
            np.concatenate([before, wave]),
        )
    )
    step, third, first = (round(LOUD_STEP_S * rate), len(wave) // 3, len(before))
    loudest = max(
        (heard[at : at + step].mean() for at in range(0, first - step + 1, step)),
        default=0.0,
    )
    start, end, whole = (
        float(part.mean()) + 1e-20
        for part in (heard[first : first + third], heard[-third:], heard[first:])
    )
    return loudest > whole * 10 ** (LOUD_BEFORE_DB / 10) and start > end * 10 ** (
        SINKS_DB / 10
    )


def without_tails(
    rows: list[dict], ends: dict[tuple[str, str], list[float]]
) -> tuple[list[dict], list[dict], list[dict]]:
    kept, tails, falling = ([], [], [])
    for row in rows:
        ended = [
            end for end in ends[row["song"], row["track"]] if end <= row["from"] + 0.02
        ]
        since = row["from"] - max(ended) if ended else LONGEST_TAIL_S * 2
        path = pauses.DATA / row["file"]
        rate = sf.info(path).samplerate
        start, stop = (round(row["from"] * rate), round(row["to"] * rate))
        first = max(0, start - round(TAIL_FOR_SURE_S * rate))
        wave = sf.read(path, start=first, stop=stop, always_2d=True)[0].mean(1)
        before, wave = (wave[: start - first], wave[start - first :])
        (
            tails
            if may_be_a_tail(wave, rate, row["tones"], since)
            else falling if still_falls(before, wave, rate) else kept
        ).append(row)
    return (kept, tails, falling)


def deep_enough(row: dict) -> bool:
    known = [
        level[0] for level in (row.get("leak_under_singing") or {}).values()
    ] + list(row["leak_in_pauses"].values())
    return not known or (
        None not in known
        and row["noise_db"] is not None
        and (max(known) <= row["noise_db"] - LEAK_UNDER_NOISE_DB)
    )


def half_of(
    song: str, singers: set[str], halves: dict[str, str], check: set[str]
) -> str:
    if song in cleaner_tests() or singers & check:
        return "testing"
    known = {halves[singer] for singer in singers if singer in halves}
    return "testing" if "testing" in known else "learning"


def holds(
    piece: dict, asked: bool, heard: bool, seen: list[tuple[float, float, str]]
) -> list[str]:
    out = ["tone"] if piece["tones"] else []
    if heard or touching(piece, [place[:2] for place in seen if place[2] == "band"]):
        out.append("band")
    if not asked and "band" not in out:
        out.append("not asked")
    return out or ["pure"]


def asked_for(task: dict) -> str:
    told = {key: value for key, value in task.items() if key != "kept"}
    return hashlib.sha256(json.dumps(told, sort_keys=True).encode()).hexdigest()[:12]


def kept(task: dict) -> list:
    path = task["kept"] / f"{task['song']}-{asked_for(task)}.json"
    if not path.exists():
        path.write_text(json.dumps(of_song(task)), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def of_song(task: dict) -> tuple[list[dict], list[dict], dict, list[str]]:  # noqa: C901
    pauses.idle()
    song, voices, stems, sieve = (
        task["song"],
        task["voices"],
        task["stems"],
        task["sieve"],
    )
    out, asked, lost, said = ([], [], defaultdict(lambda: [0, 0.0]), [])

    def leave(reason: str, pieces: list[dict]) -> None:
        lost[reason][0] += len(pieces)
        lost[reason][1] += sum(piece["to"] - piece["from"] for piece in pieces)

    waves = {
        name: pause_music.read(pauses.DATA / stem["file"])
        for name, stem in stems.items()
    }
    for name, pieces in voices.items():
        whole = [
            waves[name][round(piece["from"] * RATE) : round(piece["to"] * RATE)]
            for piece in pieces
        ]
        tones = tones_in(whole)
        for piece, wave in zip(pieces, whole, strict=False):
            piece["tones"] = tones[:3] or tones_in([wave])[:3]
            piece["file_only"] = noise_bank.of_the_file(wave[:, None], RATE)
    everything = [piece for pieces in voices.values() for piece in pieces]
    leave(
        "the file's own noise over 16 kHz",
        [piece for piece in everything if piece["file_only"]],
    )
    everything = [piece for piece in everything if not piece["file_only"]]
    if sieve == PURE:
        leave("a lone tone", [piece for piece in everything if piece["tones"]])
        everything = [piece for piece in everything if not piece["tones"]]
    everything, copies = once(
        everything,
        {
            name: Track(slowed(wave))
            for name, wave in waves.items()
            if name != "instrumental"
        },
    )
    leave("a copy of a piece that is taken", copies)
    left = []
    for name in voices:
        pieces = [piece for piece in everything if piece["track"] == name]
        if not pieces:
            continue
        loud = 10 ** (pieces[0]["loud_db"] / 10)
        own = {
            other: heard_in(waves[name], wave, pieces, loud, other == "instrumental")
            for other, wave in waves.items()
            if other != name
        }
        guests = [other for other, found in own.items() if is_heard(found)]
        asked.append(
            {
                "song": song,
                "track": name,
                "seconds": round(
                    sum(piece["to"] - piece["from"] for piece in pieces), 1
                ),
                "own": own,
            }
        )
        said.append(
            f"{song} {name} {len(pieces)} {asked[-1]['seconds']} heard: {guests} { {other: [found[way] and found[way]['score'] for way in ('predicted', 'moves')] for other, found in own.items()}}"  # noqa: E501
        )
        if guests and sieve == PURE:
            leave("the band or another voice lies under it", pieces)
        elif set(guests) - {"instrumental"}:
            leave("another voice lies under it", pieces)
        else:
            band = own.get("instrumental")
            left += [
                {
                    **piece,
                    "holds": holds(
                        piece,
                        band is not None and band["predicted"] is not None,
                        "instrumental" in guests,
                        task["seen"].get(name, []),
                    ),
                }
                for piece in pieces
            ]
    in_bank = {
        name: [tuple(place) for place in places]
        for name, places in task["in_bank"].items()
    }
    taken = 0.0
    if sieve == PURE:
        leave(
            "in the bank already",
            [
                piece
                for piece in left
                if touching(piece, in_bank.get(piece["track"], []))
            ],
        )
        left = [
            piece
            for piece in left
            if not touching(piece, in_bank.get(piece["track"], []))
        ]
        taken = sum(
            (last - first for places in in_bank.values() for first, last in places)
        )
    left, over = limited(left, noise_bank.MOST_OF_ONE_S - taken)
    lost["over the limit of one recording"][1] += over
    digests = {
        name: hashlib.sha256(
            (pauses.DATA / stems[name]["file"]).read_bytes()
        ).hexdigest()
        for name in {piece["track"] for piece in left}
    }
    for piece in left:
        name = piece["track"]
        wave = waves[name][round(piece["from"] * RATE) : round(piece["to"] * RATE)]
        row = {
            "song": song,
            "singer": task["singer"],
            "track": name,
            "file": stems[name]["file"],
            "what": "voice",
            "sha256": digests[name],
            "from": piece["from"],
            "to": piece["to"],
            "steady": True,
            "by": "calm by rule, a part of them looked at",
            **noise_bank.told(wave[:, None], RATE, piece["loud_db"]),
            "between": piece["between"],
            "holds": piece["holds"],
            "tones": piece["tones"][:2],
            "in_bank": touching(piece, in_bank.get(name, [])),
            "leak_elsewhere": name in task["leaky"],
        }
        out.append(row)
    return (out, asked, dict(lost), said)


def main() -> None:  # noqa: C901, PLR0912, PLR0915
    parser = argparse.ArgumentParser(
        description=(
            "Collect the calm stretches of the pauses as noise to "
            "learn from, by one of two sieves. Pure: nothing but "
            "noise, from tracks without a leak. No voice: whatever "
            "is not a voice, also with a tone or the band under it, "
            "for a network that cleans a voice."
        )
    )
    parser.add_argument("songs", type=Path)
    parser.add_argument("--sieve", choices=(PURE, NO_VOICE), required=True)
    parser.add_argument("--folder", type=Path, default=pauses.DATA / "eyes" / "pauses")
    parser.add_argument(
        "--sources", type=Path, default=pauses.DATA / "noise-bank" / "sources.json"
    )
    parser.add_argument(
        "--leaks", type=Path, default=pauses.DATA / "queue" / "bleed.json"
    )
    parser.add_argument(
        "--check", type=Path, default=HERE.parent / "train" / "check_songs.json"
    )
    parser.add_argument(
        "--bank", type=Path, default=HERE.parent / "rounds" / "noise_bank.json"
    )
    parser.add_argument(
        "--owner", type=Path, default=HERE.parent / "rounds" / "noise_marks.json"
    )
    parser.add_argument(
        "--marks",
        type=Path,
        default=HERE / "pause_marks.json",
        help="places that eyes threw out of an earlier list",
    )
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument(
        "--heard", type=Path, required=True, help="what was found under the pieces"
    )
    parser.add_argument(
        "--leaky",
        type=Path,
        help=(
            "with the pure sieve: ask instead the tracks that are "
            "no source or not sure, by this table of leaks, where "
            "the known leak lies far enough under the noise"
        ),
    )
    parser.add_argument(
        "--looked",
        action="store_true",
        help="the sheets have been looked at, so nothing waits any more",
    )
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    SETTINGS.check()
    sources = {
        (row["song"], row["track"]): row
        for row in json.loads(args.sources.read_text(encoding="utf-8"))
        if row.get("what", "voice") == "voice"
    }
    songs = {
        song["song"]: song
        for song in json.loads(args.songs.read_text(encoding="utf-8"))
    }
    bank = [
        row
        for row in json.loads(args.bank.read_text(encoding="utf-8"))["pieces"]
        if row["steady"]
    ]
    halves, singers = (
        defaultdict(set),
        {row["song"]: row["singer"] for row in sources.values()},
    )
    for row in sources.values():
        halves[row["singer"]].add(row["half"])
    halves = {
        singer: "testing" if "testing" in both and len(both) == 1 else "learning"
        for singer, both in halves.items()
    }
    check = {
        row["singer"] for row in json.loads(args.check.read_text(encoding="utf-8"))
    }
    another = {
        (row["song"], row["track"])
        for row in json.loads(args.leaks.read_text(encoding="utf-8"))
        if row["found"] and row["source"] in ("dry_lead", "double_harmony", "backing")
    }
    leaky = (
        {
            (row["song"], row["voice"]): row
            for row in map(
                json.loads, args.leaky.read_text(encoding="utf-8").splitlines()
            )
        }
        if args.leaky
        else {}
    )
    marks, tracks, lost = (
        marked(args.folder, args.owner, args.marks),
        defaultdict(lambda: defaultdict(list)),
        defaultdict(lambda: [0, 0.0]),
    )
    another |= {
        place
        for place, seen in marks.items()
        if any((kind == "another voice" for _, _, kind in seen))
    }
    bad = SONG_IN_IT if args.sieve == PURE else VOICE_IN_IT
    for line in (args.folder / "calm.jsonl").read_text(encoding="utf-8").splitlines():
        piece = json.loads(line)
        place = (piece["song"], piece["track"])
        source, reason = (sources.get(place), None)
        a_source = source is not None and noise_bank.is_sure(source)
        if leaky and a_source:
            reason = "a track that is a source already"
        elif leaky and (not deep_enough(leaky[place])):
            reason = "the known leak is not far enough under the noise"
        elif args.sieve == PURE and (not leaky) and (not a_source):
            reason = "a track with a leak, or not sure"
        elif (args.sieve == NO_VOICE or leaky) and (
            place in another or place[0] in SETTINGS["band_holds_the_singer"]
        ):
            reason = "another voice leaks into the track"
        elif (
            source and touching(piece, [tuple(skip) for skip in source.get("skip", [])])
        ) or touching(piece, [seen[:2] for seen in marks[place] if seen[2] in bad]):
            reason = "marked by an eye or the listener"
        if reason:
            lost[reason][0] += 1
            lost[reason][1] += piece["to"] - piece["from"]
        else:
            tracks[place[0]][place[1]].append(piece)
    folder, tasks, half = (args.list.with_suffix(""), [], {})
    folder.mkdir(exist_ok=True)
    for song, voices in tracks.items():
        names = {
            singers.get(song, songs[song]["singer"]),
            *(songs[song].get("heard") or {}).get("voices", []),
        }
        half[song] = (
            None
            if args.sieve == NO_VOICE and song in cleaner_tests()
            else next(
                (row["half"] for row in sources.values() if row["song"] == song), None
            )
        )
        half[song] = half[song] or half_of(song, names, halves, check)
        tasks.append(
            {
                "song": song,
                "voices": dict(voices),
                "stems": songs[song]["stems"],
                "sieve": args.sieve,
                "kept": folder,
                "singer": singers.get(song)
                or " and ".join((songs[song].get("heard") or {}).get("voices", []))
                or songs[song]["singer"],
                "seen": {track: marks[song, track] for track in voices},
                "leaky": [track for track in voices if (song, track) not in sources],
                "in_bank": {
                    track: [
                        (row["from"], row["to"])
                        for row in bank
                        if (row["song"], row["track"]) == (song, track)
                    ]
                    for track in voices
                },
            }
        )
    out, asked = ([], [])
    with ProcessPoolExecutor(args.jobs) as pool:
        for rows, heard, gone, said in pool.map(kept, tasks):
            out += [
                {
                    **row,
                    "half": half[row["song"]],
                    "sure": args.looked,
                    **({} if args.looked else {"waits": [WAITS]}),
                }
                for row in rows
            ]
            asked += heard
            for reason, (count, seconds) in gone.items():
                lost[reason][0] += count
                lost[reason][1] += seconds
            emit("\n".join(said) or "nothing left of a song", flush=True)
    ends = defaultdict(list)
    for line in (args.folder / "map.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["in"][0] > 0:
            ends[row["song"], row["track"]].append(row["in"][0])
    out, *gone = without_tails(out, ends)
    for reason, rows in zip(
        ("a tone that may be the tail of a voice", "still falls after something loud"),
        gone,
        strict=False,
    ):
        lost[reason] = [len(rows), sum(row["to"] - row["from"] for row in rows)]
    args.list.write_text(
        '{\n "only_for": '
        + json.dumps(ONLY_FOR[args.sieve])
        + ',\n "pieces": [\n  '
        + ",\n  ".join(json.dumps(row, ensure_ascii=False) for row in out)
        + "\n ]\n}\n",
        encoding="utf-8",
        newline="\n",
    )
    args.heard.write_text(
        "\n".join(json.dumps(row) for row in asked) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    emit(
        len(out),
        "pieces,",
        round(sum(row["to"] - row["from"] for row in out), 1),
        "s; left out:",
    )
    for reason, (count, seconds) in sorted(lost.items(), key=lambda row: -row[1][1]):
        emit(f"  {reason}: {count} pieces, {seconds:.1f} s")


if __name__ == "__main__":
    main()
