# ruff: noqa: PLR0913, PLR2004
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from musetric_toolkit.stem_sources.clean.bank import (
    BANK,
    DATA,
    LEARNING,
    LISTED,
    NEW_TO_THE_NETWORKS,
    PAUSES,
    REST_BESIDE,
    SEEN,
    SONGS,
    TESTING,
    allowed,
)
from musetric_toolkit.stem_sources.clean.beside import give_way
from musetric_toolkit.stem_sources.clean.networks import loaded
from musetric_toolkit.stem_sources.clean.sounds import end_to_end, looped, read
from musetric_toolkit.stem_sources.clean.stems_apart import (
    MOMENT,
    Bank,
    CleanRecipe,
    StemsApart,
    kind_of_voice,
    loud_power,
    power_of_moments,
)
from musetric_toolkit.stem_sources.clean.train_cleaner import bank_of
from musetric_toolkit.stem_sources.locations import STEM_PROJECT, catalog
from musetric_toolkit.stem_sources.output import emit
from musetric_toolkit.stem_training.cleaner import NOISE, REVERB
from musetric_toolkit.stem_training.examples import (
    FULL,
    TAIL,
    decibels,
    through_headphones,
)
from musetric_toolkit.stem_training.recorded_room import recorded_room
from musetric_toolkit.stem_training.song_unet import RATE

SETTINGS = catalog("clean", "check_cleaner")
ROOT = STEM_PROJECT
if __name__ == "__main__":
    give_way()
SECONDS = 30
UNDER = (30.0, 45.0, 60.0)
WET_DB = (-8.0, -14.0, -20.0)
SINGS_DB, PAUSE_DB = (-20.0, -35.0)
NOBODY_SINGS_HERTZ = 60
AIRY_HERTZ, AIRY_SHARE = (2500, 0.6)
S_DB, BREATH_DB = (-25.0, (-45.0, -25.0))
WHISPERS = tuple(SETTINGS.get("whispers", []))
VOICES_OF_A_NOISE = 3
LONG_PAUSE, LAST_MOMENTS = (15, 8)
NAMED_BREATHS = (
    (
        SETTINGS.get("named_breaths_2", "unconfigured-named_breaths_2"),
        "dry_lead",
        269.6,
        272.6,
    ),
    (
        SETTINGS.get("named_breaths_3", "unconfigured-named_breaths_3"),
        "dry_lead",
        219.5,
        222.5,
    ),
    (
        SETTINGS.get("named_breaths_4", "unconfigured-named_breaths_4"),
        "double_harmony",
        186.0,
        190.0,
    ),
    (
        SETTINGS.get("named_breaths_5", "unconfigured-named_breaths_5"),
        "dry_lead",
        79.5,
        82.5,
    ),
    (
        SETTINGS.get("named_breaths_6", "unconfigured-named_breaths_6"),
        "dry_lead",
        19.5,
        28.0,
    ),
    (
        SETTINGS.get("named_breaths_7", "unconfigured-named_breaths_7"),
        "dry_lead",
        101.5,
        107.0,
    ),
)
LEAST_MARKED, NOTHING_DB = (1.5, -99.0)
QUIET_VOICE_DB, LEAST_HELD = (-48.0, 2.0)
AROUND_A_BREATH, BESIDE_IT, OVER_ITS_NOISE_DB = (5.0, (0.05, 1.0), 6.0)
FILTERED = DATA / "cleaned" / "work" / "leaks"
BEHIND, SECOND = ((30.0, 45.0, 60.0), (15.0, 25.0, 35.0))
OF_THE_VOICE, SURE_OF_IT, OVER_THE_NOISE_DB, A_STROKE_OVER_DB, FOUND = (
    ("breath", "consonant"),
    0.7,
    10.0,
    3.0,
    50.0,
)
EVEN_HERTZ = (
    60,
    120,
    200,
    300,
    450,
    700,
    1000,
    1500,
    2200,
    3200,
    4500,
    6500,
    9000,
    12000,
    16000,
)
BARS = {
    "noise less": 10.0,
    "voice in the noise": -40.0,
    "airy lost": 1.0,
    "reverb less": 6.0,
    "voice in the reverb": -25.0,
    "clean voice": -40.0,
    "band in the noise": -40.0,
}
REVERB_HEARD = ("reverb or echo", "room")


def told(power: float | torch.Tensor) -> float:
    return float(10 * torch.log10(torch.as_tensor(power).double() + 1e-14))


def ratio(part: torch.Tensor, whole: torch.Tensor) -> float:
    return round(told(part.sum()) - told(whole.sum()), 1)


class Network:

    def __init__(self, model) -> None:
        self.model = model

    def __call__(self, parts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        names, waves = (list(parts), torch.stack(list(parts.values())))
        whole = waves.sum(0)
        if self.model:
            found = self.model.taken_out(whole, waves, batch=2)
        else:
            found = self.ideal(parts, waves)
        return dict(zip(names, found, strict=False))

    def ideal(
        self, parts: dict[str, torch.Tensor], waves: torch.Tensor
    ) -> torch.Tensor:
        window = torch.hann_window(4096, device=waves.device)
        spectra = torch.stft(
            waves.flatten(0, 1), 4096, 882, window=window, return_complex=True
        ).unflatten(0, waves.shape[:2])
        power, names = (spectra.abs().square(), list(parts))
        out = []
        for name in ("reverb", "noise"):
            mask = (
                power[names.index(name)]
                > waves.new_zeros(1)
                + sum(power[at] for at in range(len(names)) if names[at] != name)
                if name in names
                else torch.zeros_like(power[0], dtype=torch.bool)
            )
            out.append(
                torch.istft(
                    (spectra * mask).flatten(0, 1),
                    4096,
                    882,
                    window=window,
                    length=waves.shape[-1],
                ).reshape(waves.shape)
            )
        return torch.stack(out, 1)


def cells(wave: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(4096, device=wave.device)
    return (
        torch.stft(wave, 4096, MOMENT, window=window, return_complex=True)
        .abs()
        .square()
        .sum(0)[..., 2:-2]
    )


def moments_where(
    voice: torch.Tensor, under: float
) -> tuple[torch.Tensor, torch.Tensor]:
    level = 10 * torch.log10(power_of_moments(voice) / loud_power(voice) + 1e-12)
    floor = (
        level[level > -110].quantile(0.02)
        if (level > -110).any()
        else level.new_tensor(-110.0)
    )
    return (level > SINGS_DB, level < min(PAUSE_DB, max(-under, float(floor)) + 6))


def lasting(where: torch.Tensor, moments: int) -> torch.Tensor:
    held = (
        torch.nn.functional.avg_pool1d(where.float()[None, None], moments, 1)
        > 1 - 0.5 / moments
    )
    return (
        torch.nn.functional.conv_transpose1d(
            held.float(), held.new_ones(1, 1, moments, dtype=torch.float32)
        )[0, 0]
        > 0.5
    )


def where_sung(wave: torch.Tensor) -> float:
    power = torch.fft.rfft(wave).abs().square().sum(0)
    sung = (
        torch.fft.rfftfreq(wave.shape[1], 1 / RATE, device=wave.device)
        >= NOBODY_SINGS_HERTZ
    )
    return float(
        wave.square().mean() * power[sung].sum() / power.sum().clamp(min=1e-20)
    )


def under_it_where_sung(lost: torch.Tensor, voice: torch.Tensor) -> float:
    return round(told(where_sung(lost)) - told(voice.square().mean()), 1)


def noise_trial(
    network: Network, voice: torch.Tensor, noise: torch.Tensor, under: float
) -> dict:
    laid = noise * loud_power(voice).sqrt() * decibels(-under)
    found = network({"voice": voice, "noise": laid})
    left, lost = (laid - found["noise"].sum(0), found["voice"][NOISE])
    sings, rests = moments_where(voice, under)
    before, after = (power_of_moments(laid), power_of_moments(left))
    row = {"under": under, "all": -ratio(after, before)}
    if rests.sum() >= 25:
        row["pauses"] = -ratio(after[rests], before[rests])
    long = lasting(rests, LONG_PAUSE)
    if long.sum() >= 25:
        row["long pauses"] = -ratio(after[long], before[long])
    if sings.sum() >= 25:
        row["singing"] = -ratio(after[sings], before[sings])
        noisy, clear, still = (cells(laid), cells(voice), cells(left))
        shown = sings[2 : 2 + noisy.shape[1]]
        over = (noisy > clear)[:, : len(shown)] & shown
        row["heard cells"], row["share heard"] = (
            -ratio(still[:, : len(shown)][over], noisy[:, : len(shown)][over]),
            round(
                float(
                    noisy[:, : len(shown)][over].sum()
                    / noisy[:, : len(shown)][:, shown].sum()
                ),
                3,
            ),
        )
    row["voice in the noise"] = round(
        told(lost.square().mean()) - told(voice.square().mean()), 1
    )
    row["where sung"] = under_it_where_sung(lost, voice)
    row["airy lost"] = airy_lost(voice, lost, under)
    row["taken from"] = taken_from(voice, lost)
    return row


def without_the_depth(wave: torch.Tensor) -> torch.Tensor:
    spectrum = torch.fft.rfft(wave)
    return torch.fft.irfft(
        spectrum
        * (
            torch.fft.rfftfreq(wave.shape[1], 1 / RATE, device=wave.device)
            >= NOBODY_SINGS_HERTZ
        ),
        n=wave.shape[1],
    )


def airy_share(voice: torch.Tensor) -> torch.Tensor:
    count = voice.shape[1] // MOMENT
    window = torch.hann_window(MOMENT, device=voice.device)
    power = (
        torch.fft.rfft(voice[:, : count * MOMENT].reshape(2, count, MOMENT) * window)
        .abs()
        .square()
        .sum(0)
    )
    return power[
        :, torch.fft.rfftfreq(MOMENT, 1 / RATE, device=voice.device) >= AIRY_HERTZ
    ].sum(1) / power.sum(1).clamp(min=1e-12)


def taken_from(voice: torch.Tensor, lost: torch.Tensor) -> dict[str, list[float]]:
    level, airy = (
        10 * torch.log10(power_of_moments(voice) / loud_power(voice) + 1e-12),
        airy_share(voice),
    )
    gone, own = (power_of_moments(without_the_depth(lost)), power_of_moments(voice))
    sings, sounds = (level > SINGS_DB, level > BREATH_DB[0])
    after = torch.stack(
        [torch.roll(sounds, -shift) for shift in range(1, LAST_MOMENTS + 1)]
    )
    ends = sounds & ~sings & (~after).any(0)
    found = {}
    for name, where in (
        ("singing", sings),
        ("breath", (airy > AIRY_SHARE) & sounds & (level <= BREATH_DB[1])),
        ("ends of phrases", ends),
    ):
        if where.sum() >= 10:
            found[name] = [
                round(
                    max(NOTHING_DB, told(gone[where].mean()) - told(loud_power(voice))),
                    1,
                ),
                round(
                    max(NOTHING_DB, told(gone[where].sum()) - told(own[where].sum())), 1
                ),
            ]
    return found


def airy_lost(
    voice: torch.Tensor, lost: torch.Tensor, under: float
) -> dict[str, float]:
    share = airy_share(voice)
    level = 10 * torch.log10(power_of_moments(voice) / loud_power(voice) + 1e-12)
    gone, told_of = (power_of_moments(lost), {})
    clear = -under + 10
    for name, low, high in (
        ("s", max(S_DB, clear), 50.0),
        ("breath", max(BREATH_DB[0], clear), BREATH_DB[1]),
        ("breath near the noise", BREATH_DB[0], min(BREATH_DB[1], clear)),
    ):
        where = (share > AIRY_SHARE) & (level > low) & (level <= high)
        if where.sum() >= 10:
            told_of[name] = round(
                100 * float(gone[where].sum() / power_of_moments(voice)[where].sum()), 2
            )
    return told_of


def reverb_trial(
    network: Network, voice: torch.Tensor, echo: torch.Tensor, wet_db: float
) -> dict:
    size = voice.shape[1] + TAIL
    room = torch.fft.irfft(
        torch.fft.rfft(voice, n=size) * torch.fft.rfft(echo, n=size), n=size
    )[:, : voice.shape[1]] * decibels(wet_db)
    found = network({"voice": voice, "reverb": room})
    left, dry = (room - found["reverb"].sum(0), found["voice"])
    sings, _ = moments_where(voice, 60.0)
    before, after = (power_of_moments(room), power_of_moments(left))
    return {
        "wet_db": wet_db,
        "less": -ratio(after, before),
        "less in the singing": (
            -ratio(after[sings], before[sings]) if sings.any() else None
        ),
        "less elsewhere": (
            -ratio(after[~sings], before[~sings]) if (~sings).any() else None
        ),
        "voice in the reverb": round(
            told(dry[REVERB].square().mean()) - told(voice.square().mean()), 1
        ),
        "voice in the noise": round(
            told(dry[NOISE].square().mean()) - told(voice.square().mean()), 1
        ),
    }


def alone(network: Network, voice: torch.Tensor) -> dict:
    found = network({"voice": voice})["voice"]
    return {
        name: round(told(found[at].square().mean()) - told(voice.square().mean()), 1)
        for name, at in (("reverb", REVERB), ("noise", NOISE))
    } | {
        "where sung": under_it_where_sung(found[NOISE], voice),
        "airy lost": airy_lost(voice, found[NOISE], 80.0),
        "taken from": taken_from(voice, found[NOISE]),
    }


def voices_of(bank: Bank, examples: StemsApart) -> list[tuple[str, dict, torch.Tensor]]:
    found = []
    for kind, singers in sorted(bank.voices.items()):
        for at, (singer, rows) in enumerate(sorted(singers.items())):
            draw = np.random.default_rng([7, at, len(kind)])
            rows = sorted(rows, key=lambda row: row["name"])  # noqa: PLW2901
            for row in rows if "leads" in kind else rows[:1]:
                wave, own = (
                    (examples.contiguous(row, SECONDS * RATE, draw)[0], row["own_db"])
                    if "leads" in kind
                    else examples.joined(rows, SECONDS * RATE, draw)
                )
                if float(wave.abs().max()) > 0:
                    found.append(
                        (
                            row["name"] if "leads" in kind else singer,
                            {
                                "sung": kind_of_voice(row),
                                "own": round(own, 1),
                                "dry": row["dry"],
                            },
                            wave.expand(2, -1),
                        )
                    )
    return found


def whispers(device: torch.device) -> list[tuple[str, dict, torch.Tensor]]:
    found = []
    for name in WHISPERS:
        wave = read(DATA / "round-19" / "clips" / f"{name}.flac").to(device)
        found.append(
            (
                name,
                {"sung": "whisper", "own": 0.0, "dry": False},
                wave.expand(2, -1) if len(wave) == 1 else wave,
            )
        )
    return found


def held_noises(bank: Bank) -> list[tuple[str, str, torch.Tensor]]:
    found = []
    own = {
        song: [row for rows in tracks.values() for row in rows]
        for song, tracks in bank.noises["real"].items()
    }
    for source, groups in (("real", own), ("recorded", bank.noises["recorded"])):
        for name, rows in sorted(groups.items()):
            row = max(rows, key=lambda row: row["seconds"])
            piece = bank.cut(row["name"], 0, 60 * RATE)
            piece = piece.expand(2, -1) if len(piece) == 1 else piece
            length = SECONDS * RATE
            wave = (
                piece[:, :length]
                if piece.shape[1] >= length
                else looped(piece, length, np.random.default_rng(3))
            )
            found.append(
                (
                    name,
                    row["kind"] if source == "real" else row.get("of", row["kind"]),
                    wave / wave.square().mean().sqrt(),
                )
            )
    return found


def under_voices(
    part: str,
    noises: list[tuple[str, str, torch.Tensor]],
    levels: tuple[float, ...],
    examples: StemsApart,
    network: Network,
    rows: list[dict],
    quietest: float = 0.0,
) -> None:
    voices = [
        voice
        for voice in voices_of(examples.bank, examples)
        if voice[1]["own"] <= quietest
    ]
    for at, (name, kind, noise) in enumerate(noises):
        for shift in range(VOICES_OF_A_NOISE):
            singer, about, voice = voices[
                (at * VOICES_OF_A_NOISE + shift) % len(voices)
            ]
            for under in levels:
                rows.append(
                    {
                        "part": part,
                        "noise": name,
                        "kind": kind,
                        "voice": singer,
                        **about,
                        **noise_trial(network, voice, noise, under),
                    }
                )


def steady(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    under_voices("noise", held_noises(examples.bank), UNDER, examples, network, rows)


def laid_noises(
    rows: list[dict], half: str, device: torch.device
) -> list[tuple[str, str, torch.Tensor]]:
    own, found = (
        StemsApart(
            Bank({"voices": (), "rooms": (), "noises": rows}, BANK, half, device, []),
            CleanRecipe(),
        ),
        [],
    )
    for track, pieces in sorted(own.laid.items()):
        if sum(row["seconds"] for row in pieces) >= LEAST_HELD:
            wave = (
                end_to_end(
                    own.bank.pieces(pieces), SECONDS * RATE, np.random.default_rng(3)
                )
                .to(device)
                .expand(2, -1)
            )
            found.append((track, pieces[0]["kind"], wave / wave.square().mean().sqrt()))
    return found


def learned(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    under_voices(
        "learned noise",
        laid_noises(listed["noises"], LEARNING, examples.device),
        UNDER[1:2],
        examples,
        network,
        rows,
        QUIET_VOICE_DB,
    )


def held(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    under_voices(
        "held noise",
        laid_noises(listed["held noises"], TESTING, examples.device),
        examples.levels,
        examples,
        network,
        rows,
        QUIET_VOICE_DB,
    )


def quiet_voices(examples: StemsApart) -> list[tuple[str, dict, torch.Tensor]]:
    return [
        voice
        for voice in voices_of(examples.bank, examples)
        if voice[1]["own"] <= QUIET_VOICE_DB
    ]


def behind(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    voices = quiet_voices(examples)
    for at, name in enumerate(sorted(examples.bank.bands)):
        whole = examples.bank.bands[name].shape[1]
        band = examples.band_at(
            name, max(0, whole // 2 - SECONDS * RATE // 2), SECONDS * RATE
        )
        if float(band.abs().max()) < 0.0001:
            continue
        for shift in range(2):
            singer, about, voice = voices[(2 * at + shift) % len(voices)]
            copy = (
                through_headphones(
                    voice, band, np.random.default_rng([17, at, shift]), (-30.0, -30.0)
                )
                - voice
            )
            copy = (copy / loud_power(copy).sqrt()).expand(2, -1)
            for under in BEHIND:
                rows.append(
                    {
                        "part": "band behind",
                        "noise": name,
                        "kind": "band behind",
                        "voice": singer,
                        **about,
                        **noise_trial(network, voice, copy, under),
                    }
                )


def both(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    voices, noises = (
        quiet_voices(examples),
        laid_noises(listed["held noises"], TESTING, examples.device),
    )
    for at, name in enumerate(sorted(examples.bank.bands)):
        singer, about, voice = voices[(3 * at + 1) % len(voices)]
        whole = examples.bank.bands[name].shape[1]
        band = examples.band_at(
            name, max(0, whole // 2 - SECONDS * RATE // 2), SECONDS * RATE
        )
        if float(band.abs().max()) < 0.0001:
            continue
        copy = (
            through_headphones(
                voice, band, np.random.default_rng([19, at]), (-30.0, -30.0)
            )
            - voice
        )
        track, kind, noise = noises[5 * at % len(noises)]
        for under in BEHIND:
            size = loud_power(voice).sqrt() * decibels(-under)
            parts = {
                "voice": voice,
                "leak": (copy / loud_power(copy).sqrt()).expand(2, -1) * size,
                "noise": noise * size,
            }
            found = network(parts)
            row = {
                "part": "leak and noise",
                "band": name,
                "noise": track,
                "kind": kind,
                "voice": singer,
                **about,
                "under": under,
            }
            for part, whole_of_it in parts.items():
                own, gone, left = (
                    float(power_of_moments(without_the_depth(wave)).sum())
                    for wave in (
                        whole_of_it,
                        found[part][NOISE],
                        whole_of_it - found[part].sum(0),
                    )
                )
                row[f"{part} in it"], row[f"{part} less"] = (
                    round(100 * gone / own, 2),
                    round(told(own) - told(left), 1),
                )
            rows.append(row)


def true_leaks(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    learned_ones = learned_songs(json.loads(LISTED.read_text(encoding="utf-8")))
    files = {
        (row["song"], row["track"]): row["file"]
        for row in map(
            json.loads, (PAUSES / "map.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    for path in sorted(FILTERED.glob("*.npz")):
        song, track = path.stem.split(".")
        if (song, track) not in files:
            continue
        with np.load(path) as kept:
            leak = torch.from_numpy(sum(kept[name] for name in kept.files)).to(
                examples.device
            )
        if float(leak.abs().max()) == 0.0:
            continue
        wave = read(DATA / files[song, track]).to(examples.device).expand(2, -1)
        leak = torch.nn.functional.pad(
            leak, (0, max(0, wave.shape[1] - leak.shape[1]))
        )[:, : wave.shape[1]]
        voice = wave - leak
        found = network({"voice": voice, "leak": leak})
        before, taken, left = (
            power_of_moments(part)
            for part in (leak, found["leak"][NOISE], leak - found["leak"].sum(0))
        )
        under = told(loud_power(voice)) - told(loud_power(leak))
        sings, rests = moments_where(voice, under)
        row = {
            "part": "true leak",
            "voice": f"{song} {track}",
            "learned from": song in learned_ones,
            "under": round(under, 1),
        }
        for name, where in (("singing", sings), ("pauses", rests)):
            if where.sum() >= 25:
                row[name], row[f"{name} in it"] = (
                    -ratio(left[where], before[where]),
                    round(100 * float(taken[where].sum() / before[where].sum()), 1),
                )
        rows.append(row)
        emit(row, flush=True)


def second(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    voices = quiet_voices(examples)
    for at, (singer, about, voice) in enumerate(voices):
        other, _, quiet = voices[(at + 1 + at % 3) % len(voices)]
        for under in SECOND:
            laid = (
                quiet
                * (loud_power(voice) / loud_power(quiet)).sqrt()
                * decibels(-under)
            )
            lost = network({"voice": voice, "second": laid})["second"][NOISE]
            level = 10 * torch.log10(
                power_of_moments(voice) / loud_power(voice) + 1e-12
            )
            alone_there = (level < -under - 10) & (
                power_of_moments(laid) > loud_power(laid) * 0.01
            )
            gone, own = (
                power_of_moments(without_the_depth(lost)),
                power_of_moments(laid),
            )
            rows.append(
                {
                    "part": "second voice",
                    "voice": singer,
                    "second": other,
                    **about,
                    "under": under,
                    "taken": round(100 * float(gone.sum() / own.sum()), 2),
                    "taken where it is alone": (
                        round(
                            100
                            * float(gone[alone_there].sum() / own[alone_there].sum()),
                            2,
                        )
                        if alone_there.sum() >= 10
                        else None
                    ),
                }
            )


def strokes(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    listed = json.loads(LISTED.read_text(encoding="utf-8"))
    for part, half in (("held noises", TESTING), ("noises", LEARNING)):
        of = (
            listed["held strokes"]
            if half == TESTING
            else [row for row in listed[part] if not row.get("steady", True)]
        )
        own = StemsApart(
            Bank(
                {"voices": (), "rooms": (), "noises": of},
                BANK,
                half,
                examples.device,
                [],
            ),
            CleanRecipe(),
        )
        voices = quiet_voices(examples)
        for at, song in enumerate(sorted(own.bank.events["our own"])):
            alone_in = Bank(
                {
                    "voices": (),
                    "rooms": (),
                    "noises": [row for row in of if row["song"] == song],
                },
                BANK,
                half,
                examples.device,
                [],
            )
            singer, about, voice = voices[5 * at % len(voices)]
            laid, _ = StemsApart(alone_in, CleanRecipe()).events(
                voice.shape[1], np.random.default_rng([13, at])
            )
            laid = laid / power_of_moments(laid).max().sqrt()
            for under in (15.0, 30.0):
                rows.append(
                    {
                        "part": (
                            "held strokes" if half == TESTING else "learned strokes"
                        ),
                        "noise": song,
                        "kind": "event",
                        "voice": singer,
                        **about,
                        **noise_trial(network, voice, laid, under),
                    }
                )


def single(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    voices = voices_of(examples.bank, examples)
    for at in range(12):
        draw = np.random.default_rng([11, at])
        singer, about, voice = voices[5 * at % len(voices)]
        events, told_of = examples.events(voice.shape[1], draw)
        events = events / power_of_moments(events).max().sqrt()
        for under in UNDER[:2]:
            rows.append(
                {
                    "part": "events",
                    "noise": str(told_of[0]),
                    "kind": "event",
                    "voice": singer,
                    **about,
                    **noise_trial(network, voice, events, under - 10),
                }
            )


def rooms(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    bank = examples.bank
    echoes = [
        (row["name"], bank.echo(row["name"]))
        for kind in sorted(bank.rooms)
        for row in bank.rooms[kind]
    ]
    echoes.append(
        (
            "recorded drum room",
            recorded_room(DATA / "first-training" / "cleaner" / "drum-room.npz")[0].to(
                bank.device
            ),
        )
    )
    voices = [voice for voice in voices_of(bank, examples) if voice[1]["dry"]]
    for at, (name, echo) in enumerate(echoes):
        for shift in range(VOICES_OF_A_NOISE):
            singer, about, voice = voices[
                (at * VOICES_OF_A_NOISE + shift) % len(voices)
            ]
            for wet_db in WET_DB:
                rows.append(
                    {
                        "part": "reverb",
                        "room": name,
                        "voice": singer,
                        **about,
                        **reverb_trial(network, voice, echo, wet_db),
                    }
                )


def lone(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    for singer, about, voice in [
        *voices_of(examples.bank, examples),
        *whispers(examples.device),
    ]:
        rows.append(
            {"part": "alone", "voice": singer, **about, **alone(network, voice)}
        )


def bands(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    noises = held_noises(examples.bank)
    for at, (name, stored) in enumerate(sorted(examples.bank.bands.items())):
        start = max(0, stored.shape[1] // 2 - SECONDS * RATE // 2)
        wave = (
            torch.from_numpy(np.array(stored[:, start : start + SECONDS * RATE]))
            .to(examples.device)
            .float()
            / 32767
        )
        if float(wave.abs().max()) < 0.0001:
            continue
        rows.append({"part": "band alone", "band": name, **alone(network, wave)})
        for shift in range(2):
            noise, kind, laid = noises[(2 * at + shift) % len(noises)]
            for under in (30.0, 45.0):
                rows.append(
                    {
                        "part": "band",
                        "band": name,
                        "noise": noise,
                        "kind": kind,
                        **noise_trial(network, wave, laid[:, : wave.shape[1]], under),
                    }
                )


def named_breaths(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    songs = allowed(json.loads(SONGS.read_text(encoding="utf-8")))
    for song, stem in dict.fromkeys(place[:2] for place in NAMED_BREATHS):
        wave = (
            read(DATA / songs[song]["stems"][stem]["file"])
            .to(examples.device)
            .expand(2, -1)
        )
        noise = network({"voice": wave})["voice"][NOISE]
        for first, last in (
            place[2:] for place in NAMED_BREATHS if place[:2] == (song, stem)
        ):
            place = slice(int(first * RATE), int(last * RATE))
            rows.append(
                {
                    "part": "named breath",
                    "voice": f"{song} {stem}",
                    "at": first,
                    "lost": round(
                        100 * where_sung(noise[:, place]) / where_sung(wave[:, place]),
                        2,
                    ),
                }
            )


def named_pieces() -> dict[str, list[dict]]:
    found, listed = ({}, json.loads(LISTED.read_text(encoding="utf-8")))
    for line in (PAUSES / "map.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["kind"] in OF_THE_VOICE and row["sure"] >= SURE_OF_IT:
            found.setdefault(f"{row['song']} {row['track']}", []).append(row)
    for row in listed["held strokes"]:
        found.setdefault(f"{row['song']} {row['stem']}", []).append(
            {
                "kind": "stroke",
                "from": row["at"][0] + REST_BESIDE,
                "to": row["at"][1] - REST_BESIDE,
            }
        )
    for row in listed["lips"]:
        found.setdefault(f"{row['song']} {row['track']}", []).append(row)
    return found


def taken_of(
    pieces: list[dict], before: torch.Tensor, after: torch.Tensor, floor: float
) -> dict[str, list[float]]:
    told_of = {}
    for row in pieces:
        first, last = (round(row[end] * RATE / MOMENT) - 2 for end in ("from", "to"))
        inside = slice(max(0, first), max(first + 1, last))
        whole, gone, noise = (
            float(before[inside].sum()),
            float(after[inside].sum()),
            floor * len(before[inside]),
        )
        if noise and whole > noise * 10 ** (
            (OVER_THE_NOISE_DB if row["kind"] in OF_THE_VOICE else A_STROKE_OVER_DB)
            / 10
        ):
            told_of.setdefault(row["kind"], []).append(
                round(100 * min(1.0, max(0.0, gone - noise) / (whole - noise)), 2)
            )
    return told_of


def learned_songs(listed: dict) -> set[str]:
    leads = {
        row["name"].removeprefix("lead-")
        for row in listed["voices"]
        if row["source"] == "our leads"
        and row["half"] == LEARNING
        and ("left_out" not in row)
    }
    return leads | {
        row["song"]
        for row in (*listed["noises"], *listed["marks"])
        if row["half"] == LEARNING
    }


def breaths_seen(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    learned_ones, step = (
        learned_songs(json.loads(LISTED.read_text(encoding="utf-8"))),
        MOMENT / RATE,
    )
    files = {
        (row["song"], row["track"]): row["file"]
        for row in map(
            json.loads, (PAUSES / "map.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    heard = torch.fft.rfftfreq(4096, 1 / RATE) >= NOBODY_SINGS_HERTZ
    for place in json.loads(
        (SEEN / "breaths-seen-by-two.json").read_text(encoding="utf-8")
    ):
        if place["song"] in learned_ones:
            continue
        first = max(0.0, place["from"] - AROUND_A_BREATH)
        wave = read(DATA / files[place["song"], place["track"]])[
            :, int(first * RATE) : int((place["to"] + AROUND_A_BREATH) * RATE)
        ].to(examples.device)
        wave = wave.expand(2, -1) if len(wave) == 1 else wave
        taken = network({"voice": wave})["voice"][NOISE]
        before, after = (
            cells(part)[heard.to(examples.device)].sum(0) for part in (wave, taken)
        )

        def frame(second):
            return max(0, round((second - first) / step) - 2)  # noqa: B023

        inside, near, far = (
            slice(frame(place["from"]), frame(place["to"]) + 1),
            *BESIDE_IT,
        )
        beside = torch.cat(
            (
                before[frame(place["from"] - far) : frame(place["from"] - near)],
                before[frame(place["to"] + near) : frame(place["to"] + far)],
            )
        )
        noise = float(beside.quantile(0.1)) * len(before[inside])
        whole, gone = (float(before[inside].sum()), float(after[inside].sum()))
        rows.append(
            {
                "part": "breath seen",
                "voice": f"{place['song']} {place['track']}",
                "at": place["from"],
                "sure": place["sure"],
                "over its noise": round(told(whole) - told(noise), 1),
                "taken": round(
                    100 * min(1.0, max(0.0, gone - noise) / max(whole - noise, 1e-12)),
                    2,
                ),
            }
        )


def in_the_song(
    network: Network, wave: torch.Tensor, places: list[list[float]], pieces: list[dict]
) -> dict:
    found = network({"voice": wave})["voice"]
    noise, loud = (found[NOISE], loud_power(wave))
    where = torch.zeros(wave.shape[1], dtype=torch.bool, device=wave.device)
    for begin, end in places:
        where[int(begin * RATE) : int(end * RATE)] = True
    before, after, left, clean = (
        cells(wave),
        cells(noise),
        cells(wave - noise),
        cells(wave - found.sum(0)),
    )
    count = before.shape[1]
    rests = (where.float().unfold(0, MOMENT, MOMENT).mean(1) > 0.99)[2 : 2 + count]
    sings = (10 * torch.log10(power_of_moments(wave) / loud + 1e-12) > SINGS_DB)[
        2 : 2 + count
    ]
    size = min(len(rests), count)
    before, after, left, clean, rests, sings = (
        before[:, :size],
        after[:, :size],
        left[:, :size],
        clean[:, :size],
        rests[:size],
        sings[:size],
    )
    hertz = torch.fft.rfftfreq(4096, 1 / RATE, device=wave.device)
    heard = hertz >= NOBODY_SINGS_HERTZ
    floor, paused, sung = (
        part[:, moments].mean(1)
        for part, moments in ((before, rests), (after, rests), (after, sings))
    )
    bands = [
        10 * torch.log10((sung[inside].sum() + 1e-12) / (paused[inside].sum() + 1e-12))
        for low, high in itertools.pairwise(EVEN_HERTZ)
        if (inside := ((hertz >= low) & (hertz < high))).any()
    ]
    even = torch.stack(bands)
    return {
        "marked_seconds": round(int(rests.sum()) * MOMENT / RATE, 1),
        "noise under the voice": round(
            told(floor[heard].sum()) - told(before[heard][:, sings].sum(0).mean()), 1
        ),
        "pauses": round(
            told(before[heard][:, rests].sum()) - told(left[heard][:, rests].sum()), 1
        ),
        "clean in the pauses": round(
            told(before[heard][:, rests].sum()) - told(clean[heard][:, rests].sum()), 1
        ),
        "voice lost at most": round(
            max(
                NOTHING_DB,
                told((sung - floor).clamp(min=0)[heard].sum())
                - told(before[heard][:, sings].sum(0).mean()),
            ),
            1,
        ),
        "even": round(float(even.median()), 1),
        "least even": round(float(even[even.abs().argmax()]), 1),
        "taken": taken_of(
            pieces, before[heard].sum(0), after[heard].sum(0), float(floor[heard].sum())
        ),
    }


def noisy_songs(examples: StemsApart, network: Network, rows: list[dict]) -> None:
    pieces = named_pieces()
    for song, tracks in sorted(examples.bank.places.items()):
        if examples.asked_songs and song not in examples.asked_songs:
            continue
        for track, (stored, places) in sorted(tracks.items()):
            wave = stored.to(examples.device).float().expand(2, -1) / FULL
            rows.append(
                {
                    "part": "song",
                    "voice": track,
                    "group": (
                        "marked too shortly"
                        if sum((end - begin for begin, end in places)) < LEAST_MARKED
                        else (
                            "new to every network"
                            if song.startswith("page-") or song in NEW_TO_THE_NETWORKS
                            else "known to the old network"
                        )
                    ),
                    **in_the_song(network, wave, places, pieces.get(track, [])),
                }
            )
            emit(rows[-1], flush=True)


def said_of(songs: set[str]) -> dict[str, dict]:
    listed = {
        row["song"]: row
        for row in json.loads(
            (ROOT / "rounds" / "round-31" / "leads.json").read_text(encoding="utf-8")
        )
    }
    judged = set()
    for number in (27, 30, 31):
        table = json.loads(
            (ROOT / "rounds" / f"round-{number}" / "heard.json").read_text(
                encoding="utf-8"
            )
        )
        judged |= {row["song"] for row in table["heard"] if row["track"] == "dry_lead"}
    asked = {
        row["song"]
        for part in ("heard", "places")
        for row in json.loads(
            (ROOT / "rounds" / "round-33" / "heard.json").read_text(encoding="utf-8")
        )[part]
    }
    found = {}
    for song in songs & (judged | asked | set(listed)):
        row = listed.get(song, {"noise": {}, "reverb": False})
        found[song] = {
            "steady": (
                "steady hum or hiss" in row["noise"]
                if song in judged | set(listed) - asked
                else None
            ),
            "reverb": row["reverb"],
            "whole": song in judged,
        }
    return found


def ordered(rows: list[dict], what: str, by: str) -> dict:
    high, low = (
        [row[by] for row in rows if row[what] is wanted] for wanted in (True, False)
    )
    pairs = [1.0 if a > b else 0.5 if a == b else 0.0 for a in high for b in low]
    return {
        "heard": len(high),
        "not heard": len(low),
        "of 100 pairs": round(100 * float(np.mean(pairs)), 1) if pairs else None,
    }


def real_leads(examples: StemsApart, network: Network, rows: list[dict]) -> dict:
    songs = allowed(json.loads(SONGS.read_text(encoding="utf-8")))
    said, learned = (
        said_of({name for name, song in songs.items() if "dry_lead" in song["stems"]}),
        {},
    )
    for row in json.loads(
        (STEM_PROJECT / "tools" / "clean" / "bank.json").read_text(encoding="utf-8")
    )["voices"]:
        if row["half"] != TESTING and row["source"] == "our leads":
            learned[row["name"].removeprefix("lead-")] = row["dry"]
    found = []
    for name, heard in sorted(said.items()):
        wave = read(DATA / songs[name]["stems"]["dry_lead"]["file"]).to(examples.device)
        out = network({"voice": wave.expand(2, -1)})["voice"]
        loud = loud_power(wave)
        levels = {
            key: round(told(out[at].square().mean()) - told(loud), 1)
            for key, at in (("noise", NOISE), ("reverb", REVERB))
        }
        found.append(
            {
                "part": "lead",
                "voice": name,
                **heard,
                "learned": name in learned,
                "learned dry": learned.get(name, False),
                **{f"{key}_db": value for key, value in levels.items()},
            }
        )
    rows += found
    fresh = [row for row in found if not row["learned"]]
    dry = [row for row in found if not row["learned dry"]]
    return {
        "steady noise": ordered(
            [row for row in fresh if row["whole"]], "steady", "noise_db"
        ),
        "reverb": ordered(dry, "reverb", "reverb_db"),
    }


def middle(values: list[float]) -> str:
    known = sorted(value for value in values if value is not None)
    return (
        f"{np.median(known):6.1f} (worst tenth {np.percentile(known, 10):6.1f}, n {len(known)})"  # noqa: E501
        if known
        else "-"
    )


def known_and_unknown(trials: list[dict], learned_ones: list[dict]) -> list[str]:
    author = {
        row["group"]: row["author"]
        for row in json.loads(LISTED.read_text(encoding="utf-8"))["recorded noises"]
    }
    lines = []
    for who in sorted(set(author.values())):
        for under in UNDER:
            of = [
                row["pauses"]
                for row in trials
                if author.get(row["noise"]) == who
                and row["under"] == under
                and ("pauses" in row)
            ]
            if of:
                lines.append(
                    f"noises from outside, {who}, -{under:.0f} dB: less in the pauses {middle(of)}"  # noqa: E501
                )
    if learned_ones:
        lines.append(
            f"noises of the songs that B learns from, -{UNDER[1]:.0f} dB: less in the pauses {middle([row.get('pauses') for row in learned_ones])}"  # noqa: E501
        )
    return lines


def table(rows: list[dict], order: dict | None) -> str:  # noqa: C901, PLR0912
    lines = []

    def part(name):
        return [row for row in rows if row["part"] == name]

    for name in (
        "noise",
        "events",
        "band",
        "held noise",
        "learned noise",
        "held strokes",
        "learned strokes",
        "band behind",
    ):
        for kind in ("every kind", *sorted({row["kind"] for row in part(name)})):
            for under in sorted({row["under"] for row in part(name)}):
                of = [
                    row
                    for row in part(name)
                    if row["under"] == under and kind in ("every kind", row["kind"])
                ]
                lines.append(
                    f"{name:7} {kind:12} -{under:.0f} dB | less: pauses {middle([row.get('pauses') for row in of])} | of 0.3 s and more {middle([row.get('long pauses') for row in of])} | heard cells {middle([row.get('heard cells') for row in of])} | all singing {middle([row.get('singing') for row in of])}"  # noqa: E501
                )
    lines += known_and_unknown(part("noise"), part("learned noise"))
    if leaks := [row for row in part("true leak") if not row["learned from"]]:
        lines.append(
            f"true leaks as the filter of docs/leak-filter.md finds them, songs B learns nothing from: dB less while he sings {middle([row.get('singing') for row in leaks])}, in the pauses {middle([row.get('pauses') for row in leaks])}"  # noqa: E501
        )
    for under in BEHIND:
        of = [row for row in part("leak and noise") if row["under"] == under]
        if of:
            lines.append(
                f"leak and noise together, each {under:.0f} dB under the voice | of the leak in what is not the voice, %: {middle([row['leak in it'] for row in of])}, dB less {middle([row['leak less'] for row in of])} | of the noise {middle([row['noise in it'] for row in of])}, dB less {middle([row['noise less'] for row in of])} | of the voice {np.median([row['voice in it'] for row in of]):.3f}"  # noqa: E501
            )
    for sure in (True, False):
        of = [row for row in part("breath seen") if row["sure"] is sure]
        clear = [
            row["taken"] for row in of if row["over its noise"] >= OVER_ITS_NOISE_DB
        ]
        if clear:
            lines.append(
                f"breaths two judges saw, {('sure by both' if sure else 'the others')}, {OVER_ITS_NOISE_DB:.0f} dB or more over the noise beside them: beyond that noise taken, %: middle {np.median(clear):.2f}, nine of ten under {np.percentile(clear, 90):.2f}, over half of it in {sum(value > FOUND for value in clear)}, n {len(clear)} of {len(of)}"  # noqa: E501
            )
    for under in SECOND:
        for what in ("taken", "taken where it is alone"):
            lost = [
                row[what]
                for row in part("second voice")
                if row["under"] == under and row[what] is not None
            ]
            if lost:
                lines.append(
                    f"a second voice {under:.0f} dB under the first, {what} for noise, %: middle {np.median(lost):.2f}, nine of ten under {np.percentile(lost, 90):.2f}, over half of it in {sum(value > FOUND for value in lost)}, n {len(lost)}"  # noqa: E501
                )
    for name in ("noise", "events", "band", "held noise", "band behind"):
        lines.append(
            f"{name}: voice in the noise output, dB, {middle([-row['voice in the noise'] for row in part(name)])}, over {NOBODY_SINGS_HERTZ} Hz {middle([-row['where sung'] for row in part(name) if 'where sung' in row])}, turned about"  # noqa: E501
        )
    for of, name in (
        (part("held noise"), "with held noise laid on it"),
        (part("band behind"), "with a band behind it"),
        ([row for row in part("alone") if row["own"] <= QUIET_VOICE_DB], "alone"),
    ):
        for what in ("singing", "breath", "ends of phrases"):
            values = [
                row["taken from"][what]
                for row in of
                if what in row.get("taken from", {})
            ]
            if values:
                lines.append(
                    f"taken from a clean voice {name}, {what}: dB under the loud voice {middle([-value[0] for value in values])} | dB under itself {middle([-value[1] for value in values])}"  # noqa: E501
                )
    for what in ("s", "breath", "breath near the noise"):
        lost = [
            row["airy lost"][what]
            for row in rows
            if what in row.get("airy lost", {})
            and row["part"] in ("noise", "events", "held noise", "alone")
        ]
        lines.append(
            f"{what} lost to the noise, %: middle {np.median(lost):.2f}, nine of ten under {np.percentile(lost, 90):.2f}, n {len(lost)}"  # noqa: E501
            if lost
            else f"{what}: none"
        )
    for wet in WET_DB:
        of = [row for row in part("reverb") if row["wet_db"] == wet]
        lines.append(
            f"reverb {wet:.0f} dB | less {middle([row['less'] for row in of])} | in the singing {middle([row['less in the singing'] for row in of])} | elsewhere {middle([row['less elsewhere'] for row in of])} | dry voice in it {middle([-row['voice in the reverb'] for row in of])}, turned about"  # noqa: E501
        )
    for row in part("alone"):
        lines.append(
            f"alone {row['sung']:14} {row['voice']:28} own {row['own']:6} | noise {row['noise']:6}, over {NOBODY_SINGS_HERTZ} Hz {row.get('where sung')} | reverb {row['reverb']:6} | {row['airy lost']}"  # noqa: E501
        )
    for row in part("band alone"):
        lines.append(
            f"band alone {row['band']:8} | noise {row['noise']:6} | {row['airy lost']}"
        )
    for row in part("named breath"):
        lines.append(
            f"named breath {row['voice']:20} {row['at']:6} s | lost to the noise, over {NOBODY_SINGS_HERTZ} Hz: {row['lost']}%"  # noqa: E501
        )
    for group in (
        "new to every network",
        "known to the old network",
        "marked too shortly",
    ):
        of = [row for row in part("song") if row["group"] == group]
        for row in of:
            lines.append(
                f"song {row['voice']:22} {row['marked_seconds']:6} s marked, noise {row['noise under the voice']:6} dB | noise less in them {row['pauses']:5} | clean less {row['clean in the pauses']:5} | voice lost at most {row['voice lost at most']:6} dB | under the singing against the pauses {row['even']:5}, least even band {row['least even']:5}"  # noqa: E501
            )
        if of:
            lines.append(
                f"songs {group}: noise less in the pauses {middle([row['pauses'] for row in of])} | voice lost at most {middle([-row['voice lost at most'] for row in of])}, turned about | against the pauses {middle([row['even'] for row in of])}"  # noqa: E501
            )
        for kind in sorted({kind for row in of for kind in row["taken"]}):
            lost = [value for row in of for value in row["taken"].get(kind, ())]
            lines.append(
                f"songs {group}: {kind}, % of its energy taken for noise: middle {np.median(lost):.2f}, nine of ten under {np.percentile(lost, 90):.2f}, over half of it in {sum(value > FOUND for value in lost)}, n {len(lost)}"  # noqa: E501
            )
    if order:
        lines += [f"{name}: {told_of}" for name, told_of in order.items()]
        for row in sorted(part("lead"), key=lambda row: -row["noise_db"]):
            lines.append(
                f"lead {row['voice']:8} noise {row['noise_db']:6} {('HEARD' if row['steady'] else ''):5} | reverb {row['reverb_db']:6} {('HEARD' if row['reverb'] else ''):5} {('learned' if row['learned'] else '')}"  # noqa: E501
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Hold a cleaner against the bars of docs/cleaner.md: "
            "withheld voices, noises, rooms and bands, each part "
            "followed through the network by itself, and the leads "
            "the listener has judged. Without weights it tells what "
            "cutting out every cell in which the noise is louder "
            "than the voice would reach."
        )
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--parts",
        default=(
            "steady,held,learned,strokes,behind,both,true,second,si"
            "ngle,songs,rooms,lone,breaths,seen,bands,leads"
        ),
    )
    parser.add_argument(
        "--songs",
        default="",
        help="only these of the noisy songs, by their ids with commas between them",
    )
    parser.add_argument(
        "--under",
        type=float,
        nargs="+",
        default=UNDER,
        help="dB under the loud voice at which the held noises are laid",
    )
    parser.add_argument(
        "--limits",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        help=(
            "of the old network: the share of a cell under which "
            "its reverb and its noise count as nothing"
        ),
    )
    parser.add_argument(
        "--over-floor",
        type=float,
        help=(
            "of the old network: dB over its own quietest moments "
            "that its noise may have where a voice sounds"
        ),
    )
    parser.add_argument(
        "--pauses",
        type=float,
        help=(
            "of the old network: dB over the quietest level of "
            "every band of the hearing up to which a moment counts "
            "as a true pause, in which all is noise"
        ),
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--memory", type=float, default=3.0, help="GiB of the graphics card at most"
    )
    args = parser.parse_args()
    device = torch.device("cpu" if args.cpu else "cuda")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.memory * 2**30 / torch.cuda.mem_get_info()[1])
        )
    examples = StemsApart(bank_of(TESTING, device), CleanRecipe())
    examples.asked_songs, examples.levels = (
        {song for song in args.songs.split(",") if song},
        tuple(args.under),
    )
    network, rows, order = (
        Network(
            loaded(
                args.weights, device, tuple(args.limits), args.over_floor, args.pauses
            )
            if args.weights
            else None
        ),
        [],
        None,
    )
    parts = {
        "steady": steady,
        "held": held,
        "learned": learned,
        "strokes": strokes,
        "behind": behind,
        "both": both,
        "true": true_leaks,
        "second": second,
        "single": single,
        "rooms": rooms,
        "lone": lone,
        "breaths": named_breaths,
        "seen": breaths_seen,
        "songs": noisy_songs,
        "bands": bands,
    }
    with torch.no_grad():
        for name in args.parts.split(","):
            if name == "leads":
                order = real_leads(examples, network, rows)
            else:
                parts[name](examples, network, rows)
            args.out.write_text(
                json.dumps(
                    {"weights": str(args.weights), "order": order, "rows": rows},
                    indent=1,
                )
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
            emit(name, len(rows), flush=True)
    emit(table(rows, order))


if __name__ == "__main__":
    main()
