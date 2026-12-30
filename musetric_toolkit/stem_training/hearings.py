from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass

import numpy as np

MOST_HEARINGS, MOST_OF_ONE_SINGER, MOST_OF_ONE_NOISE, MOST_OF_ONE_NOISE_PERSON = (
    100.0,
    1 / 10,
    1 / 50,
    1 / 10,
)


class TooFewSeconds(ValueError):  # noqa: N818
    pass


@dataclass(frozen=True)
class Source:
    name: str
    person: str
    once_s: float
    sounding: float = 1.0
    weight: float = 1.0
    most: float = 1.0

    def heard(self, examples: int, windows_s: float) -> float:
        return examples * windows_s * self.sounding / self.once_s

    def most_examples(self, windows_s: float) -> int:
        return int(MOST_HEARINGS * self.once_s / (windows_s * self.sounding))


def filled_up(weights: np.ndarray, most: np.ndarray, total: float) -> np.ndarray:
    given, free = (np.zeros(len(weights)), np.ones(len(weights), bool))
    while free.any():
        given[free] = (total - given[~free].sum()) * weights[free] / weights[free].sum()
        over = free & (given >= most)
        if not over.any():
            break
        given[over], free[over] = (most[over], False)
    return given


def in_whole_examples(given: np.ndarray, most: np.ndarray, total: int) -> np.ndarray:
    whole = np.minimum(np.floor(given + 1e-09), most).astype(int)
    while short := (total - whole.sum()):
        room = np.flatnonzero(whole < most)
        nearest = room[np.argsort(whole[room] - given[room], kind="stable")][:short]
        whole[nearest] += 1
    return whole


def examples_of_each(  # noqa: PLR0913
    what: str,
    sources: list[Source],
    examples: int,
    windows_s: float,
    most_of_one: float = 1.0,
    most_of_person: float = 1.0,
) -> dict[str, int]:
    if not examples:
        return {}
    people = {
        person: [source for source in sources if source.person == person]
        for person in dict.fromkeys(source.person for source in sources)
    }
    most = {
        source.name: min(
            source.most_examples(windows_s),
            int(min(most_of_one, source.most) * examples),
        )
        for source in sources
    }
    of_person = np.array(
        [
            min(
                sum(most[source.name] for source in theirs),
                int(most_of_person * examples),
            )
            for theirs in people.values()
        ]
    )
    if of_person.sum() < examples:
        raise TooFewSeconds(
            f"{what}: {examples} places in the examples, and the {len(sources)} there are fill {of_person.sum()} of them, no real second heard more than {MOST_HEARINGS:.0f} times"  # noqa: E501
        )

    def weights(some):
        return np.array([source.weight * source.once_s for source in some])

    shares = in_whole_examples(
        filled_up(
            np.array([weights(theirs).sum() for theirs in people.values()]),
            of_person,
            examples,
        ),
        of_person,
        examples,
    )
    each = {}
    for theirs, share in zip(people.values(), shares.tolist(), strict=False):
        their_most = np.array([most[source.name] for source in theirs])
        each |= dict(
            zip(
                (source.name for source in theirs),
                in_whole_examples(
                    filled_up(weights(theirs), their_most, share), their_most, share
                ).tolist(),
                strict=False,
            )
        )
    return each


def parted(shares: dict, total: int) -> dict:
    if not total:
        return {}
    given = np.array(list(shares.values())) / sum(shares.values()) * total
    return dict(
        zip(
            shares,
            in_whole_examples(given, np.full(len(given), total), total).tolist(),
            strict=False,
        )
    )


def shuffled(counts: dict, draw: np.random.Generator) -> list:
    every = [name for name, count in counts.items() for _ in range(count)]
    return [every[at] for at in draw.permutation(len(every))]


def in_places(
    names: list[str], sizes: list[int], draw: np.random.Generator
) -> list[list[str]]:
    ends = np.cumsum([0, *sizes])
    place = np.repeat(np.arange(len(sizes)), sizes)

    def twice():
        return [
            at
            for first, end in itertools.pairwise(ends)
            for at in range(first, end)
            if names[at] in names[first:at]
        ]

    for _ in range(1000):
        if not (again := twice()):
            return [names[first:end] for first, end in itertools.pairwise(ends)]
        for at in again:
            other = int(draw.integers(len(names)))
            beside = [
                names[ends[place[one]] : ends[place[one] + 1]] for one in (at, other)
            ]
            if names[other] not in beside[0] and names[at] not in beside[1]:
                names[at], names[other] = (names[other], names[at])
    raise TooFewSeconds("too few different ones to lay together")


@dataclass(frozen=True)
class Card:
    kind: str
    sounds: tuple[tuple[str, tuple[str, ...]], ...]
    noises: tuple[str, ...]
    level_db: float | None = None


def heard_most(
    cards: list[Card], sources: list[Source], windows_s: float
) -> list[tuple[float, str, int]]:
    often = Counter(
        name
        for card in cards
        for name in (
            *card.noises,
            *(name for _, names in card.sounds for name in names),
        )
    )
    return sorted(
        (
            (
                round(source.heard(often[source.name], windows_s), 1),
                source.name,
                often[source.name],
            )
            for source in sources
        ),
        reverse=True,
    )
