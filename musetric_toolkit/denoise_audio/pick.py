# ruff: noqa: PLR2004
from __future__ import annotations

import functools

import torch

from musetric_toolkit.denoise_audio.tensors import on_card

VALUES_AT_ONCE, NETWORK_TO = 1 << 27, 69


class Network:
    def __init__(self) -> None:
        self.steps, self.known, self.runs = [None], {}, {1: [(0, 0)]}

    def of(
        self, higher: bool, one: tuple[int, int], other: tuple[int, int]
    ) -> tuple[int, int]:
        one, other = sorted((one, other))
        back = min(one[1], other[1])
        step = higher, (one[0], one[1] - back), (other[0], other[1] - back)
        if step not in self.known:
            self.known[step] = len(self.steps)
            self.steps.append(step)
        return self.known[step], back

    def merged(self, one: list, other: list) -> list:
        if not one or not other:
            return one or other
        if len(one) == len(other) == 1:
            return [self.of(False, one[0], other[0]), self.of(True, one[0], other[0])]
        evens, odds = self.merged(one[::2], other[::2]), self.merged(
            one[1::2], other[1::2]
        )
        made = [evens[0]]
        for place in range(max(len(odds), len(evens) - 1)):
            pair = [
                part[at]
                for part, at in ((odds, place), (evens, place + 1))
                if at < len(part)
            ]
            made += (
                [self.of(False, *pair), self.of(True, *pair)]
                if len(pair) == 2
                else pair
            )
        return made

    def in_order(self, count: int) -> list:
        if count not in self.runs:
            first = 1 << (count - 1).bit_length() - 1
            self.runs[count] = self.merged(
                self.in_order(first),
                [(node, shift + first) for node, shift in self.in_order(count - first)],
            )
        return self.runs[count]

    def picked(self, first: int, second: int, at: int) -> tuple[int, int]:
        one, other = self.in_order(first), [
            (node, shift + first) for node, shift in self.in_order(second)
        ]
        found = None
        for taken in range(max(0, at + 1 - second), min(first, at + 1) + 1):
            pair = (
                one[taken - 1 : taken] + other[at - taken : at - taken + 1]
                if taken and taken <= at
                else one[at : at + 1] if taken else other[at : at + 1]
            )
            here = self.of(True, *pair) if len(pair) == 2 else pair[0]
            found = here if found is None else self.of(False, found, here)
        return found

    def needed_for(self, last: int) -> list[int]:
        asked, kept = [last], set()
        while asked:
            node = asked.pop()
            if node and node not in kept:
                kept.add(node)
                asked += [source for source, _ in self.steps[node][1:]]
        return sorted(kept)


@functools.lru_cache(None)
def plan_for(width: int, at: int) -> tuple[tuple, tuple[int, int], int]:
    tried = []
    for first in range(width // 2, width):
        network = Network()
        last = network.picked(first, width - first, at)
        tried.append((network.needed_for(last[0]), network, last))
    order, network, last = min(tried, key=lambda one: len(one[0]))
    last_use = {source: node for node in order for source, _ in network.steps[node][1:]}
    steps, live, most = [], 1, 1
    for node in order:
        over = [
            source
            for source in {source for source, _ in network.steps[node][1:]}
            if last_use[source] == node and source != last[0]
        ]
        steps.append((node, *network.steps[node], over))
        most, live = max(most, live + 1), live + 1 - len(over)
    return tuple(steps), last, most


def by_network(columns: torch.Tensor, width: int, at: int) -> torch.Tensor:
    steps, last, _ = plan_for(width, at)
    held = {0: columns.contiguous()}
    for node, higher, (one, by), (other, further), over in steps:
        first, second = held[one], held[other]
        count = min(len(first) - by, len(second) - further)
        held[node] = (torch.maximum if higher else torch.minimum)(
            first[by : by + count], second[further : further + count]
        )
        for name in over:
            del held[name]
    return held[last[0]][last[1] : last[1] + len(columns) - width + 1]


def one_by_one(columns: torch.Tensor, width: int, at: int) -> torch.Tensor:
    return columns.unfold(0, width, 1).kthvalue(at + 1, 2).values


@on_card
def nth_lowest(
    values: torch.Tensor, width: int, at: int, axis: int = -1
) -> torch.Tensor:
    moved = values.movedim(axis, 0)
    columns, count = moved.reshape(len(moved), -1), len(moved) - width + 1
    if not 0 <= at < width or count < 1:
        raise ValueError(
            f"no place {at} in windows of {width} over {len(moved)} values"
        )
    if width == 1:
        return values.clone()
    few = width <= NETWORK_TO
    room = VALUES_AT_ONCE // (plan_for(width, at)[2] if few else width)
    long = max(1, min(count, room))
    many, made = max(1, room // long), columns.new_empty((count, columns.shape[1]))
    for first in range(0, columns.shape[1], many):
        for begin in range(0, count, long):
            here = columns[begin : begin + long + width - 1, first : first + many]
            made[begin : begin + long, first : first + many] = (
                by_network if few else one_by_one
            )(here, width, at)
    return made.reshape(count, *moved.shape[1:]).movedim(0, axis).contiguous()
