from __future__ import annotations

from typing import TYPE_CHECKING

from musetric_toolkit.denoise_audio.editions.card_d8325a import on_card
from musetric_toolkit.denoise_audio.pick import (
    NETWORK_TO,
    VALUES_AT_ONCE,
    by_network,
    one_by_one,
    plan_for,
)

if TYPE_CHECKING:
    import torch


@on_card
def nth_lowest(
    values: torch.Tensor, width: int, at: int, axis: int = -1
) -> torch.Tensor:
    moved = values.movedim(axis, 0)
    columns, count = (moved.reshape(len(moved), -1), len(moved) - width + 1)
    if not 0 <= at < width or count < 1:
        raise ValueError(
            f"no place {at} in windows of {width} over {len(moved)} values"
        )
    if width == 1:
        return values.clone()
    few = width <= NETWORK_TO
    room = VALUES_AT_ONCE // (plan_for(width, at)[2] if few else width)
    long = max(1, min(count, room))
    many, made = (max(1, room // long), columns.new_empty((count, columns.shape[1])))
    for first in range(0, columns.shape[1], many):
        for begin in range(0, count, long):
            here = columns[begin : begin + long + width - 1, first : first + many]
            made[begin : begin + long, first : first + many] = (
                by_network if few else one_by_one
            )(here, width, at)
    return made.reshape(count, *moved.shape[1:]).movedim(0, axis).contiguous()
