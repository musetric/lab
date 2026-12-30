from __future__ import annotations

import math
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING

from musetric_toolkit.stem_training.hearings import TooFewSeconds
from musetric_toolkit.stem_training.song_unet import RATE
from musetric_toolkit.stem_training.two_loudnesses import TwoLoudnessesConfig

if TYPE_CHECKING:
    from collections.abc import Iterable

    from musetric_toolkit.stem_training.noise_lesson import NoiseLesson


def capacity(
    lesson: NoiseLesson,
    shares: dict[str, float],
    steps: Iterable[int],
    *,
    seed: int = 1,
    batch: int = 8,
) -> int:
    if (
        not shares
        or any(v < 0 for v in shares.values())
        or not math.isclose(sum(shares.values()), 1.0)
    ):
        raise ValueError("Shares must be nonnegative and add up to one")
    counts = sorted(set(steps), reverse=True)
    if not counts or counts[-1] <= 0 or batch <= 0:
        raise ValueError("Steps and batch must be positive")
    probe = copy(lesson)
    probe.under = dict(shares)
    probe.recipe = replace(lesson.recipe, under=probe.under)
    seconds = batch * TwoLoudnessesConfig(turned=True).window / RATE
    for count in counts:
        try:
            probe.deal(count, seconds, seed)
        except SystemExit as error:
            if not isinstance(error.__cause__, TooFewSeconds):
                raise
        else:
            return count
    return 0
