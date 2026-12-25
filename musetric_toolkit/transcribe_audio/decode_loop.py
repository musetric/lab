import torch
from transformers import LogitsProcessor

LONGEST_PERIOD = 32
LEAST_TOKENS = 64
LEAST_ROUNDS = 6


def ends_in_loop(ids: list[int], first_special: int) -> bool:
    for period in range(1, LONGEST_PERIOD + 1):
        needed = max(LEAST_TOKENS, period * LEAST_ROUNDS)
        if len(ids) < needed:
            return False
        tail = ids[-needed:]
        if max(tail) < first_special and tail[period:] == tail[:-period]:
            return True
    return False


class StopAtLoop(LogitsProcessor):
    def __init__(self, end: int) -> None:
        self._end = end
        self.is_looped = False

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if not ends_in_loop(input_ids[0].tolist(), self._end):
            return scores
        self.is_looped = True
        stopped = torch.full_like(scores, -torch.inf)
        stopped[:, self._end] = 0
        return stopped
