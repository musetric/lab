from __future__ import annotations

from collections import defaultdict

import torch

STEPS = 5
COEFFICIENTS = (3.4445, -4.775, 2.0315)
MOMENTUM = 0.95
TIMES = 3.0
LIKE_ADAM = 0.2
SMALL = 1e-07


def straightened(matrices: torch.Tensor) -> torch.Tensor:
    tall = matrices.shape[1] > matrices.shape[2]
    x = matrices.transpose(1, 2) if tall else matrices
    x = x / (x.square().sum((1, 2), keepdim=True).sqrt() + SMALL)
    a, b, c = COEFFICIENTS
    for _ in range(STEPS):
        square = x @ x.transpose(1, 2)
        x = torch.baddbmm(x, b * square + c * square @ square, x, beta=a)
    return x.transpose(1, 2) if tall else x


class Muon(torch.optim.Optimizer):

    def __init__(
        self, matrices: list[torch.Tensor], others: list[torch.Tensor], rate: float
    ) -> None:
        groups = [
            {
                "params": matrices,
                "straight": True,
                "times": TIMES,
                "lr": rate,
                "weight_decay": 0.01,
            },
            {
                "params": others,
                "straight": False,
                "times": 1.0,
                "lr": rate,
                "weight_decay": 0.0,
            },
        ]
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None) -> None:
        for group in self.param_groups:
            moved = [
                parameter for parameter in group["params"] if parameter.grad is not None
            ]
            (self.straight if group["straight"] else self.adam)(moved, group)

    def held(self, parameters: list[torch.Tensor], name: str) -> list[torch.Tensor]:
        return [
            self.state[parameter].setdefault(name, torch.zeros_like(parameter))
            for parameter in parameters
        ]

    def straight(self, parameters: list[torch.Tensor], group: dict) -> None:
        grads, held = (
            [parameter.grad for parameter in parameters],
            self.held(parameters, "held"),
        )
        torch._foreach_mul_(parameters, 1 - group["lr"] * group["weight_decay"])
        torch._foreach_lerp_(held, grads, 1 - MOMENTUM)
        ahead = torch._foreach_lerp(grads, held, MOMENTUM)
        alike = defaultdict(list)
        for parameter, wanted in zip(parameters, ahead, strict=False):
            alike[parameter.flatten(1).shape].append((parameter, wanted.flatten(1)))
        for shape, pairs in alike.items():
            moves = straightened(torch.stack([wanted for _, wanted in pairs]))
            scale = -group["lr"] * LIKE_ADAM * max(shape) ** 0.5
            for (parameter, _), move in zip(pairs, moves, strict=False):
                parameter.add_(move.reshape(parameter.shape), alpha=scale)

    def adam(self, parameters: list[torch.Tensor], group: dict) -> None:
        if not parameters:
            return
        grads = [parameter.grad for parameter in parameters]
        mean, power = (self.held(parameters, "mean"), self.held(parameters, "power"))
        count = self.state[parameters[0]].get("count", 0) + 1
        for parameter in parameters:
            self.state[parameter]["count"] = count
        torch._foreach_lerp_(mean, grads, 0.1)
        torch._foreach_mul_(power, 0.99)
        torch._foreach_addcmul_(power, grads, grads, 0.01)
        size = torch._foreach_sqrt(torch._foreach_div(power, 1 - 0.99**count))
        torch._foreach_add_(size, 1e-08)
        torch._foreach_addcdiv_(parameters, mean, size, -group["lr"] / (1 - 0.9**count))
