from __future__ import annotations

import itertools
import math

import torch
from torch.nn import functional

DEMANDS = {
    "lead": ("dry_lead",),
    "fx": ("fx",),
    "harmony": ("double_harmony",),
    "backing": ("backing",),
    "instrumental": ("instrumental",),
    "lead+fx": ("dry_lead", "fx"),
    "harmony+backing": ("double_harmony", "backing"),
}
BAND = list(DEMANDS).index("instrumental")
RESOLUTIONS = (4096, 1024, 256)
FLOOR = 0.3
SECOND_VOICES = ("harmony", "backing", "harmony+backing")
SILENT = 0.01
SOFT = 0.3
QUIET = 0.0001
HEARD = 0.0001
SOUNDING_WEIGHT = 0.3
PIECE = 8
ONE_VOICE = 0.1
ORDER_FFT = 1024
NOISE_FLOOR = 0.01
CELL_QUIET = 10 ** (-70 / 20)
LOWEST_OCTAVE = 100 / 44100
HIGHS = tuple(hz / 44100 for hz in (1000, 2000, 5000, 12000))
HIGHS_FLOOR = 0.003
HIGHS_SHARE = 1 / 7
CELLS_LOWEST, CELLS_LOUDEST_UNTIL = (200 / 44100, 3000 / 44100)
CELLS_FLOOR = 10 ** (-40 / 20)


def demand_parts(stems: tuple[str, ...]) -> list[list[int]]:
    return [[stems.index(stem) for stem in named] for named in DEMANDS.values()]


def spectra(waves: torch.Tensor, fft: int) -> torch.Tensor:
    window = torch.hann_window(fft, device=waves.device)
    found = torch.stft(
        waves.reshape(-1, waves.shape[-1]),
        fft,
        fft // 4,
        window=window,
        return_complex=True,
    )
    return found.unflatten(0, waves.shape[:-1])


def moments_taught(taught: torch.Tensor, fft: int, hop: int) -> torch.Tensor:
    touched = functional.max_pool1d(1 - taught[:, None].float(), fft, hop, fft // 2)
    return 1 - touched[:, 0]


def cells_taught(
    taught: torch.Tensor, moments: int, fft: int, hop: int
) -> torch.Tensor:
    kept = moments_taught(taught, fft, hop)
    return (
        1
        - functional.max_pool1d(
            1 - kept[:, None], -(-kept.shape[1] // moments), ceil_mode=True
        )[:, 0]
    )


def only(values: torch.Tensor, kept: torch.Tensor | None) -> torch.Tensor:
    return (
        values
        if kept is None
        else values * kept.reshape(len(kept), *[1] * (values.ndim - 2), -1)
    )


def sizes(spectrum: torch.Tensor) -> torch.Tensor:
    size = spectrum.abs()
    root = (
        torch.linalg.vector_norm(size, dim=(-2, -1))
        / (size.shape[-2] * size.shape[-1]) ** 0.5
    )
    return torch.stack((size.mean((-2, -1)), root), -1).mean(-2)


def summed(waves: torch.Tensor, part: list[int]) -> torch.Tensor:
    return waves[:, part[0]] if len(part) == 1 else sum(waves[:, stem] for stem in part)


def demanded_sizes(spectrum: torch.Tensor, parts: list[list[int]]) -> torch.Tensor:
    alone = sizes(spectrum)
    return torch.stack(
        [
            alone[:, part[0]] if len(part) == 1 else sizes(summed(spectrum, part))
            for part in parts
        ],
        1,
    )


def demand_errors(  # noqa: PLR0913
    found: torch.Tensor,
    wanted: torch.Tensor,
    parts: list[list[int]],
    fft: int,
    heard_floor: float = FLOOR,
    taught: torch.Tensor | None = None,
) -> torch.Tensor:
    second = torch.tensor(
        [[name in SECOND_VOICES] for name in DEMANDS], device=wanted.device
    )
    kept = None if taught is None else moments_taught(taught, fft, fft // 4)
    with torch.no_grad():
        true = only(spectra(wanted, fft), kept)
        size, whole = (demanded_sizes(true, parts), sizes(true.sum(1, keepdim=True)))
        silent = size < SILENT * whole
        size = size + torch.where(second & ~silent, heard_floor, FLOOR) * whole + QUIET
    error = demanded_sizes(only(spectra(found - wanted, fft), kept), parts) / size
    return torch.where(silent, error.square() / (error + SOFT), error).mean(-1)


@torch.no_grad()
def freely_ordered(
    found: torch.Tensor,
    wanted: torch.Tensor,
    free: torch.Tensor,
    taught: torch.Tensor | None = None,
) -> torch.Tensor:
    if not free.any():
        return wanted
    said, true = (
        torch.stack((stems[:, :2].sum(1), stems[:, 2:4].sum(1)), 1)
        for stems in (found, wanted)
    )
    kept = None if taught is None else moments_taught(taught, ORDER_FFT, ORDER_FFT // 4)
    straight, crossed = (
        sizes(only(spectra(said - order, ORDER_FFT), kept)).sum((1, 2))
        for order in (true, true.flip(1))
    )
    turned = wanted.clone()
    turned[:, :2], turned[:, 2:4] = (wanted[:, 2:4], wanted[:, :2])
    return torch.where(
        (free & (crossed < straight))[:, None, None, None], turned, wanted
    )


def waveform_errors(
    found: torch.Tensor, wanted: torch.Tensor, parts: list[list[int]]
) -> torch.Tensor:
    whole = wanted.sum(1).abs().mean((1, 2))[:, None]
    size = (
        torch.stack([summed(wanted, part).abs().mean((1, 2)) for part in parts], 1)
        + FLOOR * whole
        + QUIET
    )
    return (
        torch.stack(
            [summed(found - wanted, part).abs().mean((1, 2)) for part in parts], 1
        )
        / size
    )


def highs_errors(found: torch.Tensor, wanted: torch.Tensor, fft: int) -> torch.Tensor:
    wrong = found - wanted
    with torch.no_grad():
        true = spectra(torch.stack((wanted[:, :-1].sum(1), wanted[:, -1]), 1), fft)
        mixture = true.sum(1, keepdim=True)
        least = HIGHS_FLOOR * sizes(mixture) + QUIET
    wrong = spectra(torch.stack((wrong[:, :-1].sum(1), wrong[:, -1]), 1), fft)
    rows = [round(edge * fft) for edge in HIGHS]
    errors = 0
    for lower, upper in itertools.pairwise(rows):
        some = (..., slice(lower, upper), slice(None))
        errors = errors + sizes(wrong[some]) / (
            sizes(true[some]) + FLOOR * sizes(mixture[some]) + least
        )
    return errors.mean(-1).sum(1) * HIGHS_SHARE


def cell_errors(found: torch.Tensor, wanted: torch.Tensor, fft: int) -> torch.Tensor:
    lowest, until = (math.ceil(CELLS_LOWEST * fft), round(CELLS_LOUDEST_UNTIL * fft))
    with torch.no_grad():
        voices, band = (
            spectra(wanted[:, :-1].sum(1), fft),
            spectra(wanted[:, -1], fft),
        )
        loudest = (
            (voices + band)[:, :, lowest : until + 1]
            .abs()
            .amax((1, 2, 3), keepdim=True)
        )
        size = (voices.abs() + band.abs() + CELLS_FLOOR * loudest + QUIET)[
            :, :, lowest:
        ]
        octaves = 1 / (
            torch.arange(lowest, fft // 2 + 1, device=wanted.device)
            + LOWEST_OCTAVE * fft
        )
    wrong = spectra((found - wanted)[:, :-1].sum(1), fft)[:, :, lowest:].abs() / size
    return (wrong * (octaves / octaves.sum())[:, None]).sum(2).mean((1, 2))


def noise_error(
    said: torch.Tensor,
    band: torch.Tensor,
    noise: torch.Tensor,
    wanted: torch.Tensor,
    asked: torch.Tensor,
) -> torch.Tensor:
    found, true = (
        torch.stack((said, band - said), 1),
        torch.stack((noise, wanted[:, -1] - noise), 1),
    )
    floor = torch.tensor([[NOISE_FLOOR], [FLOOR]], device=wanted.device)
    errors = []
    for fft in RESOLUTIONS:
        with torch.no_grad():
            size, whole = (
                sizes(spectra(true, fft)),
                sizes(spectra(wanted.sum(1, keepdim=True), fft)),
            )
            silent = size < SILENT * floor / FLOOR * whole
            size = size + floor * whole + QUIET
        error = sizes(spectra(found - true, fft)) / size
        errors.append(
            (
                torch.where(silent, error.square() / (error + SOFT), error)
                .flatten(1)
                .mean(1)
                * asked
            ).mean()
        )
    return sum(errors) / len(errors)


def cells_error(  # noqa: PLR0913
    said: torch.Tensor,
    band: torch.Tensor,
    noise: torch.Tensor,
    wanted: torch.Tensor,
    asked: torch.Tensor,
    octaves: bool = False,
) -> torch.Tensor:
    whole, errors = (wanted.sum(1), [])
    level = whole.square().mean((1, 2)).sqrt()[:, None, None, None]
    for fft in RESOLUTIONS:
        with torch.no_grad():
            true = spectra(noise, fft)
            size = (
                true.abs()
                + (spectra(whole, fft) - true).abs()
                + CELL_QUIET * (0.375 * fft) ** 0.5 * level
                + QUIET
            )
            weight = torch.ones(fft // 2 + 1, device=said.device)
            if octaves:
                weight = 1 / (
                    torch.arange(fft // 2 + 1, device=said.device) + LOWEST_OCTAVE * fft
                )
            weight = weight / weight.mean()
        cells = (spectra(said, fft) - true).abs() / size
        errors.append(((cells * weight[:, None]).flatten(1).mean(1) * asked).mean())
    return sum(errors) / len(errors)


def octaves_error(
    said: torch.Tensor,
    band: torch.Tensor,
    noise: torch.Tensor,
    wanted: torch.Tensor,
    asked: torch.Tensor,
) -> torch.Tensor:
    return cells_error(said, band, noise, wanted, asked, octaves=True)


def sounding_error(
    said: torch.Tensor,
    wanted: torch.Tensor,
    weights: torch.Tensor,
    taught: torch.Tensor | None = None,
) -> torch.Tensor:
    voices = said.shape[2]
    with torch.no_grad():
        power = functional.adaptive_avg_pool1d(
            wanted[:, :voices].square().mean(2), said.shape[1]
        ).transpose(1, 2)
        whole = wanted.sum(1).square()
        asked = (weights[:, None, :voices] > 0).expand_as(said).float()
        if taught is None:
            whole = whole.mean((1, 2))[:, None, None]
        else:
            whole = ((whole.mean(1) * taught).sum(1) / taught.sum(1).clamp(min=1))[
                :, None, None
            ]
            kept = 1 - functional.adaptive_max_pool1d(
                1 - taught.float()[:, None], said.shape[1]
            ).transpose(1, 2)
            asked = asked * kept / kept.mean(1, keepdim=True).clamp(min=QUIET)
        truth = (power > HEARD * whole + QUIET**2).float()
    return functional.binary_cross_entropy_with_logits(
        said, truth, asked, reduction="sum"
    ) / asked.sum().clamp(min=1)


def known_apart(weights: torch.Tensor) -> torch.Tensor:
    lead, effect, harmony, backing, _, dry_and_wet, others = (weights > 0).T
    apart = torch.zeros(len(weights), 5, 5, dtype=torch.bool, device=weights.device)
    apart[:, 4, 4] = True
    apart[:, :4, :4] = True
    known = (lead & effect | dry_and_wet) & (harmony & backing | others)
    apart[known, :2, 2:4] = apart[known, 2:4, :2] = False
    apart[known & lead & effect, 0, 1] = apart[known & lead & effect, 1, 0] = False
    apart[known & harmony & backing, 2, 3] = apart[known & harmony & backing, 3, 2] = (
        False
    )
    return apart


def cell_powers(
    wanted: torch.Tensor, bins: int, moments: int, fft: int, hop: int
) -> torch.Tensor:
    window = torch.hann_window(fft, device=wanted.device)
    spectrum = torch.stft(
        wanted.flatten(0, 2), fft, hop, window=window, return_complex=True
    )[:, : fft // 2]
    power = torch.view_as_real(spectrum).square().sum(-1).unflatten(0, (-1, 2)).sum(1)
    power = functional.avg_pool2d(
        power, (power.shape[1] // bins, -(-power.shape[2] // moments)), ceil_mode=True
    )
    return power.reshape(*wanted.shape[:2], bins, moments)


def whose_error(  # noqa: PLR0913
    said: torch.Tensor,
    wanted: torch.Tensor,
    weights: torch.Tensor,
    fft: int,
    hop: int,
    taught: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.no_grad():
        power = cell_powers(wanted, *said.shape[2:], fft, hop)
        whole = power.sum(1, keepdim=True)
        size = only(
            whole.sqrt(),
            None if taught is None else cells_taught(taught, said.shape[3], fft, hop),
        )
        size = size / size.mean((1, 2, 3), keepdim=True).clamp(min=QUIET)
        truth = power / whole.clamp(min=QUIET**2)
        together = known_apart(weights).float()
    said = torch.einsum("bkj,bjft->bkft", together, said.float().softmax(1))
    return -(size * truth * (said + 1e-05).log()).sum(1).mean()


def pieces(cells: torch.Tensor) -> torch.Tensor:
    cells = functional.pad(cells, (0, -cells.shape[3] % PIECE)).unflatten(
        3, (-1, PIECE)
    )
    return cells.permute(0, 3, 1, 2, 4).flatten(3)


@torch.no_grad()
def sung_pieces(  # noqa: PLR0913
    wanted: torch.Tensor,
    weights: torch.Tensor,
    bins: int,
    moments: int,
    fft: int,
    hop: int,
    taught: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    power = cell_powers(wanted, bins, moments, fft, hop)
    apart = known_apart(weights)
    voices = torch.stack((power[:, 0] + power[:, 1], power[:, 2], power[:, 3]), 1)
    one = apart[:, 2, 3][:, None, None]
    voices[:, 1], voices[:, 2] = (
        voices[:, 1] + one * voices[:, 2],
        ~one * voices[:, 2],
    )
    whole, sung = (power.sum(1, keepdim=True), voices.sum(1, keepdim=True))
    size = only(
        whole.sqrt(),
        None if taught is None else cells_taught(taught, moments, fft, hop),
    )
    size = (
        size
        / size.mean((1, 2, 3), keepdim=True).clamp(min=QUIET)
        * sung
        / whole.clamp(min=QUIET**2)
    )
    size = pieces(size * ~apart[:, 0, 2][:, None, None, None])
    truth = pieces((voices / sung.clamp(min=QUIET**2)).sqrt())
    held = size.sum((2, 3)).clamp(min=QUIET)
    mixed = 1 - ((truth.square() * size).sum(3) / held[..., None]).square().sum(2)
    counts = (ONE_VOICE + mixed) * size.sum((2, 3))
    return (size, truth * (size / held[..., None, None]).sqrt(), held, counts)


def together_error(  # noqa: PLR0913
    said: torch.Tensor,
    wanted: torch.Tensor,
    weights: torch.Tensor,
    fft: int,
    hop: int,
    taught: torch.Tensor | None = None,
) -> torch.Tensor:
    size, truth, held, counts = sung_pieces(
        wanted, weights, *said.shape[2:], fft, hop, taught
    )
    said = (
        pieces(functional.normalize(said.float(), dim=1))
        * (size / held[..., None, None]).sqrt()
    )
    unlike = [
        (a @ b.mT).square().sum((2, 3))
        for a, b in ((said, said), (said, truth), (truth, truth))
    ]
    return (
        counts * (unlike[0] - 2 * unlike[1] + unlike[2])
    ).sum() / counts.sum().clamp(min=QUIET)


def shares_of(some: slice, counts: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        name: count[some].sum() / count.sum().clamp(min=QUIET)
        for name, count in counts.items()
    }


def pulls_of(
    said: torch.Tensor, band: torch.Tensor, error_of
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    leaves = [wave.detach().requires_grad_() for wave in (said, band)]
    error = error_of(*leaves)
    return (
        error.detach(),
        list(torch.autograd.grad(error, leaves, materialize_grads=True)),
    )


def hold_back(
    own: list[torch.Tensor], every: list[torch.Tensor], most: float
) -> torch.Tensor:
    pull = torch.stack([gradient.float().norm() for gradient in own]).norm()
    rest = (
        (
            torch.stack([gradient.float().norm() for gradient in every]).square().sum()
            - pull.square()
        )
        .clamp(min=0)
        .sqrt()
    )
    share = (most * rest / pull.clamp(min=1e-12)).clamp(max=1)
    for gradient in own:
        gradient.mul_(share)
    return share


def backward(  # noqa: PLR0913
    found,
    wanted,
    weights,
    parts,
    beside: torch.Tensor | None = None,
    chunk: int = 2,
    waveform: float = 0.0,
    heard_floor: float = FLOOR,
    highs: float = 0.0,
    cells: float = 0.0,
    held: tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, float] | None = None,
    whole: torch.Tensor | None = None,
    taught: torch.Tensor | None = None,
) -> torch.Tensor:
    whole = weights.sum() if whole is None else whole
    leaf = found.detach().requires_grad_()
    errors = torch.zeros_like(weights)
    for fft in RESOLUTIONS:
        for at in range(0, len(leaf), chunk):
            some = slice(at, at + chunk)
            error = demand_errors(
                leaf[some],
                wanted[some],
                parts,
                fft,
                heard_floor,
                None if taught is None else taught[some],
            ) / len(RESOLUTIONS)
            (error * weights[some]).sum().div(whole).backward()
            errors[some] += error.detach()
            for times, errors_of in ((highs, highs_errors), (cells, cell_errors)):
                if times:
                    error = errors_of(leaf[some], wanted[some], fft) / len(RESOLUTIONS)
                    (times * error * weights[some, BAND]).sum().div(whole).backward()
    if waveform:
        error = waveform_errors(leaf, wanted, parts)
        (waveform * error * weights).sum().div(whole).backward()
    ends, grads = ([found], [leaf.grad])
    if held:
        said, (on_said, on_band), shared, most = held
        noise = torch.zeros_like(leaf.grad)
        noise[:, -1] = on_band
        rest, pull = (
            torch.autograd.grad(outputs, shared, grads, retain_graph=True)[0].norm()
            for outputs, grads in (
                (found, leaf.grad),
                ((said, found), (on_said, noise)),
            )
        )
        share = (most * rest / pull.clamp(min=1e-12)).clamp(max=1)
        leaf.grad += share * noise
        ends, grads = ([*ends, said], [*grads, share * on_said])
    if beside is not None:
        ends, grads = ([*ends, beside], [*grads, None])
    torch.autograd.backward(ends, grads)
    return errors
