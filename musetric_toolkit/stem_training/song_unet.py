from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import chain

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

RATE = 44100
STEMS = ("dry_lead", "fx", "double_harmony", "backing", "instrumental")
BINS = 2048
HALVINGS = 3
LEVEL_BANDS = 64
LEVEL_FFT = 4096
LEVEL_HOP = 1764
LEVELS_PER_TOKEN = 12
TOKENS = 1024
SAMPLES_PER_TOKEN = LEVEL_HOP * LEVELS_PER_TOKEN
SILENCE = 1e-07
NORM_FLOOR = 0.0001


@dataclass(frozen=True)
class SongUNetConfig:
    fft: int = 4096
    hop: int = 882
    frames: int = 550
    width: int = 64
    bands: int = 4
    heads: int = 8
    depth: int = 4
    song_width: int = 192
    song_heads: int = 4
    song_depth: int = 4
    streams: int = 0
    stream_width: int = 128
    whose: bool = False
    together: int = 0
    upper: int = 0
    voiceless: int = 0
    noise: bool = False
    exact_last: bool = False
    gate: bool = False
    over_time: tuple[int, ...] = (0,) * HALVINGS
    over_time_by: tuple[float, ...] = (1.0,) * HALVINGS
    turned: bool = False

    @property
    def window(self) -> int:
        return self.hop * (self.frames - 1)


class ToUnitSize(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, axis):
        size = torch.linalg.vector_norm(x, dim=axis, keepdim=True, dtype=torch.float32)
        scale = torch.rsqrt(size * size / x.shape[axis] + NORM_FLOOR).to(x.dtype)
        y = x * scale
        ctx.axis = axis
        ctx.save_for_backward(y, scale)
        return y

    @staticmethod
    def backward(ctx, grad):
        y, scale = ctx.saved_tensors
        along = torch.linalg.vecdot(grad, y, dim=ctx.axis).unsqueeze(ctx.axis)
        return (
            torch.addcmul(grad, y, along, value=-1 / y.shape[ctx.axis]).mul_(scale),
            None,
        )


class Norm(nn.Module):

    def __init__(self, axis: int, width: int | None = None) -> None:
        super().__init__()
        self.axis = axis
        self.gain = nn.Parameter(torch.ones(1, width, 1, 1)) if width else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ToUnitSize.apply(x, self.axis)
        return x if self.gain is None else x * self.gain.to(x.dtype)


def gelu() -> nn.Module:
    return nn.GELU(approximate="tanh")


def rotation(position: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    steps = torch.arange(0, width, 2, device=position.device, dtype=torch.float32)
    angle = position[..., None].float() * 10000.0 ** (-steps / width)
    return (angle.cos(), angle.sin())


def rotate(x: torch.Tensor, turn: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = (part.to(x.dtype) for part in turn)
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)


class Attention(nn.Module):

    def __init__(self, width: int, heads: int, source: int | None = None) -> None:
        super().__init__()
        self.heads = heads
        self.norm = Norm(-1)
        self.query = nn.Linear(width, width, bias=False)
        self.key_value = nn.Linear(source or width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, at, source=None, source_at=None):
        batch, count, width = x.shape
        x = self.norm(x)
        source = x if source is None else source
        shape = (self.heads, width // self.heads)
        query = self.query(x).reshape(batch, count, *shape).transpose(1, 2)
        pairs = self.key_value(source).reshape(batch, source.shape[1], 2, *shape)
        key, value = pairs.permute(2, 0, 3, 1, 4).unbind(0)
        key = rotate(key, at if source_at is None else source_at)
        found = functional.scaled_dot_product_attention(rotate(query, at), key, value)
        return self.out(found.transpose(1, 2).reshape(batch, count, width))


class Feed(nn.Module):

    def __init__(self, width: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            Norm(-1), nn.Linear(width, 4 * width), gelu(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class SongPass(nn.Module):

    def __init__(self, width: int, heads: int, depth: int) -> None:
        super().__init__()
        self.part = width // heads
        self.front = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            gelu(),
            nn.Conv2d(32, 64, 4, (4, 2), (0, 1)),
            gelu(),
            nn.Conv2d(64, 96, 4, (4, 2), (0, 1)),
            gelu(),
            nn.Conv2d(96, width, (LEVEL_BANDS // 16, 3), (1, 3)),
        )
        self.blocks = nn.ModuleList(
            nn.ModuleList((Attention(width, heads), Feed(width))) for _ in range(depth)
        )
        self.norm = Norm(-1)

    def forward(self, levels: torch.Tensor) -> torch.Tensor:
        x = self.front(levels).squeeze(2).transpose(1, 2)
        at = rotation(torch.arange(x.shape[1], device=x.device), self.part)
        for attention, feed in self.blocks:
            x = x + attention(x, at)
            x = x + feed(x)
        return self.norm(x)


class GridBlock(nn.Module):

    def __init__(self, width: int, heads: int, song_width: int) -> None:
        super().__init__()
        self.part = width // heads
        self.time = Attention(width, heads)
        self.after_time = Feed(width)
        self.song = Attention(width, heads, song_width)
        self.band = Attention(width, heads)
        self.after_band = Feed(width)

    def forward(self, x, tokens, tokens_at):
        batch, frames, bands, width = x.shape
        in_window = rotation(torch.arange(frames, device=x.device), self.part)
        in_frame = rotation(torch.arange(bands, device=x.device), self.part)
        token = rotation(torch.arange(tokens.shape[1], device=x.device), self.part)
        in_song = rotation(
            tokens_at[:, None, :, None].expand(-1, 1, -1, bands).flatten(2), self.part
        )
        y = x.transpose(1, 2).reshape(batch * bands, frames, width)
        y = y + self.time(y, in_window)
        y = y + self.after_time(y)
        y = (
            y.reshape(batch, bands, frames, width)
            .transpose(1, 2)
            .reshape(batch, frames * bands, width)
        )
        y = y + self.song(y, in_song, tokens, token)
        y = y.reshape(batch * frames, bands, width)
        y = y + self.band(y, in_frame)
        y = y + self.after_band(y)
        return y.reshape(batch, frames, bands, width)


class TimeBlock(nn.Module):

    def __init__(self, width: int, heads: int, by: float) -> None:
        super().__init__()
        self.part, self.by = (width // heads, by)
        self.time = Attention(width, heads)
        self.after = Feed(width)
        for weight in (self.time.out.weight, *self.after.body[-1].parameters()):
            nn.init.zeros_(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, bins, frames = x.shape
        in_window = rotation(torch.arange(frames, device=x.device), self.part)
        for listen in (partial(self.time, at=in_window), self.after):
            said = listen(x.permute(0, 2, 3, 1).flatten(0, 1))
            x = x + self.by * said.unflatten(0, (batch, bins)).permute(0, 3, 1, 2)
        return x


class StreamBlock(nn.Module):

    def __init__(self, width: int, heads: int, song_width: int) -> None:
        super().__init__()
        self.grid = GridBlock(width, heads, song_width)
        self.between = Attention(width, heads)
        self.after = Feed(width)

    def forward(self, x, tokens, tokens_at):
        batch, streams, frames, bands, width = x.shape
        y = self.grid(
            x.flatten(0, 1),
            tokens.repeat_interleave(streams, 0),
            tokens_at.repeat_interleave(streams, 0),
        )
        y = (
            y.reshape(x.shape)
            .permute(0, 2, 3, 1, 4)
            .reshape(batch * frames * bands, streams, width)
        )
        y = y + self.between(
            y, rotation(torch.arange(streams, device=x.device), self.grid.part)
        )
        y = y + self.after(y)
        return y.reshape(batch, frames, bands, streams, width).permute(0, 3, 1, 2, 4)


class Streams(nn.Module):

    def __init__(
        self, width: int, stream_width: int, heads: int, song_width: int, depth: int
    ) -> None:
        super().__init__()
        self.count, self.width = (len(STEMS), stream_width)
        self.apart = nn.Linear(width, self.count * stream_width)
        self.blocks = nn.ModuleList(
            StreamBlock(stream_width, heads, song_width) for _ in range(depth)
        )
        self.sounding = nn.Sequential(Norm(-1), nn.Linear(stream_width, 1))
        self.together = nn.Sequential(
            Norm(-1), nn.Linear(self.count * stream_width, width)
        )

    def forward(self, x, tokens, tokens_at):
        batch, frames, bands, _ = x.shape
        y = (
            self.apart(x)
            .reshape(batch, frames, bands, self.count, self.width)
            .permute(0, 3, 1, 2, 4)
        )
        for block in self.blocks:
            y = block(y, tokens, tokens_at)
        sounding = self.sounding(y[:, :-1].mean(3)).squeeze(-1).transpose(1, 2)
        return (x + self.together(y.permute(0, 2, 3, 1, 4).flatten(3)), sounding)


def every_second_turned(x: torch.Tensor, bands: int, bins: int) -> torch.Tensor:
    return torch.stack(
        [
            part.flip(bins - (bins > bands)) if at % 2 else part
            for at, part in enumerate(x.unbind(bands))
        ],
        bands,
    )


class AcrossBins(nn.Linear):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias[:, None], self.weight.expand(len(x), -1, -1), x)


class ConvBlock(nn.Module):

    def __init__(self, width: int, bins: int, groups: int) -> None:
        super().__init__()
        self.near = nn.Sequential(
            Norm(1),
            nn.Conv2d(width, width, 3, padding=1, groups=groups),
            gelu(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
        )
        self.norm = Norm(1, width)
        self.across = nn.Sequential(
            AcrossBins(bins, bins // 8), gelu(), AcrossBins(bins // 8, bins)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.near(x)
        batch, width, bins, frames = x.shape
        y = self.across(
            self.norm(x).permute(0, 2, 3, 1).reshape(batch, bins, frames * width)
        )
        return x + y.reshape(batch, bins, frames, width).permute(0, 3, 1, 2)


class SongNetwork(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.masks = getattr(config, "masks", len(STEMS) - 1)
        self.cuts = (
            self.masks
            + bool(getattr(config, "noise", False))
            + getattr(config, "gates", 0)
        )
        self.said_noise = self.before_masks = None
        self.song = SongPass(config.song_width, config.song_heads, config.song_depth)
        self.register_buffer("taper", torch.hann_window(config.fft), persistent=False)
        self.register_buffer(
            "level_taper", torch.hann_window(LEVEL_FFT), persistent=False
        )
        self.register_buffer("level_filter", level_filter(LEVEL_FFT), persistent=False)

    def song_levels(self, song: torch.Tensor) -> torch.Tensor:
        song = song.to(self.level_taper.device)
        sides = torch.stack((song[0] + song[1], song[0] - song[1])) / 2
        spectrum = torch.stft(
            sides, LEVEL_FFT, LEVEL_HOP, window=self.level_taper, return_complex=True
        )
        power = self.level_filter @ (
            spectrum.abs().square() / self.level_taper.square().sum()
        )
        return level_code(
            functional.pad(power, (0, -power.shape[-1] % (TOKENS * LEVELS_PER_TOKEN)))
        )

    def true_stems(self, stems: torch.Tensor) -> torch.Tensor:
        return stems

    def forward(
        self, windows: torch.Tensor, levels: torch.Tensor, start: torch.Tensor
    ) -> torch.Tensor:
        return self.stems_and_sounding(windows, levels, start)[0]

    def stems_and_sounding(
        self, windows, levels, start
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, length = windows.shape
        fft, hop = (self.config.fft, self.config.hop)
        scale = self.taper.square().sum().sqrt()
        spectrum = (
            torch.stft(
                windows.flatten(0, 1), fft, hop, window=self.taper, return_complex=True
            )
            / scale
        )
        frames = spectrum.shape[-1]
        rows = (
            torch.view_as_real(spectrum)
            .reshape(batch, 2, -1, frames, 2)
            .transpose(1, 2)
        )
        rows = rows.reshape(batch, fft + 2, frames, 2)
        with torch.autocast(windows.device.type, torch.bfloat16):
            masks, sounding = self.network(
                rows, self.song(levels), start / SAMPLES_PER_TOKEN
            )
        parts = torch.view_as_complex(masks.float().contiguous())
        parts = parts * torch.view_as_complex(rows.contiguous())[:, None]
        parts = (
            parts.reshape(batch, self.cuts, -1, 2, frames).transpose(2, 3).flatten(0, 2)
        )
        waves = torch.istft(parts * scale, fft, hop, window=self.taper, length=length)
        waves = waves.reshape(batch, self.cuts, 2, length)
        waves, self.said_noise = (
            waves[:, : self.masks],
            waves[:, self.masks :].sum(1) if self.cuts > self.masks else None,
        )
        return (
            torch.cat((waves, windows[:, None] - waves.sum(1, keepdim=True)), 1),
            sounding.float(),
        )

    @torch.no_grad()
    def separate(
        self,
        song: torch.Tensor,
        step_seconds: int = 8,
        batch: int = 1,
        *,
        noise: bool = False,
    ) -> torch.Tensor:
        length, window, step = (song.shape[1], self.config.window, step_seconds * RATE)
        level = song.square().mean().sqrt() + SILENCE
        song = song / level
        levels = self.song_levels(song)[None]
        device = levels.device
        padded = functional.pad(song, (0, window))
        rise = torch.linspace(0.001, 1, window - step, device=song.device)
        fade = torch.ones(window, device=song.device)
        fade[: window - step] = rise
        fade[step:] = rise.flip(0)
        stems = padded.new_zeros(len(STEMS) + noise, 2, length + window)
        weight = padded.new_zeros(length + window)
        for starts in torch.arange(0, length, step).split(batch):
            parts = torch.stack(
                [padded[:, start : start + window] for start in starts]
            ).to(device)
            found = self(
                parts,
                levels.expand(len(parts), *levels.shape[1:]),
                starts.to(device, torch.float32),
            )
            found = (
                torch.cat((found, self.said_noise[:, None]), 1) if noise else found
            ).to(song)
            for start, stem in zip(starts, found, strict=False):
                stems[..., start : start + window] += stem * fade
                weight[start : start + window] += fade
        return stems[..., :length].div_(weight[:length]).mul_(level)


class SongUNet(SongNetwork):

    def __init__(self, config: SongUNetConfig | None = None) -> None:
        config = config or SongUNetConfig()
        super().__init__(config)
        bins = BINS // config.bands
        widths = [config.width * (i + 1) for i in range(HALVINGS + 1)]
        steps = range(HALVINGS)
        groups = [config.bands if i == 0 else 1 for i in steps]
        self.enter = nn.Conv2d(4 * config.bands, widths[0], 3, padding=1)
        self.encoders = nn.ModuleList(
            nn.Sequential(
                *(ConvBlock(widths[i], bins >> i, groups[i]) for _ in range(2))
            )
            for i in steps
        )
        self.downs = nn.ModuleList(
            nn.Conv2d(widths[i], widths[i + 1], 2, 2) for i in steps
        )
        self.grid = nn.ModuleList(
            GridBlock(widths[-1], config.heads, config.song_width)
            for _ in range(config.depth)
        )
        self.ups = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, 2) for i in steps
        )
        self.joins = nn.ModuleList(
            nn.Conv2d(2 * widths[i], widths[i], 1) for i in steps
        )
        self.decoders = nn.ModuleList(
            ConvBlock(widths[i], bins >> i, groups[i]) for i in steps
        )
        self.upper = nn.ModuleList(
            GridBlock(widths[-2], config.heads, config.song_width)
            for _ in range(config.upper)
        )
        if config.over_time[0]:
            raise ValueError(
                "blocks over time stand at the second and the third level only"
            )
        part = widths[-1] // config.heads
        self.over_time = nn.ModuleList(
            nn.ModuleList(
                TimeBlock(widths[i], widths[i] // part, config.over_time_by[i])
                for _ in range(config.over_time[i])
            )
            for i in steps
        )
        self.head = nn.Sequential(
            Norm(1),
            nn.Conv2d(widths[0], 2 * widths[0], 1),
            gelu(),
            nn.Conv2d(2 * widths[0], self.cuts * 4 * config.bands, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        if config.gate:
            self.gate = nn.Conv2d(2 * widths[0], self.masks * 2 * config.bands, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        if config.streams:
            self.streams = Streams(
                widths[-1],
                config.stream_width,
                config.heads,
                config.song_width,
                config.streams,
            )
        else:
            self.sounding = nn.Sequential(Norm(-1), nn.Linear(widths[-1], self.masks))
        if config.whose:
            self.whose = nn.Sequential(
                Norm(-1), nn.Linear(widths[-1], len(STEMS) * config.bands)
            )
        if config.together:
            self.together = nn.Sequential(
                Norm(-1), nn.Linear(widths[-1], config.together * config.bands)
            )

    def spare_memory(self, levels: int = HALVINGS + 1) -> None:
        self.to(memory_format=torch.channels_last)
        streams = self.streams.blocks if self.config.streams else ()
        by_level = [
            [self.encoders[level], self.decoders[level]] for level in range(HALVINGS)
        ]
        by_level[-1] += self.upper
        for blocks, more in zip(by_level, self.over_time, strict=False):
            blocks += more  # noqa: PLW2901
        for block in chain(*[*by_level, [*self.grid, *streams]][:levels]):
            block.forward = partial(
                checkpoint, block.forward, use_reentrant=False, preserve_rng_state=False
            )

    def higher(
        self, x: torch.Tensor, tokens: torch.Tensor, start: torch.Tensor
    ) -> torch.Tensor:
        pace = 2 ** (HALVINGS - 1) * self.config.hop / SAMPLES_PER_TOKEN
        tokens_at = start[:, None] + torch.arange(x.shape[1], device=x.device) * pace
        for block in self.upper:
            x = block(x, tokens, tokens_at)
        return x

    def true_stems(self, stems: torch.Tensor) -> torch.Tensor:
        return lowest_to_the_band(
            stems, self.config.voiceless, self.config.fft, self.config.hop
        )

    def noise_rows(self, last: torch.Tensor) -> torch.Tensor:
        return last.unflatten(0, (self.config.bands, self.cuts, 4))[:, self.masks :]

    def neighbours_meet(self, x: torch.Tensor, bands: int, bins: int) -> torch.Tensor:
        return every_second_turned(x, bands, bins) if self.config.turned else x

    def of_cells(self, said: torch.Tensor) -> torch.Tensor:
        return self.neighbours_meet(
            said.unflatten(-1, (-1, self.config.bands)).permute(0, 3, 4, 2, 1), 2, 3
        ).flatten(2, 3)

    def last_level(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.decoders[0](self.joins[0](torch.cat((self.ups[0](x), skip), 1)))
        self.before_masks = x if self.cuts > self.masks else None
        if not self.config.gate:
            return self.head(x)
        x = self.head[:-1](x)
        masks = self.head[-1](x).unflatten(1, (self.config.bands, self.cuts, 2, 2))
        gates = 2 * self.gate(x).sigmoid().unflatten(
            1, (self.config.bands, self.masks, 2, 1)
        )
        return torch.cat(
            (masks[:, :, : self.masks] * gates, masks[:, :, self.masks :]), 2
        ).flatten(1, 4)

    def network(
        self, spectrum: torch.Tensor, tokens: torch.Tensor, start: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, frames, _ = spectrum.shape
        bands, bins = (self.config.bands, BINS // self.config.bands)
        x = (
            spectrum[:, : 2 * BINS]
            .reshape(batch, BINS, 2, frames, 2)
            .permute(0, 2, 4, 1, 3)
        )
        x = x * (x.square().sum(2, keepdim=True) + 1e-08) ** (-0.25)
        x = functional.pad(
            x.reshape(batch, 4, BINS, frames), (0, -frames % 2**HALVINGS)
        )
        x = self.neighbours_meet(
            x.reshape(batch, 4, bands, bins, -1).transpose(1, 2), 1, 3
        ).reshape(batch, 4 * bands, bins, -1)
        x = self.enter(x)
        skips = []
        for encoder, down in zip(self.encoders, self.downs, strict=False):
            skips.append(encoder(x))
            x = down(skips[-1])
        x = x.permute(0, 3, 2, 1)
        pace = 2**HALVINGS * self.config.hop / SAMPLES_PER_TOKEN
        tokens_at = start[:, None] + torch.arange(x.shape[1], device=x.device) * pace
        for block in self.grid:
            x = block(x, tokens, tokens_at)
        if self.config.streams:
            x, sounding = self.streams(x, tokens, tokens_at)
        else:
            sounding = self.sounding(x.mean(2))
        self.said_whose = self.of_cells(self.whose(x)) if self.config.whose else None
        self.said_together = (
            self.of_cells(self.together(x)) if self.config.together else None
        )
        x = x.permute(0, 3, 2, 1)
        for i in reversed(range(1, HALVINGS)):
            x = self.joins[i](torch.cat((self.ups[i](x), skips[i]), 1))
            if i == HALVINGS - 1 and self.config.upper:
                x = self.higher(x.permute(0, 3, 2, 1), tokens, start).permute(
                    0, 3, 2, 1
                )
            for block in self.over_time[i]:
                x = block(x)
            x = self.decoders[i](x)
        if self.config.exact_last:
            with torch.autocast(x.device.type, enabled=False):
                masks = self.last_level(x.float(), skips[0].float())[..., :frames]
        else:
            masks = self.last_level(x, skips[0])[..., :frames]
        masks = self.neighbours_meet(
            masks.reshape(batch, bands, self.cuts, 2, 2, bins, frames), 1, 5
        ).permute(0, 2, 1, 5, 3, 6, 4)
        low = 2 * self.config.voiceless
        masks = masks.reshape(batch, self.cuts, 2 * BINS, frames, 2)
        voices = functional.pad(masks[:, : self.masks, low:], (0, 0, 0, 0, low, 2))
        return (
            (
                torch.cat(
                    (
                        voices,
                        functional.pad(masks[:, self.masks :], (0, 0, 0, 0, 0, 2)),
                    ),
                    1,
                )
                if self.cuts > self.masks
                else voices
            ),
            sounding,
        )


def lowest_to_the_band(
    stems: torch.Tensor,
    voiceless: int,
    fft: int = SongUNetConfig.fft,
    hop: int = SongUNetConfig.hop,
) -> torch.Tensor:
    if not voiceless:
        return stems
    window, stems = (torch.hann_window(fft, device=stems.device), stems.clone())
    for voice in stems[..., :-1, :, :].unbind(-3):
        spectrum = torch.stft(
            voice.flatten(0, -2), fft, hop, window=window, return_complex=True
        )
        spectrum[:, voiceless:] = 0
        low = torch.istft(
            spectrum, fft, hop, window=window, length=voice.shape[-1]
        ).reshape(voice.shape)
        voice -= low  # noqa: PLW2901
        stems[..., -1, :, :] += low
    return stems


def level_code(power: torch.Tensor) -> torch.Tensor:
    return torch.log10(power + SILENCE) / 3 + 1


def level_filter(fft: int, low: float = 60.0, high: float = 16000.0) -> torch.Tensor:
    hertz = torch.arange(fft // 2 + 1) * RATE / fft
    edges = (
        torch.logspace(0, 1, LEVEL_BANDS + 2, base=(high + 700) / (low + 700))
        * (low + 700)
        - 700
    )
    lower, centre, upper = (edges[:-2, None], edges[1:-1, None], edges[2:, None])
    rows = torch.minimum(
        (hertz - lower) / (centre - lower), (upper - hertz) / (upper - centre)
    ).clamp(min=0)
    return rows / rows.sum(1, keepdim=True).clamp(min=SILENCE)
