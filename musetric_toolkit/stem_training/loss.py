from __future__ import annotations

import torch

RESOLUTIONS = (512, 1024, 2048)
EPS = 1e-05


def multires_logmag(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    loss = pred.new_zeros(())
    for n_fft in RESOLUTIONS:
        window = torch.hann_window(n_fft, device=pred.device)
        hop = n_fft // 4
        p = torch.stft(pred, n_fft, hop, window=window, return_complex=True).abs()
        t = torch.stft(target, n_fft, hop, window=window, return_complex=True).abs()
        loss = loss + (torch.log(p + EPS) - torch.log(t + EPS)).abs().mean()
    return loss / len(RESOLUTIONS)


def separation_loss(
    pred: torch.Tensor, target: torch.Tensor, silence_weight: float = 0.1
) -> torch.Tensor:
    batch, stems, channels, length = pred.shape
    p = pred.reshape(batch * stems * channels, length)
    g = target.reshape(batch * stems * channels, length)
    wave = (p - g).abs().mean()
    spectral = multires_logmag(p, g)
    absent = g.abs().amax(dim=-1) == 0
    silence = (p[absent] ** 2).mean() if bool(absent.any()) else p.new_zeros(())
    return wave + spectral + silence_weight * silence
