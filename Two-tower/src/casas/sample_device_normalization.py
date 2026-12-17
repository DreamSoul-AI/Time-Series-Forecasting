"""Context-only per-sample, per-device normalization outside TimeMixer.

Input and restored output units are the existing fixed training-period device z-score.
No labels, future readings, other samples, or unselected history enter the statistics.
Population variance; fewer than 2 observations -> identity; zero variance -> center
only. Positive standard deviations have a numerical floor of 1e-5 (in input units).
With an explicit std_floor, every device with at least 2 observations (zero variance
included) uses max(std, std_floor) instead.
"""
from typing import NamedTuple, Optional
import torch


class DeviceStats(NamedTuple):
    mean: torch.Tensor
    std: torch.Tensor
    count: torch.Tensor


def normalize_context(batch: dict, num_sensors: int, std_floor: Optional[float] = None):
    values = batch['context_value']
    if values.ndim != 3 or values.shape[-1] != 1:
        raise ValueError('Expected context_value [B,L,1]')
    ids = batch['context_sensor'].long()
    mask = batch.get('context_mask')
    valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else ~mask.bool()
    # Padding IDs need not be meaningful. Never scatter them into an invalid slot.
    safe_ids = ids.masked_fill(~valid, 0)
    with torch.no_grad():
        # Double precision and centered two-pass variance avoid cancellation.
        x = values.squeeze(-1).double().masked_fill(~valid, 0)
        count = x.new_zeros((x.shape[0], num_sensors))
        count.scatter_add_(1, safe_ids, valid.double())
        sums = torch.zeros_like(count).scatter_add_(1, safe_ids, x)
        observed_mean = sums / count.clamp_min(1)
        deviation = (x - observed_mean.gather(1, safe_ids)).masked_fill(~valid, 0)
        var = torch.zeros_like(count).scatter_add_(1, safe_ids, deviation.square())
        var = var / count.clamp_min(1)
        observed_std = var.sqrt()
        reliable = count >= 2
        mean = torch.where(reliable, observed_mean, torch.zeros_like(observed_mean))
        scaled = reliable & (observed_std > 0) if std_floor is None else reliable
        std = torch.where(scaled, observed_std.clamp_min(1e-5 if std_floor is None else std_floor),
                          torch.ones_like(observed_std))
        stats = DeviceStats(mean.to(values.dtype), std.to(values.dtype), count)
    mu = stats.mean.gather(1, safe_ids).unsqueeze(-1)
    sigma = stats.std.gather(1, safe_ids).unsqueeze(-1)
    normalized = ((values - mu) / sigma).masked_fill(~valid.unsqueeze(-1), 0)
    copied = dict(batch)
    copied['context_value'] = normalized
    return copied, stats


def restore_queries(prediction: torch.Tensor, batch: dict, stats: DeviceStats):
    ids = batch['query_sensor'].long()
    mask = batch.get('query_mask')
    if mask is not None:
        ids = ids.masked_fill(mask.bool(), 0)
    mean = stats.mean.gather(1, ids).unsqueeze(-1)
    std = stats.std.gather(1, ids).unsqueeze(-1)
    prediction = prediction * std + mean
    if mask is not None:
        prediction = prediction.masked_fill(mask.bool().unsqueeze(-1), 0)
    return prediction
