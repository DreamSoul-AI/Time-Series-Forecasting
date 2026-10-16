"""DLinear forecasting model adapted to the local event-sample interface.

The decomposition and temporal linear layers follow the TSLib DLinear
implementation.  ``DLinearForecastAdapter`` only translates the repository's
baseline input dictionary into DLinear's ``[batch, time, channel]`` tensors.
"""

from __future__ import annotations

import torch
from torch import nn


class MovingAverage(nn.Module):
    """Moving average with endpoint replication, as used by TSLib."""

    def __init__(self, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("DLinear moving_avg must be a positive odd integer")
        self.kernel_size = int(kernel_size)
        self.avg = nn.AvgPool1d(
            kernel_size=self.kernel_size,
            stride=int(stride),
            padding=0,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError("values must have shape [batch, time, channel]")
        pad_len = (self.kernel_size - 1) // 2
        if pad_len:
            front = values[:, :1, :].repeat(1, pad_len, 1)
            end = values[:, -1:, :].repeat(1, pad_len, 1)
            values = torch.cat([front, values, end], dim=1)
        return self.avg(values.permute(0, 2, 1)).permute(0, 2, 1)


class SeriesDecomposition(nn.Module):
    """Split a sequence into residual (seasonal) and moving-mean trend."""

    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.moving_average = MovingAverage(kernel_size, stride=1)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trend = self.moving_average(values)
        seasonal = values - trend
        return seasonal, trend


class DLinear(nn.Module):
    """Official DLinear forecasting core for fixed-length dense tensors."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int = 1,
        moving_avg: int = 25,
        individual: bool = False,
    ) -> None:
        super().__init__()
        if seq_len <= 0 or pred_len <= 0 or channels <= 0:
            raise ValueError("seq_len, pred_len, and channels must be positive")

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.channels = int(channels)
        self.individual = bool(individual)
        self.decomposition = SeriesDecomposition(int(moving_avg))

        if self.individual:
            self.seasonal_linears = nn.ModuleList(
                nn.Linear(self.seq_len, self.pred_len)
                for _ in range(self.channels)
            )
            self.trend_linears = nn.ModuleList(
                nn.Linear(self.seq_len, self.pred_len)
                for _ in range(self.channels)
            )
            for layer in (*self.seasonal_linears, *self.trend_linears):
                self._initialize_temporal_weight(layer)
        else:
            self.seasonal_linear = nn.Linear(self.seq_len, self.pred_len)
            self.trend_linear = nn.Linear(self.seq_len, self.pred_len)
            self._initialize_temporal_weight(self.seasonal_linear)
            self._initialize_temporal_weight(self.trend_linear)

    def _initialize_temporal_weight(self, layer: nn.Linear) -> None:
        # TSLib initializes only the temporal weights; PyTorch initializes bias.
        with torch.no_grad():
            layer.weight.copy_(
                torch.full_like(layer.weight, 1.0 / float(self.seq_len))
            )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError("values must have shape [batch, time, channel]")
        if values.size(1) != self.seq_len or values.size(2) != self.channels:
            raise ValueError(
                "DLinear expected input shape "
                f"[batch, {self.seq_len}, {self.channels}], got {tuple(values.shape)}"
            )

        seasonal, trend = self.decomposition(values)
        seasonal = seasonal.permute(0, 2, 1)
        trend = trend.permute(0, 2, 1)

        if self.individual:
            seasonal_output = torch.empty(
                values.size(0),
                self.channels,
                self.pred_len,
                dtype=values.dtype,
                device=values.device,
            )
            trend_output = torch.empty_like(seasonal_output)
            for channel in range(self.channels):
                seasonal_output[:, channel, :] = self.seasonal_linears[channel](
                    seasonal[:, channel, :]
                )
                trend_output[:, channel, :] = self.trend_linears[channel](
                    trend[:, channel, :]
                )
        else:
            seasonal_output = self.seasonal_linear(seasonal)
            trend_output = self.trend_linear(trend)

        return (seasonal_output + trend_output).permute(0, 2, 1)


class _IgnoredTimeEncoder(nn.Module):
    """Satisfy the shared ST input builder without adding model parameters."""

    def forward(
        self,
        timestamps: torch.Tensor,
        *,
        anchor_time: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del anchor_time, key_padding_mask
        return timestamps.new_zeros((*timestamps.shape, 1), dtype=torch.float32)


class DLinearForecastAdapter(nn.Module):
    """Expose DLinear through the same output contract as the local ST baseline."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int = 1,
        moving_avg: int = 25,
        individual: bool = False,
        loss_type: str = "mae",
    ) -> None:
        super().__init__()
        loss_type = str(loss_type).lower()
        if loss_type not in {"mae", "mse"}:
            raise ValueError("loss_type must be 'mae' or 'mse'")

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.loss_type = loss_type
        self.core = DLinear(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            channels=int(channels),
            moving_avg=int(moving_avg),
            individual=bool(individual),
        )
        # train_timemixer._build_model_io constructs time features before model
        # dispatch. DLinear deliberately ignores them, so this encoder is empty.
        self.shared_time_encoder = _IgnoredTimeEncoder()

    def forward(self, input_data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | str]:
        data = input_data["data"]
        required = self.seq_len + self.pred_len
        if data.ndim != 3 or data.size(1) < required:
            raise ValueError(
                f"data must have shape [batch, >= {required}, channel], "
                f"got {tuple(data.shape)}"
            )

        context = data[:, : self.seq_len, :]
        target = data[:, self.seq_len : required, :]
        prediction = self.core(context)
        return {
            "predicted_steps": prediction,
            "target": target,
            "loss_type": self.loss_type,
        }

