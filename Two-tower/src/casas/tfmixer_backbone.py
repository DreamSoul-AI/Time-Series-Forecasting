"""TFMixer-style encoder for event-query context backbones.

The module converts sparse irregular multivariate inputs into device-level
context tokens. It intentionally exposes only the encoder hidden state needed
by the dual-tower query decoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TFMixerBackboneConfig:
    d_model: int
    num_sensors: int
    dropout: float = 0.15
    num_freqs: int = 32
    n_patch: int = 16
    te_dim: int = 8
    n_layer: int = 2
    tf_layer: int = 2
    k_tokens: int = 8


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class GlobalRawNUDFT(nn.Module):
    """Non-uniform DFT branch used by TFMixer."""

    def __init__(self, d_model: int, num_freqs: int, dropout: float):
        super().__init__()
        self.num_freqs = int(num_freqs)
        self.freqs = nn.Parameter(
            torch.arange(1, self.num_freqs + 1, dtype=torch.float32),
            requires_grad=True,
        )
        self.spectrum_encoder = nn.Sequential(
            nn.Linear(self.num_freqs * 2, self.num_freqs * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.num_freqs * 2, self.num_freqs * 2),
        )
        self.freq_mlp = nn.Sequential(
            nn.Linear(self.num_freqs * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        args = 2.0 * math.pi * t * self.freqs.view(1, 1, -1)
        cos_basis = torch.cos(args)
        sin_basis = torch.sin(args)

        x_masked = x * mask
        norm_factor = torch.clamp(mask.sum(dim=1), min=5.0)
        real_spectrum = torch.sum(x_masked * cos_basis, dim=1) / norm_factor
        imag_spectrum = torch.sum(x_masked * -sin_basis, dim=1) / norm_factor
        spectrum = torch.cat([real_spectrum, imag_spectrum], dim=-1)
        spectrum = self.spectrum_encoder(spectrum)
        return self.norm(self.freq_mlp(spectrum)), spectrum


class EventTFMixerEncoder(nn.Module):
    """TFMixer encoder returning one hidden token per device."""

    def __init__(self, cfg: TFMixerBackboneConfig):
        super().__init__()
        if cfg.num_sensors <= 0:
            raise ValueError("num_sensors must be positive")
        if cfg.d_model <= 1:
            raise ValueError("d_model must be greater than 1")
        if cfg.te_dim <= 1:
            raise ValueError("tfmixer te_dim must be greater than 1")
        if cfg.n_patch <= 0 or cfg.k_tokens <= 0 or cfg.n_layer <= 0:
            raise ValueError("n_patch, k_tokens, and n_layer must be positive")

        self.cfg = cfg
        self.d_model = cfg.d_model
        self.num_sensors = cfg.num_sensors
        self.n_patch = cfg.n_patch
        self.te_dim = cfg.te_dim
        self.k_tokens = cfg.k_tokens
        self.ttcn_dim = cfg.d_model - 1

        self.global_nudft = GlobalRawNUDFT(
            d_model=cfg.d_model,
            num_freqs=cfg.num_freqs,
            dropout=cfg.dropout,
        )
        self.fusion_weight = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.te_scale = nn.Linear(1, 1)
        self.te_periodic = nn.Linear(1, cfg.te_dim - 1)
        self.node_emb = nn.Parameter(torch.randn(1, 1, cfg.num_sensors, cfg.d_model))

        input_dim = 1 + cfg.te_dim
        self.filter_generators = nn.Sequential(
            nn.Linear(input_dim, self.ttcn_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.ttcn_dim, self.ttcn_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.ttcn_dim, input_dim * self.ttcn_dim),
        )
        self.t_bias = nn.Parameter(torch.randn(1, self.ttcn_dim))
        self.query_patches = nn.Parameter(
            torch.randn(1, 1, cfg.k_tokens, self.ttcn_dim + 1)
        )
        self.position = PositionalEncoding(cfg.d_model)

        self.patch_mixer_layers = nn.ModuleList()
        self.var_mixer_layers = nn.ModuleList()
        self.norm_patch = nn.ModuleList()
        self.norm_var = nn.ModuleList()
        for _ in range(cfg.n_layer):
            self.patch_mixer_layers.append(
                nn.Sequential(
                    nn.Linear(cfg.k_tokens, cfg.k_tokens * cfg.tf_layer),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.k_tokens * cfg.tf_layer, cfg.k_tokens),
                    nn.Dropout(cfg.dropout),
                )
            )
            self.var_mixer_layers.append(
                nn.Sequential(
                    nn.Linear(cfg.num_sensors, cfg.num_sensors * cfg.tf_layer),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.num_sensors * cfg.tf_layer, cfg.num_sensors),
                    nn.Dropout(cfg.dropout),
                )
            )
            self.norm_patch.append(nn.LayerNorm(cfg.d_model))
            self.norm_var.append(nn.LayerNorm(cfg.d_model))

        self.temporal_agg = nn.Linear(cfg.d_model * cfg.k_tokens, cfg.d_model)
        self.output_norm = nn.LayerNorm(cfg.d_model)

    def learnable_time_encoding(self, times: torch.Tensor) -> torch.Tensor:
        scale = self.te_scale(times)
        periodic = torch.sin(self.te_periodic(times))
        return torch.cat([scale, periodic], dim=-1)

    def ttcn(self, x_with_time: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        total, patch_len, _ = mask.shape
        filters = self.filter_generators(x_with_time)
        filters = filters * mask + (1.0 - mask) * (-1e8)
        filters = F.softmax(filters, dim=1)
        filters = filters.view(total, patch_len, self.ttcn_dim, -1)
        x_broad = x_with_time.unsqueeze(2).expand(-1, -1, self.ttcn_dim, -1)
        return torch.relu(torch.sum(torch.sum(x_broad * filters, dim=1), dim=-1) + self.t_bias)

    def _prepare_global_inputs(
        self,
        x: torch.Tensor,
        x_mark: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len, num_sensors = x.shape
        time_features = x_mark[:, :, [0]]
        time_expanded = time_features.repeat(1, 1, num_sensors)
        x_flat = x.permute(0, 2, 1).reshape(batch_size * num_sensors, seq_len, 1)
        t_flat = time_expanded.permute(0, 2, 1).reshape(batch_size * num_sensors, seq_len, 1)
        mask_flat = x_mask.permute(0, 2, 1).reshape(batch_size * num_sensors, seq_len, 1)
        return x_flat, t_flat, mask_flat, time_features

    def _process_local_branch(
        self,
        x: torch.Tensor,
        time_features: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, num_sensors = x.shape
        remainder = seq_len % self.n_patch
        if remainder:
            pad_len = self.n_patch - remainder
            x = F.pad(x, (0, 0, 0, pad_len), value=0.0)
            x_mask = F.pad(x_mask, (0, 0, 0, pad_len), value=0.0)
            time_features = F.pad(time_features, (0, 0, 0, pad_len), value=0.0)

        padded_len = x.shape[1]
        patch_len = padded_len // self.n_patch
        x_patches = x.reshape(batch_size, self.n_patch, patch_len, num_sensors)
        mask_patches = x_mask.reshape(batch_size, self.n_patch, patch_len, num_sensors)
        t_patches = time_features.reshape(batch_size, self.n_patch, patch_len, 1).repeat(
            1, 1, 1, num_sensors
        )

        x_patches = x_patches.permute(0, 3, 1, 2).reshape(-1, patch_len, 1)
        mask_patches = mask_patches.permute(0, 3, 1, 2).reshape(-1, patch_len, 1)
        t_patches = t_patches.permute(0, 3, 1, 2).reshape(-1, patch_len, 1)
        time_encoding = self.learnable_time_encoding(t_patches)
        x_with_time = torch.cat([x_patches, time_encoding], dim=-1)
        return self._imts_logic(x_with_time, mask_patches, batch_size)

    def _imts_logic(
        self,
        x_with_time: torch.Tensor,
        mask_patches: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        patch_valid = mask_patches.sum(dim=1) > 0
        x_patch = self.ttcn(x_with_time, mask_patches)
        x_patch = torch.cat([x_patch, patch_valid], dim=-1)
        x_patch = x_patch.view(batch_size, self.num_sensors, self.n_patch, -1)
        batch_curr, num_sensors, num_patches, dim = x_patch.shape

        node_identities = self.node_emb.permute(0, 2, 1, 3)
        x_patch = x_patch + node_identities
        x_patch = self.position(x_patch.view(batch_curr * num_sensors, num_patches, dim))
        x_patch = x_patch.view(batch_curr, num_sensors, num_patches, dim)

        query = self.query_patches.expand(batch_curr, num_sensors, -1, -1)
        scores = torch.matmul(query, x_patch.transpose(-1, -2)) / math.sqrt(dim)
        weights = torch.softmax(scores, dim=-1)
        x_curr = torch.matmul(weights, x_patch)

        for layer_idx in range(self.cfg.n_layer):
            patch_in = x_curr.permute(0, 1, 3, 2)
            patch_out = self.patch_mixer_layers[layer_idx](patch_in).permute(0, 1, 3, 2)
            x_curr = self.norm_patch[layer_idx](x_curr + patch_out)

            var_in = x_curr.permute(0, 2, 3, 1)
            var_out = self.var_mixer_layers[layer_idx](var_in).permute(0, 3, 1, 2)
            x_curr = self.norm_var[layer_idx](x_curr + var_out)

        x_curr = x_curr.reshape(batch_curr, self.num_sensors, -1)
        return self.temporal_agg(x_curr)

    def forward(
        self,
        x: torch.Tensor,
        x_mark: torch.Tensor,
        x_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, num_sensors = x.shape
        if num_sensors != self.num_sensors:
            raise ValueError(
                f"Expected {self.num_sensors} sensors, got {num_sensors}"
            )
        x_flat, t_flat, mask_flat, time_features = self._prepare_global_inputs(
            x,
            x_mark,
            x_mask,
        )
        h_freq_flat, _ = self.global_nudft(x_flat, t_flat, mask_flat)
        h_freq = h_freq_flat.view(batch_size, num_sensors, -1)
        h_time = self._process_local_branch(x, time_features, x_mask)
        return self.output_norm(h_time + self.fusion_weight * h_freq)
