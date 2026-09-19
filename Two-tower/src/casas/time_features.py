import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TimeFeatureConfig:
    d_model: int
    hour_sin_cos: bool = True
    weekday_sin_cos: bool = True
    use_rff: bool = True
    rff_dim: int = 16
    rff_scale: float = 0.01
    use_relative_time: bool = True
    use_signed_log: bool = True
    mlp_hidden_dim: Optional[int] = None
    dropout: float = 0.1


class TimeFeatureEncoder(nn.Module):
    """共享时间编码器：统一为 context/query 生成 token 级时间嵌入。"""

    def __init__(self, cfg: TimeFeatureConfig):
        super().__init__()
        self.cfg = cfg

        feature_dim = 0
        if cfg.use_relative_time:
            feature_dim += 1
        if cfg.use_signed_log:
            feature_dim += 1
        if cfg.hour_sin_cos:
            feature_dim += 2
        if cfg.weekday_sin_cos:
            feature_dim += 2
        if cfg.use_rff and cfg.rff_dim > 0:
            feature_dim += 2 * cfg.rff_dim
            self.register_buffer(
                "rff_freq",
                torch.randn(cfg.rff_dim) * cfg.rff_scale,
            )
        else:
            self.register_buffer("rff_freq", None)

        if feature_dim == 0:
            raise ValueError("时间特征维度为0，请至少启用一种时间特征")

        hidden_dim = cfg.mlp_hidden_dim or max(cfg.d_model, feature_dim)
        self.proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )

    def _resolve_anchor_time(
        self,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if anchor_time is not None:
            anchor_time = anchor_time.to(device=timestamps.device, dtype=torch.float32)
            if anchor_time.dim() == 0:
                anchor_time = anchor_time.unsqueeze(0)
            return anchor_time.view(timestamps.size(0))

        if key_padding_mask is not None:
            valid = ~key_padding_mask.bool()
            masked_ts = timestamps.masked_fill(~valid, float("-inf"))
            inferred = masked_ts.max(dim=1).values
            return torch.where(torch.isfinite(inferred), inferred, torch.zeros_like(inferred))

        return timestamps.max(dim=1).values

    def forward(
        self,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            timestamps: [B, L] 时间戳
            anchor_time: [B] 锚点时间，用于统一 context/query 的相对时间坐标
            key_padding_mask: [B, L] True 表示 padding
        """
        cfg = self.cfg
        timestamps = timestamps.float()
        anchor = self._resolve_anchor_time(timestamps, anchor_time, key_padding_mask).unsqueeze(1)
        rel_seconds = timestamps - anchor

        features = []
        device = timestamps.device

        if cfg.use_relative_time:
            rel_scale = rel_seconds.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
            rel_norm = rel_seconds / rel_scale
            features.append(rel_norm.unsqueeze(-1))

        if cfg.use_signed_log:
            signed_log = torch.sign(rel_seconds) * torch.log1p(rel_seconds.abs())
            signed_log_scale = signed_log.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
            features.append((signed_log / signed_log_scale).unsqueeze(-1))

        if cfg.hour_sin_cos:
            hour_angle = torch.remainder(timestamps, 24.0 * 3600.0) / (24.0 * 3600.0) * (2 * math.pi)
            features.append(torch.stack([torch.sin(hour_angle), torch.cos(hour_angle)], dim=-1))

        if cfg.weekday_sin_cos:
            week_angle = torch.remainder(timestamps, 7.0 * 24.0 * 3600.0) / (7.0 * 24.0 * 3600.0) * (2 * math.pi)
            features.append(torch.stack([torch.sin(week_angle), torch.cos(week_angle)], dim=-1))

        if cfg.use_rff and self.rff_freq is not None:
            rel_hours = rel_seconds.unsqueeze(-1) / 3600.0
            rel_scaled = rel_hours * self.rff_freq.to(device)
            rff_feat = torch.cat([torch.sin(rel_scaled), torch.cos(rel_scaled)], dim=-1)
            features.append(rff_feat)

        if not features:
            raise RuntimeError("未生成任何时间特征")

        time_features = torch.cat(features, dim=-1)
        time_emb = self.proj(time_features)

        if key_padding_mask is not None:
            time_emb = time_emb.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        return time_emb

