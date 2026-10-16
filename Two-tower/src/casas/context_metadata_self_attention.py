"""Isolated context-side metadata self-attention experiments for MAHV.

This module deliberately wraps an existing ``DualTowerModel`` instead of
adding experimental branches to ``dual_tower_model.py``.  The wrapped MAHV
query decoder is unchanged; only the context hidden states passed to it are
refined or replaced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import weakref

import torch
import torch.nn as nn

from .dual_tower_model import DualTowerModel


GATED_RESIDUAL = "gated_residual"
REPLACEMENT = "replacement"
SUPPORTED_VARIANTS = frozenset({GATED_RESIDUAL, REPLACEMENT})


@dataclass(frozen=True)
class ContextMetadataSelfAttentionConfig:
    """Configuration owned only by the context self-attention experiment."""

    variant: str
    alpha_init: float = 0.01

    def __post_init__(self) -> None:
        normalized = str(self.variant).strip().lower()
        if normalized not in SUPPORTED_VARIANTS:
            raise ValueError(
                "context metadata self-attention variant must be one of "
                f"{sorted(SUPPORTED_VARIANTS)}, got {self.variant!r}"
            )
        object.__setattr__(self, "variant", normalized)
        if not torch.isfinite(torch.tensor(float(self.alpha_init))):
            raise ValueError("context metadata self-attention alpha_init must be finite")


class ContextMetadataSelfAttention(nn.Module):
    """Use context metadata for Q/K and encoded context hidden states for V."""

    def __init__(
        self,
        *,
        d_model: int,
        num_heads: int,
        dropout: float,
        config: ContextMetadataSelfAttentionConfig,
    ):
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError(
                f"num_heads={num_heads} must be a positive divisor of d_model={d_model}"
            )

        self.variant = config.variant
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        if self.variant == GATED_RESIDUAL:
            self.residual_alpha = nn.Parameter(
                torch.tensor(float(config.alpha_init), dtype=torch.float32)
            )
        else:
            self.register_parameter("residual_alpha", None)

    def _validate_inputs(
        self,
        context_metadata: torch.Tensor,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor],
    ) -> None:
        if context_metadata.ndim != 3 or context_hidden.ndim != 3:
            raise ValueError("context metadata and hidden states must both have shape [B, L, D]")
        if context_metadata.shape != context_hidden.shape:
            raise ValueError(
                "context metadata shape must match context hidden shape, got "
                f"{tuple(context_metadata.shape)} vs {tuple(context_hidden.shape)}"
            )
        if context_mask is not None and context_mask.shape != context_hidden.shape[:2]:
            raise ValueError(
                "context mask must have shape [B, L], got "
                f"{tuple(context_mask.shape)} for hidden {tuple(context_hidden.shape)}"
            )

    def _fuse(
        self,
        context_hidden: torch.Tensor,
        attended_hidden: torch.Tensor,
    ) -> torch.Tensor:
        if self.variant == GATED_RESIDUAL:
            if self.residual_alpha is None:
                raise RuntimeError("gated residual variant is missing residual_alpha")
            return context_hidden + self.residual_alpha.to(context_hidden.dtype) * attended_hidden
        return attended_hidden

    def forward(
        self,
        *,
        context_metadata: torch.Tensor,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        self._validate_inputs(context_metadata, context_hidden, context_mask)
        batch_size, context_len, _ = context_hidden.shape
        if context_len == 0:
            return context_hidden

        if context_mask is None:
            mask = torch.zeros(
                batch_size,
                context_len,
                dtype=torch.bool,
                device=context_hidden.device,
            )
        else:
            mask = context_mask.bool()

        metadata = context_metadata.masked_fill(mask.unsqueeze(-1), 0.0)
        hidden = context_hidden.masked_fill(mask.unsqueeze(-1), 0.0)

        # MultiheadAttention cannot consume a row whose every key is masked.
        # Temporarily expose one zero key and explicitly zero that sample later.
        no_valid_context = (~mask).sum(dim=1) == 0
        safe_key_mask = mask
        if no_valid_context.any():
            safe_key_mask = mask.clone()
            safe_key_mask[no_valid_context, 0] = False

        attended_hidden, _ = self.attention(
            query=metadata,
            key=metadata,
            value=hidden,
            key_padding_mask=safe_key_mask,
            need_weights=False,
        )
        attended_hidden = attended_hidden.masked_fill(mask.unsqueeze(-1), 0.0)
        if no_valid_context.any():
            attended_hidden = attended_hidden.masked_fill(
                no_valid_context.view(-1, 1, 1),
                0.0,
            )

        refined_hidden = self._fuse(hidden, attended_hidden)
        return refined_hidden.masked_fill(mask.unsqueeze(-1), 0.0)


class ContextMetadataSelfAttentionTower(nn.Module):
    """Decorate a context tower while preserving its public decoder helpers."""

    def __init__(
        self,
        *,
        base_tower: nn.Module,
        owner_model: DualTowerModel,
        config: ContextMetadataSelfAttentionConfig,
    ):
        super().__init__()
        self.base_tower = base_tower
        self.context_backbone = owner_model.cfg.context_backbone
        self.cfg = owner_model.cfg
        self.refiner = ContextMetadataSelfAttention(
            d_model=owner_model.cfg.d_model,
            num_heads=owner_model.cfg.attention_heads,
            dropout=owner_model.cfg.dropout,
            config=config,
        )
        # A weak reference avoids registering the complete owner model as a
        # child of its own context tower.  Metadata encoding still uses the
        # exact device/time/value embedding path of the wrapped MAHV model.
        object.__setattr__(self, "_owner_ref", weakref.ref(owner_model))

    def _owner(self) -> DualTowerModel:
        owner = self._owner_ref()
        if owner is None:
            raise RuntimeError("wrapped MAHV model is no longer available")
        return owner

    def forward(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        outputs = self.base_tower(
            sensor_idx,
            values,
            timestamps,
            anchor_time=anchor_time,
            key_padding_mask=key_padding_mask,
        )
        context_hidden = outputs["context_hidden"]
        context_mask = outputs.get("context_mask", key_padding_mask)
        context_sensor = outputs.get("context_token_sensor", sensor_idx)
        context_time = outputs.get("context_token_time", timestamps)
        context_value = outputs.get("context_token_value", values)

        if context_time is None:
            raise RuntimeError(
                "context metadata self-attention requires token-aligned context timestamps"
            )
        expected_shape = context_hidden.shape[:2]
        for name, tensor in (
            ("context_sensor", context_sensor),
            ("context_time", context_time),
            ("context_value", context_value),
        ):
            if tensor is None or tensor.shape[:2] != expected_shape:
                shape = None if tensor is None else tuple(tensor.shape)
                raise RuntimeError(
                    f"{name} must align with context hidden {tuple(expected_shape)}, got {shape}"
                )

        owner = self._owner()
        context_metadata = owner._metadata_context_repr(
            context_sensor=context_sensor,
            context_time=context_time,
            context_value=context_value,
            context_mask=context_mask,
            anchor_time=anchor_time,
        )
        refined_hidden = self.refiner(
            context_metadata=context_metadata,
            context_hidden=context_hidden,
            context_mask=context_mask,
        )

        if context_mask is None:
            context_vec = refined_hidden.mean(dim=1)
        else:
            valid = (~context_mask.bool()).to(refined_hidden.dtype).unsqueeze(-1)
            context_vec = refined_hidden.sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)

        refined_outputs = dict(outputs)
        refined_outputs["context_hidden"] = refined_hidden
        refined_outputs["context_vec"] = context_vec
        return refined_outputs

    def denormalize_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        return self.base_tower.denormalize_prediction(prediction)

    def scale0_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.base_tower.scale0_projection(hidden)

    def scale0_temporal_weight(self) -> torch.Tensor:
        return self.base_tower.scale0_temporal_weight()

    def scale0_temporal_bias(self) -> Optional[torch.Tensor]:
        return self.base_tower.scale0_temporal_bias()


class ContextMetadataSelfAttentionModel(nn.Module):
    """Experiment-only wrapper around an otherwise unchanged MAHV model."""

    def __init__(
        self,
        base_model: DualTowerModel,
        config: ContextMetadataSelfAttentionConfig,
    ):
        super().__init__()
        if base_model.query_decoder_mode != "metadata_attention_hypernetwork":
            raise ValueError(
                "context metadata self-attention experiments require "
                "query_decoder_mode='metadata_attention_hypernetwork'"
            )
        if base_model.attention_key_source != "metadata_value":
            raise ValueError(
                "context metadata self-attention experiments require the current "
                "MAHV attention_key_source='metadata_value'"
            )
        if base_model.metadata_value_proj is None:
            raise ValueError("MAHV metadata value projection is required")
        if str(base_model.cfg.context_backbone).lower() != "timemixer_full":
            raise ValueError(
                "context metadata self-attention experiments currently require "
                "context_backbone='timemixer_full'"
            )

        original_context_tower = base_model.context_tower
        base_model.context_tower = ContextMetadataSelfAttentionTower(
            base_tower=original_context_tower,
            owner_model=base_model,
            config=config,
        )
        self.base_model = base_model
        self.cfg = base_model.cfg
        self.experiment_config = config

    @property
    def context_self_attention(self) -> ContextMetadataSelfAttention:
        return self.base_model.context_tower.refiner

    def forward(self, batch: dict) -> dict:
        return self.base_model(batch)

    def get_embedding(self, sensor_idx: torch.Tensor) -> torch.Tensor:
        return self.base_model.get_embedding(sensor_idx)
