"""Standalone G3 conditional sequence discriminator.

The class in this file follows the first-version G3 specification. Each batch
row is one complete history/query window. A call constructs [C; (Q, value)]
for that row; the real and fake calls reuse every field in batch and differ
only in candidate_values.

Batch contract
--------------
Required keys, all batch first:

anchor_time       [B], seconds in the same coordinate as event times
context_sensor    [B,H], 0-based sensor IDs
context_value     [B,H] or [B,H,1]
context_time      [B,H], seconds
context_mask      [B,H] bool, True means padding
query_sensor      [B,F], 0-based sensor IDs
query_time        [B,F], seconds
query_mask        [B,F] bool, True means padding

The constructor receives the frozen MiniLM semantic table
semantic_embeddings [N,E], whose rows use the same 0-based sensor IDs. The
table is registered as a non-trainable buffer; no trainable sensor-ID
embedding is created. target_reg and mask_reg can stay in the batch for the
predictor loss but are not read here.

The future token features are candidate value, the frozen semantic vector,
relative time, hour-of-day sine/cosine, and a future-type scalar. History
tokens use the same features with the observed context value and a
history-type scalar. There is no real/fake type and no hand-crafted delta.

The encoder is a two-layer bidirectional TransformerEncoder with hidden 128,
four heads, FFN 256, and dropout 0.1 by default. The sequence logit is the
linear head applied to the masked mean of valid future hidden states. No
different windows are concatenated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

import torch
from torch import Tensor, nn


class ConditionalSequenceDiscriminator(nn.Module):
    """Sequence-level conditional discriminator for complete query windows."""

    _REQUIRED_KEYS = (
        "anchor_time",
        "context_sensor",
        "context_value",
        "context_time",
        "context_mask",
        "query_sensor",
        "query_time",
        "query_mask",
    )

    def __init__(
        self,
        semantic_embeddings: Tensor,
        hidden: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.1,
        max_history_tokens: Optional[int] = None,
    ) -> None:
        super().__init__()
        semantic_table = torch.as_tensor(semantic_embeddings)
        if semantic_table.ndim != 2:
            raise ValueError(
                "semantic_embeddings must have shape [num_sensors, embedding_dim]"
            )
        if semantic_table.shape[0] <= 0 or semantic_table.shape[1] <= 0:
            raise ValueError("semantic_embeddings must have non-empty dimensions")
        if not torch.is_floating_point(semantic_table):
            semantic_table = semantic_table.float()
        if not torch.isfinite(semantic_table).all():
            raise ValueError("semantic_embeddings contains non-finite values")
        if int(hidden) <= 0 or int(hidden) % int(nhead) != 0:
            raise ValueError("hidden must be positive and divisible by nhead")
        if int(nhead) <= 0 or int(num_layers) <= 0:
            raise ValueError("nhead and num_layers must be positive")
        if int(ff_dim) <= 0:
            raise ValueError("ff_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if max_history_tokens is not None and int(max_history_tokens) <= 0:
            raise ValueError("max_history_tokens must be None or a positive integer")

        self.hidden = int(hidden)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.ff_dim = int(ff_dim)
        self.dropout_p = float(dropout)
        self.max_history_tokens = (
            None if max_history_tokens is None else int(max_history_tokens)
        )
        self.embedding_dim = int(semantic_table.shape[1])
        self.register_buffer(
            "semantic_embeddings",
            semantic_table.detach().clone(),
            persistent=True,
        )

        # value (one scalar) + semantic vector + relative time + hourly cycle
        # + history/future provenance type.
        token_input_dim = 1 + self.embedding_dim + 1 + 2 + 1
        self.token_projection = nn.Sequential(
            nn.Linear(token_input_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout_p),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden,
            nhead=self.nhead,
            dim_feedforward=self.ff_dim,
            dropout=self.dropout_p,
            activation="gelu",
            batch_first=True,
        )
        # No causal mask is supplied: the encoder is bidirectional over the
        # complete history plus candidate-future sequence.
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
        )
        self.logit_head = nn.Linear(self.hidden, 1)

        # This dictionary is intentionally easy for a runner to persist.
        self._config = {
            "name": "conditional_sequence_discriminator",
            "semantic_embedding_dim": self.embedding_dim,
            "num_sensors": int(semantic_table.shape[0]),
            "hidden": self.hidden,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_p,
            "max_history_tokens": self.max_history_tokens,
            "effective_max_history_tokens": self.max_history_tokens,
            "history_truncation": (
                "most_recent_valid"
                if self.max_history_tokens is not None
                else "none"
            ),
            "lossless_batch_padding_trim": True,
            "mask_semantics": "True means padding",
            "pooling": "future_valid_masked_mean",
            "bidirectional": True,
            "uses_real_fake_type": False,
            "uses_trainable_sensor_id": False,
            "uses_manual_delta": False,
        }

    def get_config(self) -> dict[str, Any]:
        """Return a copy suitable for saving in a run config or result."""
        return dict(self._config)

    @staticmethod
    def _tensor(
        value: Any,
        *,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        if isinstance(value, Tensor):
            out = value.to(device=device)
        else:
            out = torch.as_tensor(value, device=device)
        return out if dtype is None else out.to(dtype=dtype)

    @staticmethod
    def _length(value: Any, batch_size: int, name: str) -> int:
        shape = tuple(value.shape) if isinstance(value, Tensor) else tuple(
            torch.as_tensor(value).shape
        )
        if len(shape) == 3 and shape[-1] == 1:
            shape = shape[:2]
        if len(shape) != 2 or shape[0] != batch_size:
            raise ValueError(
                f"{name} must be rank-2 with first dim {batch_size}, got {shape}"
            )
        return int(shape[1])

    @classmethod
    def _matrix(
        cls,
        value: Any,
        *,
        name: str,
        batch_size: int,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        out = cls._tensor(value, device=device, dtype=dtype)
        if out.ndim == 3 and out.shape[-1] == 1:
            out = out.squeeze(-1)
        if tuple(out.shape) != (batch_size, length):
            raise ValueError(
                f"{name} must have shape [{batch_size}, {length}], got {tuple(out.shape)}"
            )
        return out

    @classmethod
    def _values(
        cls,
        value: Any,
        *,
        name: str,
        batch_size: int,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        out = cls._tensor(value, device=device, dtype=dtype)
        if out.ndim == 2:
            if tuple(out.shape) != (batch_size, length):
                raise ValueError(
                    f"{name} must have shape [{batch_size}, {length}] or "
                    f"[{batch_size}, {length}, 1], got {tuple(out.shape)}"
                )
            out = out.unsqueeze(-1)
        if tuple(out.shape) != (batch_size, length, 1):
            raise ValueError(
                f"{name} must have shape [{batch_size}, {length}, 1] or "
                f"[{batch_size}, {length}], got {tuple(out.shape)}"
            )
        return out

    @classmethod
    def _padding_mask(
        cls,
        value: Any,
        *,
        name: str,
        batch_size: int,
        length: int,
        device: torch.device,
    ) -> Tensor:
        out = cls._tensor(value, device=device)
        if out.ndim == 3 and out.shape[-1] == 1:
            out = out.squeeze(-1)
        if tuple(out.shape) != (batch_size, length):
            raise ValueError(
                f"{name} must have shape [{batch_size}, {length}], got {tuple(out.shape)}"
            )
        return out.bool()

    def _lookup_semantics(self, sensor: Tensor) -> Tensor:
        if sensor.numel():
            low = int(sensor.min().item())
            high = int(sensor.max().item())
            if low < 0 or high >= self.semantic_embeddings.shape[0]:
                raise IndexError(
                    f"sensor IDs [{low}, {high}] are outside the supplied semantic "
                    f"table with {self.semantic_embeddings.shape[0]} rows"
                )
        # Indexing a registered buffer is non-trainable. The returned values
        # are also detached in case a caller replaces the buffer deliberately.
        return self.semantic_embeddings[sensor].detach()

    @staticmethod
    def _zero_masked(values: Tensor, mask: Tensor) -> Tensor:
        return values.masked_fill(mask.unsqueeze(-1), 0.0)

    @staticmethod
    def _recent_history(
        sensor: Tensor,
        values: Tensor,
        times: Tensor,
        semantics: Tensor,
        mask: Tensor,
        anchor: Tensor,
        cap: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Keep each row's most recent valid events and left-pad to one length."""
        batch_size = sensor.shape[0]
        input_len = sensor.shape[1]
        output_len = min(cap, input_len)
        device = sensor.device
        embedding_dim = semantics.shape[-1]

        out_sensor = torch.zeros(
            (batch_size, output_len), dtype=sensor.dtype, device=device
        )
        out_values = torch.zeros(
            (batch_size, output_len, 1), dtype=values.dtype, device=device
        )
        out_times = anchor.unsqueeze(1).expand(batch_size, output_len).clone()
        out_semantics = torch.zeros(
            (batch_size, output_len, embedding_dim),
            dtype=semantics.dtype,
            device=device,
        )
        out_mask = torch.ones(
            (batch_size, output_len), dtype=torch.bool, device=device
        )

        for row in range(batch_size):
            valid = (~mask[row]).nonzero(as_tuple=False).flatten()
            keep = valid[-output_len:]
            if keep.numel() == 0:
                continue
            start = output_len - int(keep.numel())
            out_sensor[row, start:] = sensor[row, keep]
            out_values[row, start:] = values[row, keep]
            out_times[row, start:] = times[row, keep]
            out_semantics[row, start:] = semantics[row, keep]
            out_mask[row, start:] = False
        return out_sensor, out_values, out_times, out_semantics, out_mask

    @staticmethod
    def _hour_cycle(times: Tensor) -> Tensor:
        phase = torch.remainder(times, 86400.0) * (2.0 * torch.pi / 86400.0)
        return torch.stack((phase.sin(), phase.cos()), dim=-1)

    def forward(
        self,
        batch: Mapping[str, Any],
        candidate_values: Tensor,
    ) -> Tensor:
        """Return an unnormalized BCE-with-logits sequence score [B]."""
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping of named tensors")
        missing = [key for key in self._REQUIRED_KEYS if key not in batch]
        if missing:
            raise KeyError(f"batch is missing required keys: {missing}")
        if candidate_values is None:
            raise ValueError("candidate_values is required; pass Y or Y_hat explicitly")

        weight = self.token_projection[0].weight
        device = weight.device
        dtype = weight.dtype
        candidate = self._tensor(
            candidate_values, device=device, dtype=dtype
        )
        if candidate.ndim == 2:
            batch_size, future_len = candidate.shape
            candidate = candidate.unsqueeze(-1)
        elif candidate.ndim == 3 and candidate.shape[-1] == 1:
            batch_size, future_len = candidate.shape[:2]
        else:
            raise ValueError(
                "candidate_values must have shape [B,F] or [B,F,1]"
            )

        context_len = self._length(
            batch["context_sensor"], batch_size, "context_sensor"
        )
        context_sensor = self._matrix(
            batch["context_sensor"],
            name="context_sensor",
            batch_size=batch_size,
            length=context_len,
            device=device,
            dtype=torch.long,
        )
        query_sensor = self._matrix(
            batch["query_sensor"],
            name="query_sensor",
            batch_size=batch_size,
            length=future_len,
            device=device,
            dtype=torch.long,
        )
        context_values = self._values(
            batch["context_value"],
            name="context_value",
            batch_size=batch_size,
            length=context_len,
            device=device,
            dtype=dtype,
        )
        context_times = self._matrix(
            batch["context_time"],
            name="context_time",
            batch_size=batch_size,
            length=context_len,
            device=device,
            dtype=dtype,
        )
        query_times = self._matrix(
            batch["query_time"],
            name="query_time",
            batch_size=batch_size,
            length=future_len,
            device=device,
            dtype=dtype,
        )
        context_mask = self._padding_mask(
            batch["context_mask"],
            name="context_mask",
            batch_size=batch_size,
            length=context_len,
            device=device,
        )
        query_mask = self._padding_mask(
            batch["query_mask"],
            name="query_mask",
            batch_size=batch_size,
            length=future_len,
            device=device,
        )
        if batch.get("context_slot_mask") is not None:
            context_mask = context_mask | self._padding_mask(
                batch["context_slot_mask"],
                name="context_slot_mask",
                batch_size=batch_size,
                length=context_len,
                device=device,
            )
        if batch.get("query_slot_mask") is not None:
            query_mask = query_mask | self._padding_mask(
                batch["query_slot_mask"],
                name="query_slot_mask",
                batch_size=batch_size,
                length=future_len,
                device=device,
            )

        anchor = self._tensor(
            batch["anchor_time"], device=device, dtype=dtype
        )
        if anchor.ndim == 0:
            anchor = anchor.expand(batch_size)
        elif anchor.ndim == 2 and anchor.shape[-1] == 1:
            anchor = anchor.squeeze(-1)
        if tuple(anchor.shape) != (batch_size,):
            raise ValueError(
                f"anchor_time must have shape [{batch_size}], got {tuple(anchor.shape)}"
            )

        # The predictor pads history to a fixed length on the left and
        # queries on the right. Discard only columns padded for every row in
        # this batch; keep every valid event and any interior masked slots.
        context_valid_columns = (~context_mask).any(dim=0).nonzero(as_tuple=False).flatten()
        if context_valid_columns.numel():
            first_context = int(context_valid_columns[0].item())
            context_sensor = context_sensor[:, first_context:]
            context_values = context_values[:, first_context:]
            context_times = context_times[:, first_context:]
            context_mask = context_mask[:, first_context:]
        else:
            context_sensor = context_sensor[:, :0]
            context_values = context_values[:, :0]
            context_times = context_times[:, :0]
            context_mask = context_mask[:, :0]
        query_valid_columns = (~query_mask).any(dim=0).nonzero(as_tuple=False).flatten()
        if not query_valid_columns.numel():
            raise ValueError("Every batch needs at least one valid future token")
        future_end = int(query_valid_columns[-1].item()) + 1
        query_sensor = query_sensor[:, :future_end]
        query_times = query_times[:, :future_end]
        query_mask = query_mask[:, :future_end]
        candidate = candidate[:, :future_end]

        context_semantics = self._lookup_semantics(context_sensor)
        query_semantics = self._lookup_semantics(query_sensor)

        if self.max_history_tokens is not None:
            (
                context_sensor,
                context_values,
                context_times,
                context_semantics,
                context_mask,
            ) = self._recent_history(
                context_sensor,
                context_values,
                context_times,
                context_semantics,
                context_mask,
                anchor,
                self.max_history_tokens,
            )

        # Padding values are inert as well as masked. This makes it impossible
        # for a padded candidate readout to change a sequence logit.
        context_sensor = context_sensor.masked_fill(context_mask, 0)
        context_values = self._zero_masked(context_values, context_mask)
        context_times = torch.where(
            context_mask, anchor.unsqueeze(1), context_times
        )
        context_semantics = self._zero_masked(context_semantics, context_mask)
        candidate = self._zero_masked(candidate, query_mask)
        query_times = torch.where(query_mask, anchor.unsqueeze(1), query_times)
        query_semantics = self._zero_masked(query_semantics, query_mask)

        valid_future = ~query_mask
        if valid_future.sum(dim=1).eq(0).any():
            rows = valid_future.sum(dim=1).eq(0).nonzero(
                as_tuple=False
            ).flatten().tolist()
            raise ValueError(
                f"Every window needs at least one valid future token; empty rows={rows}"
            )

        context_relative = (
            context_times - anchor.unsqueeze(1)
        ) / 3600.0
        query_relative = (
            query_times - anchor.unsqueeze(1)
        ) / 3600.0
        context_type = torch.full_like(context_relative, -1.0)
        query_type = torch.full_like(query_relative, 1.0)

        context_features = torch.cat(
            (
                context_values,
                context_semantics.to(dtype=dtype),
                context_relative.unsqueeze(-1),
                self._hour_cycle(context_times),
                context_type.unsqueeze(-1),
            ),
            dim=-1,
        )
        query_features = torch.cat(
            (
                candidate,
                query_semantics.to(dtype=dtype),
                query_relative.unsqueeze(-1),
                self._hour_cycle(query_times),
                query_type.unsqueeze(-1),
            ),
            dim=-1,
        )

        context_hidden = self.token_projection(context_features)
        query_hidden = self.token_projection(query_features)
        sequence = torch.cat((context_hidden, query_hidden), dim=1)
        key_padding_mask = torch.cat((context_mask, query_mask), dim=1)

        encoded = self.encoder(
            sequence,
            src_key_padding_mask=key_padding_mask,
        )
        future_encoded = encoded[:, context_hidden.shape[1] :, :]
        count = valid_future.sum(dim=1, keepdim=True).to(encoded.dtype)
        pooled = (
            future_encoded.masked_fill(~valid_future.unsqueeze(-1), 0.0).sum(dim=1)
            / count.clamp_min(1.0)
        )
        return self.logit_head(pooled).squeeze(-1)


# Keep the descriptive G3 name available to callers that use it directly.
G3ConditionalDiscriminator = ConditionalSequenceDiscriminator

__all__ = ["ConditionalSequenceDiscriminator", "G3ConditionalDiscriminator"]
