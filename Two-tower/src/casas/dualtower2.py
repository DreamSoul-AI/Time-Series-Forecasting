"""
Dual-Tower V2: 在 dualtower1 基础上修复 R8/R9/R10 的实现。

设计目标：
1. R8: `context_hidden -> TM-style temporal decoder`
2. R9: 优先使用 TimeMixer 编码器的原生多尺度输出，而不是事后池化伪造
3. R10: 将 query 作为轻量 conditioning，而不是主导预测
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dualtower1 import (
    DualTowerConfig as _BaseDualTowerConfig,
    _infer_anchor_time,
    _load_src_timemixer_class,
    _override_module_dropout,
    _resolve_context_head_input,
    _resolve_head_mode,
    _resolve_interaction_mode,
    _resolve_prediction_mode,
    _resolve_timemixer_pred_len,
    _resolve_tm_decoder_input,
    _freeze_module,
    _load_context_state_dict,
    ContextBroadcastInteraction,
    ContextHiddenPredictionHead,
    ContextTower as _BaseContextTower,
    ContextVectorPredictionHead,
    CrossAttentionInteraction,
    PastDecomposableMixingBlock,
    QueryTower,
    SharedDeviceEmbedding,
    TimeFeatureConfig,
    TimeFeatureEncoder,
    ValueProjection,
)


@dataclass
class DualTowerConfig(_BaseDualTowerConfig):
    tm_condition_strength: float = 0.1


def _resolve_query_backbone(mode: str) -> str:
    resolved = str(mode or "mlp").lower()
    if resolved not in {"mlp", "timemixer"}:
        raise ValueError(f"Unsupported query_backbone: {mode}")
    return resolved


class TimeMixerContextBackbone(nn.Module):
    """使用 TimeMixer 编码器，并额外暴露原生多尺度编码输出。"""

    def __init__(self, cfg: DualTowerConfig, time_encoder: TimeFeatureEncoder):
        super().__init__()
        self.cfg = cfg
        self.time_encoder = time_encoder
        TimeMixerModel = _load_src_timemixer_class()
        data_shape = (cfg.context_max_len, 1)
        self.timemixer_pred_len = _resolve_timemixer_pred_len(cfg)
        self.timemixer = TimeMixerModel(
            data_shape=data_shape,
            hidden_size=cfg.d_model,
            target_size=1,
            seq_len=cfg.context_max_len,
            pred_len=self.timemixer_pred_len,
        )
        self.timemixer.dropout = cfg.dropout
        _override_module_dropout(self.timemixer, cfg.dropout)
        self._multi_scale_inputs_fn = getattr(
            self.timemixer,
            f"_{self.timemixer.__class__.__name__}__multi_scale_process_inputs",
        )

    def _build_timemixer_inputs(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value_feat = values.float()
        if key_padding_mask is not None:
            valid = (~key_padding_mask.bool()).unsqueeze(-1).float()
            value_feat = value_feat * valid
        sensor_ids = sensor_idx.long().clamp(min=0, max=127)
        return value_feat, sensor_ids

    def _build_multi_scale_masks(
        self,
        key_padding_mask: Optional[torch.Tensor],
        num_scales: int,
    ) -> list[torch.Tensor] | None:
        if key_padding_mask is None:
            return None

        window = max(1, int(self.cfg.down_sampling_window))
        valid = (~key_padding_mask.bool()).float().unsqueeze(1)
        masks: list[torch.Tensor] = []

        current_valid = valid
        for scale_idx in range(num_scales):
            masks.append(~current_valid.squeeze(1).bool())
            if scale_idx == num_scales - 1:
                break
            if current_valid.size(-1) < window:
                break
            current_valid = F.max_pool1d(
                current_valid,
                kernel_size=window,
                stride=window,
            )
        return masks

    def _extract_encoder_states(
        self,
        x_enc: torch.Tensor,
        sensor_ids: torch.Tensor,
        time_emb: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor] | None]:
        input_dict = {
            "data": x_enc,
            "sensor_ids": sensor_ids,
            "sensor_mask": key_padding_mask,
            "time_emb": time_emb,
            "time_mask": key_padding_mask,
        }

        batch_size = x_enc.size(0)
        x_enc_sampling_list = self._multi_scale_inputs_fn(x_enc)
        token_device_emb_list = self.timemixer._multi_scale_process_sensor_embeddings(
            input_dict,
            x_enc.device,
        )
        token_time_emb_list = self.timemixer._multi_scale_process_time_embeddings(
            input_dict,
            x_enc.device,
        )
        sample_device_embed = None
        if token_device_emb_list is None:
            sample_device_embed = self.timemixer._build_sample_device_embedding(
                input_dict,
                batch_size,
                x_enc.device,
            )

        x_list = []
        for i, x_scale in enumerate(x_enc_sampling_list):
            b_i, t_i, n_i = x_scale.size()
            x_scale = self.timemixer.normalize_layers[i](x_scale, "norm")
            if self.timemixer.channel_independence:
                x_scale = x_scale.permute(0, 2, 1).contiguous().reshape(b_i * n_i, t_i, 1)
            x_list.append(x_scale)

        x_list = self.timemixer.pre_enc(x_list)
        enc_out_list = []
        for i, x_scale in enumerate(x_list[0]):
            enc_out = self.timemixer.enc_embedding(x_scale, None)
            if token_device_emb_list is not None:
                scale_device_emb = token_device_emb_list[i]
                if self.timemixer.channel_independence:
                    scale_device_emb = scale_device_emb.repeat_interleave(
                        x_enc_sampling_list[i].size(-1),
                        dim=0,
                    )
                enc_out = enc_out + scale_device_emb
            else:
                if self.timemixer.channel_independence:
                    bn = x_scale.size(0)
                    n = self.timemixer.enc_in
                    b_eff = max(1, bn // max(1, n))
                    dev_emb_rep = sample_device_embed[:b_eff, :].repeat_interleave(n, dim=0).unsqueeze(1)
                else:
                    dev_emb_rep = sample_device_embed.unsqueeze(1)
                enc_out = enc_out + dev_emb_rep

            if token_time_emb_list is not None:
                scale_time_emb = token_time_emb_list[i]
                if self.timemixer.channel_independence:
                    scale_time_emb = scale_time_emb.repeat_interleave(
                        x_enc_sampling_list[i].size(-1),
                        dim=0,
                    )
                enc_out = enc_out + scale_time_emb
            enc_out_list.append(enc_out)

        for pdm_block in self.timemixer.pdm_blocks:
            enc_out_list = pdm_block(enc_out_list)

        context_hidden = self.timemixer._recover_fine_grained_hidden(enc_out_list[0], batch_size)
        multi_scale_context_hidden = [
            self.timemixer._recover_fine_grained_hidden(enc_out, batch_size)
            for enc_out in enc_out_list
        ]
        multi_scale_masks = self._build_multi_scale_masks(
            key_padding_mask=key_padding_mask,
            num_scales=len(multi_scale_context_hidden),
        )

        if multi_scale_masks is not None:
            multi_scale_context_hidden = [
                hidden.masked_fill(mask.unsqueeze(-1), 0.0)
                for hidden, mask in zip(multi_scale_context_hidden, multi_scale_masks)
            ]

        return context_hidden, multi_scale_context_hidden, multi_scale_masks

    def forward(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        x_enc, sensor_ids = self._build_timemixer_inputs(
            sensor_idx=sensor_idx,
            values=values,
            key_padding_mask=key_padding_mask,
        )
        time_emb = self.time_encoder(
            timestamps,
            anchor_time=anchor_time,
            key_padding_mask=key_padding_mask,
        )

        context_hidden, multi_scale_context_hidden, multi_scale_context_mask = self._extract_encoder_states(
            x_enc=x_enc,
            sensor_ids=sensor_ids,
            time_emb=time_emb,
            key_padding_mask=key_padding_mask,
        )

        timemixer_predicted_steps = None
        if str(self.cfg.prediction_mode).lower() == "timemixer_direct":
            outputs = self.timemixer(
                {
                    "data": x_enc,
                    "sensor_ids": sensor_ids,
                    "sensor_mask": key_padding_mask,
                    "time_emb": time_emb,
                    "time_mask": key_padding_mask,
                }
            )
            timemixer_predicted_steps = outputs.get("predicted_steps")

        if key_padding_mask is not None:
            valid = (~key_padding_mask.bool()).unsqueeze(-1).float()
            context_hidden = context_hidden * valid
            context_vec = context_hidden.sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            context_vec = context_hidden.mean(dim=1)

        return {
            "context_hidden": context_hidden,
            "context_vec": context_vec,
            "context_mask": key_padding_mask,
            "multi_scale_context_hidden": multi_scale_context_hidden,
            "multi_scale_context_mask": multi_scale_context_mask,
            "timemixer_predicted_steps": timemixer_predicted_steps,
        }


class ContextTower(_BaseContextTower):
    """复用 dualtower1 的非 TimeMixer 路径，仅替换 timemixer_full backbone。"""

    def __init__(
        self,
        cfg: DualTowerConfig,
        device_embedding: SharedDeviceEmbedding,
        time_encoder: TimeFeatureEncoder,
    ):
        pretrained_ckpt = cfg.context_pretrained_ckpt
        freeze_context = cfg.freeze_context
        cfg.context_pretrained_ckpt = ""
        cfg.freeze_context = False
        try:
            super().__init__(cfg, device_embedding, time_encoder)
        finally:
            cfg.context_pretrained_ckpt = pretrained_ckpt
            cfg.freeze_context = freeze_context
        if self.context_backbone == "timemixer_full":
            self.timemixer_backbone = TimeMixerContextBackbone(cfg, time_encoder)
            if cfg.context_pretrained_ckpt:
                _load_context_state_dict(self, cfg.context_pretrained_ckpt)
            if cfg.freeze_context:
                _freeze_module(self)
        else:
            if cfg.context_pretrained_ckpt:
                _load_context_state_dict(self, cfg.context_pretrained_ckpt)
            if cfg.freeze_context:
                _freeze_module(self)


class QueryTimeMixerTower(nn.Module):
    """Stronger query-side encoder using TimeMixer-style decomposition blocks."""

    def __init__(
        self,
        cfg: DualTowerConfig,
        device_embedding: SharedDeviceEmbedding,
        time_encoder: TimeFeatureEncoder,
    ):
        super().__init__()
        self.cfg = cfg
        self.device_embedding = device_embedding
        self.time_encoder = time_encoder
        self.horizon_value_proj = ValueProjection(1, cfg.d_model)
        self.position_embedding = nn.Embedding(max(1, cfg.pred_len), cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                PastDecomposableMixingBlock(
                    d_model=cfg.d_model,
                    moving_avg=cfg.moving_avg,
                    channel_independence=cfg.channel_independence,
                )
                for _ in range(max(1, cfg.query_mlp_layers))
            ]
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.output_norm = nn.LayerNorm(cfg.d_model)

    def forward(
        self,
        sensor_idx: torch.Tensor,
        query_times: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
        role_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        horizon = query_times - anchor_time.unsqueeze(1) if anchor_time is not None else query_times
        horizon = torch.nan_to_num(horizon.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if query_padding_mask is not None:
            horizon = horizon.masked_fill(query_padding_mask, 0.0)
        scale = horizon.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
        query_value = (horizon / scale).unsqueeze(-1)
        time_emb = self.time_encoder(
            query_times,
            anchor_time=anchor_time,
            key_padding_mask=query_padding_mask,
        )
        device_emb = self.device_embedding(sensor_idx.long())
        step_idx = torch.arange(sensor_idx.size(1), device=sensor_idx.device).unsqueeze(0).expand_as(sensor_idx)
        position_emb = self.position_embedding(step_idx.remainder(self.position_embedding.num_embeddings))
        query_vec = self.horizon_value_proj(query_value) + device_emb + time_emb + position_emb
        if role_emb is not None:
            query_vec = query_vec + role_emb
        if query_padding_mask is not None:
            query_vec = query_vec.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            query_vec = block(query_vec)
            if query_padding_mask is not None:
                query_vec = query_vec.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        query_vec = self.dropout(query_vec)
        query_vec = self.output_norm(query_vec)
        if query_padding_mask is not None:
            query_vec = query_vec.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return query_vec


class DotProductInteraction(nn.Module):
    """Parameter-light query/context interaction for attention ablation."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn_block = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query_tokens: torch.Tensor,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        query_norm = self.query_norm(query_tokens)
        context_norm = self.context_norm(context_hidden)
        scores = torch.matmul(query_norm, context_norm.transpose(1, 2)) / (query_norm.size(-1) ** 0.5)
        if context_mask is not None:
            scores = scores.masked_fill(context_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        attended = torch.matmul(weights, context_hidden)
        hidden = query_tokens + self.dropout(self.ffn_block(torch.cat([query_tokens, attended], dim=-1)))
        hidden = self.output_norm(hidden)
        if query_padding_mask is not None:
            hidden = hidden.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return hidden


class TMStyleDecoderHead(nn.Module):
    """TimeMixer 风格的时间维投影头，支持原生多尺度输入和轻量 query conditioning。"""

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        pred_len: int,
        down_sampling_layers: int = 3,
        down_sampling_window: int = 2,
        use_multiscale: bool = False,
        use_query_conditioning: bool = False,
        condition_strength: float = 0.1,
        denorm_layer: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.pred_len = pred_len
        self.use_multiscale = use_multiscale
        self.use_query_conditioning = use_query_conditioning
        self.condition_strength = float(condition_strength)
        self.denorm_layer = denorm_layer

        num_scales = down_sampling_layers + 1 if use_multiscale else 1
        scale_lengths = [
            max(1, seq_len // (down_sampling_window ** i))
            for i in range(num_scales)
        ]
        self.predict_layers = nn.ModuleList(
            [nn.Linear(scale_len, pred_len) for scale_len in scale_lengths]
        )
        self.projection = nn.Linear(d_model, 1)

        if use_query_conditioning:
            self.query_condition_proj = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
            )
        else:
            self.query_condition_proj = None

    def _align_query_condition(
        self,
        query_vec: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if query_mask is not None:
            query_vec = query_vec.masked_fill(query_mask.unsqueeze(-1), 0.0)
        if query_vec.size(1) != self.pred_len:
            query_vec = F.interpolate(
                query_vec.permute(0, 2, 1),
                size=self.pred_len,
                mode="linear",
                align_corners=False,
            ).permute(0, 2, 1)
        return query_vec

    def forward(
        self,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        multi_scale_context_hidden: list[torch.Tensor] | None = None,
        multi_scale_context_mask: list[torch.Tensor] | None = None,
        query_vec: Optional[torch.Tensor] = None,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_multiscale:
            if not multi_scale_context_hidden:
                raise RuntimeError("R9 需要原生多尺度编码输出，但当前 context_tower 未提供。")
            scale_inputs = multi_scale_context_hidden
            scale_masks = multi_scale_context_mask or [None] * len(scale_inputs)
        else:
            if context_mask is not None:
                context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)
            scale_inputs = [context_hidden]
            scale_masks = [context_mask]

        query_condition = None
        if self.use_query_conditioning and query_vec is not None:
            query_condition = self._align_query_condition(query_vec, query_mask)
            query_condition = self.query_condition_proj(query_condition)

        dec_out_list = []
        for i, x_scale in enumerate(scale_inputs[: len(self.predict_layers)]):
            scale_mask = scale_masks[i] if i < len(scale_masks) else None
            if scale_mask is not None:
                x_scale = x_scale.masked_fill(scale_mask.unsqueeze(-1), 0.0)

            dec_out = self.predict_layers[i](x_scale.permute(0, 2, 1)).permute(0, 2, 1)
            if query_condition is not None:
                dec_out = dec_out + self.condition_strength * query_condition
            dec_out_list.append(self.projection(dec_out))

        if not dec_out_list:
            raise RuntimeError("TMStyleDecoderHead 未收到有效输入。")
        if len(dec_out_list) == 1:
            prediction = dec_out_list[0]
        else:
            prediction = torch.stack(dec_out_list, dim=-1).sum(-1)
        if self.denorm_layer is not None:
            prediction = self.denorm_layer(prediction, "denorm")
        return prediction


class DualTowerModel(nn.Module):
    """Dual-Tower V2：保留旧路径，同时为 R8/R9/R10 提供修正实现。"""

    def __init__(self, cfg: DualTowerConfig):
        super().__init__()
        self.cfg = cfg

        self.device_embedding = SharedDeviceEmbedding(
            num_sensors=cfg.num_sensors,
            d_model=cfg.d_model,
        )
        self.time_encoder = TimeFeatureEncoder(
            TimeFeatureConfig(
                d_model=cfg.d_model,
                rff_dim=cfg.rff_dim,
                rff_scale=cfg.rff_scale,
                mlp_hidden_dim=max(cfg.d_model, cfg.query_mlp_hidden),
            )
        )

        self.context_tower = ContextTower(cfg, self.device_embedding, self.time_encoder)
        self.query_backbone = _resolve_query_backbone(getattr(cfg, "query_backbone", "mlp"))
        if self.query_backbone == "timemixer":
            self.query_tower = QueryTimeMixerTower(cfg, self.device_embedding, self.time_encoder)
        else:
            self.query_tower = QueryTower(cfg, self.device_embedding, self.time_encoder)
        self.prediction_mode = _resolve_prediction_mode(cfg.prediction_mode)
        self.context_head_input = _resolve_context_head_input(cfg.context_head_input)
        self.tm_decoder_input = _resolve_tm_decoder_input(getattr(cfg, "tm_decoder_input", "context_hidden"))
        self.use_role_embedding = bool(cfg.use_role_embedding)
        self.interaction_mode = _resolve_interaction_mode(cfg.interaction_mode)
        self.head_mode = _resolve_head_mode(cfg.head_mode)

        if self.use_role_embedding:
            self.context_role_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            self.query_role_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        else:
            self.context_role_emb = None
            self.query_role_emb = None

        if self.interaction_mode == "cross_attention":
            self.interaction_layer = CrossAttentionInteraction(
                d_model=cfg.d_model,
                num_heads=cfg.attention_heads,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )
        elif self.interaction_mode == "context_broadcast":
            self.interaction_layer = ContextBroadcastInteraction(
                d_model=cfg.d_model,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )
        else:
            self.interaction_layer = DotProductInteraction(
                d_model=cfg.d_model,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )

        tm_decoder_denorm_layer = None
        if bool(getattr(cfg, "tm_decoder_denorm", False)) and cfg.context_backbone == "timemixer_full":
            tm_decoder_denorm_layer = self.context_tower.timemixer_backbone.timemixer.normalize_layers[0]

        if self.prediction_mode == "context_head":
            self.context_hidden_head = ContextHiddenPredictionHead(
                seq_len=cfg.context_max_len,
                d_model=cfg.d_model,
                pred_len=cfg.pred_len,
            )
            self.context_vector_head = ContextVectorPredictionHead(
                d_model=cfg.d_model,
                pred_len=cfg.pred_len,
            )
            self.tm_decoder_head = None
        elif self.prediction_mode == "tm_decoder_head":
            self.tm_decoder_head = TMStyleDecoderHead(
                seq_len=cfg.context_max_len,
                d_model=cfg.d_model,
                pred_len=cfg.pred_len,
                down_sampling_layers=cfg.down_sampling_layers,
                down_sampling_window=cfg.down_sampling_window,
                use_multiscale=(self.tm_decoder_input == "multiscale"),
                use_query_conditioning=bool(cfg.use_query_conditioning),
                condition_strength=getattr(cfg, "tm_condition_strength", 0.1),
                denorm_layer=tm_decoder_denorm_layer,
            )
            self.context_hidden_head = None
            self.context_vector_head = None
        else:
            self.context_hidden_head = None
            self.context_vector_head = None
            self.tm_decoder_head = None

        if self.head_mode == "linear":
            self.pred_head = nn.Linear(cfg.d_model, 1)
        else:
            self.pred_head = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.query_mlp_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.query_mlp_hidden, 1),
            )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.freeze_context:
            self.context_tower.eval()
        return self

    def forward(self, batch: dict) -> dict:
        anchor_time = batch.get("anchor_time")
        if anchor_time is None:
            anchor_time = _infer_anchor_time(
                batch["context_time"],
                batch.get("context_mask"),
            )

        if self.cfg.freeze_context:
            with torch.no_grad():
                context_outputs = self.context_tower(
                    batch["context_sensor"],
                    batch["context_value"],
                    batch["context_time"],
                    anchor_time=anchor_time,
                    key_padding_mask=batch.get("context_mask"),
                )
        else:
            context_outputs = self.context_tower(
                batch["context_sensor"],
                batch["context_value"],
                batch["context_time"],
                anchor_time=anchor_time,
                key_padding_mask=batch.get("context_mask"),
            )
        context_hidden = context_outputs["context_hidden"]
        context_vec = context_outputs["context_vec"]
        context_mask = context_outputs.get("context_mask")
        multi_scale_context_hidden = context_outputs.get("multi_scale_context_hidden")
        multi_scale_context_mask = context_outputs.get("multi_scale_context_mask")
        query_mask = batch.get("query_mask")

        if self.prediction_mode == "timemixer_direct":
            prediction = context_outputs.get("timemixer_predicted_steps")
            if prediction is None:
                raise RuntimeError("当前 context_backbone 未提供 timemixer_predicted_steps。")
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                "prediction": prediction,
                "context_vec": context_vec,
                "context_hidden": context_hidden,
                "query_vec": None,
                "interaction": None,
                "timemixer_predicted_steps": prediction,
                "multi_scale_context_hidden": multi_scale_context_hidden,
            }

        if self.prediction_mode == "context_head":
            if self.context_hidden_head is None or self.context_vector_head is None:
                raise RuntimeError("context_head 模式缺少对应的 prediction head。")
            if self.context_head_input == "context_vec":
                prediction = self.context_vector_head(context_vec)
            else:
                prediction = self.context_hidden_head(context_hidden, context_mask)
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                "prediction": prediction,
                "context_vec": context_vec,
                "context_hidden": context_hidden,
                "query_vec": None,
                "interaction": None,
                "multi_scale_context_hidden": multi_scale_context_hidden,
            }

        if self.prediction_mode == "tm_decoder_head":
            if self.tm_decoder_head is None:
                raise RuntimeError("tm_decoder_head 模式缺少对应的 decoder head。")

            query_vec = None
            if getattr(self.cfg, "use_query_conditioning", False):
                if "query_sensor" not in batch or "query_time" not in batch:
                    raise KeyError("R10 需要 query_sensor/query_time 作为 conditioning 输入。")
                query_vec = self.query_tower(
                    batch["query_sensor"],
                    batch["query_time"],
                    anchor_time=anchor_time,
                    query_padding_mask=query_mask,
                    role_emb=self.query_role_emb if self.use_role_embedding else None,
                )

            prediction = self.tm_decoder_head(
                context_hidden=context_hidden,
                context_mask=context_mask,
                multi_scale_context_hidden=multi_scale_context_hidden,
                multi_scale_context_mask=multi_scale_context_mask,
                query_vec=query_vec,
                query_mask=query_mask,
            )
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                "prediction": prediction,
                "context_vec": context_vec,
                "context_hidden": context_hidden,
                "query_vec": query_vec,
                "interaction": None,
                "multi_scale_context_hidden": multi_scale_context_hidden,
            }

        if "query_sensor" not in batch:
            raise KeyError("batch 缺少 query_sensor，当前模型要求显式提供每个 query 对应的设备 ID。")

        query_vec = self.query_tower(
            batch["query_sensor"],
            batch["query_time"],
            anchor_time=anchor_time,
            query_padding_mask=query_mask,
            role_emb=self.query_role_emb,
        )

        if self.context_role_emb is not None:
            context_hidden = context_hidden + self.context_role_emb
        if context_mask is not None:
            context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)

        if self.interaction_mode == "cross_attention":
            interaction = self.interaction_layer(
                query_vec,
                context_hidden,
                context_mask=context_mask,
                query_padding_mask=query_mask,
            )
        elif self.interaction_mode == "context_broadcast":
            interaction = self.interaction_layer(
                query_vec,
                context_vec,
                query_padding_mask=query_mask,
            )
        else:
            interaction = self.interaction_layer(
                query_vec,
                context_hidden,
                context_mask=context_mask,
                query_padding_mask=query_mask,
            )
        prediction = self.pred_head(interaction)

        if query_mask is not None:
            prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)

        return {
            "prediction": prediction,
            "context_vec": context_vec,
            "context_hidden": context_hidden,
            "query_vec": query_vec,
            "interaction": interaction,
            "multi_scale_context_hidden": multi_scale_context_hidden,
        }

    def get_embedding(self, sensor_idx: torch.Tensor) -> torch.Tensor:
        return self.device_embedding(sensor_idx)
