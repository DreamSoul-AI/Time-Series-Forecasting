"""
Dual-Tower Model: Context Tower (History Encoder) + Query Tower (Spatiotemporal Locator)
使用共享时间编码器 + Cross-Attention 进行 context/query 交互
"""

import sys
import importlib
import importlib.util
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .time_features import TimeFeatureConfig, TimeFeatureEncoder


@dataclass
class DualTowerConfig:
    num_sensors: int = 16      # 设备数量
    d_model: int = 64          # 嵌入维度
    pred_len: int = 96         # 预测步长
    dropout: float = 0.15
    attention_heads: int = 4
    # TimeMixer PDM 参数
    context_layers: int = 2     # PDM 层数
    context_max_len: int = 256  # 历史序列最大长度
    down_sampling_window: int = 2  # 下采样窗口
    down_sampling_layers: int = 3   # 下采样层数
    moving_avg: int = 25       # 移动平均核大小
    channel_independence: bool = True  # 通道独立
    # 新增：序列级别混合参数
    enable_seq_mixing: bool = False  # 是否启用序列混合
    seq_mixing_layers: int = 3  # 序列混合层数
    # RFF 参数
    rff_dim: int = 16          # RFF 输出维度
    rff_scale: float = 0.01    # RFF 频率尺度
    # Query MLP 参数
    query_mlp_layers: int = 2  # MLP 层数
    query_mlp_hidden: int = 64  # MLP 隐藏层维度
    context_backbone: str = 'legacy'  # legacy | timemixer_full(src/model/timemixer.py) | tfmixer
    timemixer_pred_len: int = 0  # 0 表示沿用 context_max_len，仅在 timemixer_full 下生效
    tfmixer_num_freqs: int = 32
    tfmixer_npatch: int = 24
    tfmixer_num_queries: int = 8
    tfmixer_layers: int = 2
    tfmixer_time_scale_sec: float = 21600.0
    tfmixer_ff_mult: int = 2
    mtan_num_ref_points: int = 32
    mtan_time_scale_sec: float = 21600.0
    mtan_layers: int = 2
    mtan_ff_mult: int = 2
    use_role_embedding: bool = True
    query_tower_mode: str = 'auto'  # auto | mlp | identity
    query_backbone: str = 'mlp'  # mlp | timemixer
    query_input_mode: str = 'explicit_future'  # explicit_future | horizon_sensor | horizon_only
    interaction_mode: str = 'cross_attention'  # cross_attention | context_broadcast
    prediction_mode: str = 'interaction_head'  # interaction_head | timemixer_direct | context_head
    context_head_input: str = 'context_hidden'  # context_hidden | context_vec
    head_mode: str = 'linear'  # linear | mlp
    context_pretrained_ckpt: str = ''
    freeze_context: bool = False
    tm_decoder_denorm: bool = False
    timemixer_decoder_scales: tuple[int, ...] | list[int] | None = None
    timemixer_decoder_projection_order: str | None = None
    dual_tower_output_denorm: str | bool = False
    query_decoder_mode: str = 'bias'  # bias | scale_bias | temporal_weights | free_temporal_weights | query_temporal_weights_only | content_aware_temporal_weights | cross_attention_temporal | f0_attention_residual | base_attention_residual | f0_aux_attention_gated | f0_select_then_aggregate | select_then_aggregate_with_base | f0_aux_select_gated | f0_select_modulate | f0_slot_context_hypernetwork | semantic_slot_hypernetwork | room_masked_semantic_slot_hypernetwork | metadata_attention_hypernetwork
    query_decoder_delta_scale: float = 1.0
    metadata_attn_use_value: bool = False
    metadata_attn_concat_query: bool = False
    metadata_attn_direct_score: bool = False
    ca_select_init_bias: float = 0.0  # additive bias added to sel scores before sigmoid (only for select_then_aggregate modes); +2 → sel≈0.88, -2 → sel≈0.12
    ca_select_modulation_alpha: float = 0.1  # initial alpha for centered selection modulation: delta * (1 + alpha * (sel - mean(sel)))
    slot_num: int = 16
    slot_self_attention: bool = True
    slot_query_condition: bool = True
    slot_short_window_sec: float = 3600.0
    slot_mid_window_sec: float = 21600.0
    slot_gate_init_bias: float = -2.0
    semantic_slot_sensor_groups: Optional[list[list[int]]] = None
    semantic_slot_time_bins_sec: Optional[list[float]] = None
    device: str = 'cpu'


_SRC_TIMEMIXER_CLASS = None


def _load_src_timemixer_class():
    """加载 src/model/timemixer.py 中的 TimeMixer 类。"""
    global _SRC_TIMEMIXER_CLASS
    if _SRC_TIMEMIXER_CLASS is not None:
        return _SRC_TIMEMIXER_CLASS

    project_root = Path(__file__).resolve().parents[3]
    src_dir = project_root / 'src'
    timemixer_path = src_dir / 'model' / 'timemixer.py'
    if not timemixer_path.exists():
        raise FileNotFoundError(f"TimeMixer backbone not found: {timemixer_path}")

    # 让 `from config import ...` 与 `import model` 在 src/ 下可解析
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    # 直接按文件加载，避免触发 src/model/__init__.py 的重量级依赖链。
    pkg_name = '_dtm_src_model'
    if pkg_name not in sys.modules:
        shim_pkg = types.ModuleType(pkg_name)
        shim_pkg.__path__ = []  # 标记为包
        sys.modules[pkg_name] = shim_pkg

    model_shim_name = f'{pkg_name}.model'
    if model_shim_name not in sys.modules:
        model_shim = types.ModuleType(model_shim_name)

        def init_param(m):
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                if m.weight is not None:
                    m.weight.data.fill_(1)
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    m.bias.data.zero_()
            return m

        model_shim.init_param = init_param
        sys.modules[model_shim_name] = model_shim

    spec = importlib.util.spec_from_file_location(f'{pkg_name}.timemixer', timemixer_path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Failed to load TimeMixer module from {timemixer_path}')
    module = importlib.util.module_from_spec(spec)
    module.__package__ = pkg_name
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _SRC_TIMEMIXER_CLASS = module.TimeMixer
    return _SRC_TIMEMIXER_CLASS


def _infer_anchor_time(timestamps: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    timestamps = timestamps.float()
    if key_padding_mask is not None:
        valid = ~key_padding_mask.bool()
        masked_ts = timestamps.masked_fill(~valid, float("-inf"))
        anchor_time = masked_ts.max(dim=1).values
        return torch.where(torch.isfinite(anchor_time), anchor_time, torch.zeros_like(anchor_time))
    return timestamps.max(dim=1).values


def _resolve_attention_heads(d_model: int, requested_heads: int) -> int:
    heads = max(1, min(requested_heads, d_model))
    while heads > 1 and d_model % heads != 0:
        heads -= 1
    return heads


def _override_module_dropout(module: nn.Module, dropout: float) -> None:
    """递归覆盖子模块中的 Dropout 概率，便于与外部配置对齐。"""
    for submodule in module.modules():
        if isinstance(submodule, nn.Dropout):
            submodule.p = dropout


def _resolve_query_tower_mode(mode: str, query_mlp_layers: int) -> str:
    resolved = str(mode or 'auto').lower()
    if resolved == 'auto':
        resolved = 'identity' if query_mlp_layers <= 0 else 'mlp'
    if resolved not in {'mlp', 'identity'}:
        raise ValueError(f'Unsupported query_tower_mode: {mode}')
    return resolved


def _resolve_query_input_mode(mode: str) -> str:
    resolved = str(mode or 'explicit_future').lower()
    if resolved not in {
        'explicit_future',
        'explicit_time_only',
        'explicit_future_horizon',
        'horizon_sensor',
        'horizon_only',
    }:
        raise ValueError(f'Unsupported query_input_mode: {mode}')
    return resolved


def _resolve_interaction_mode(mode: str) -> str:
    resolved = str(mode or 'cross_attention').lower()
    if resolved not in {'cross_attention', 'context_broadcast', 'dot_product'}:
        raise ValueError(f'Unsupported interaction_mode: {mode}')
    return resolved


def _resolve_head_mode(mode: str) -> str:
    resolved = str(mode or 'linear').lower()
    if resolved not in {'linear', 'mlp', 'per_device'}:
        raise ValueError(f'Unsupported head_mode: {mode}')
    return resolved


def _resolve_prediction_mode(mode: str) -> str:
    resolved = str(mode or 'interaction_head').lower()
    if resolved not in {'interaction_head', 'timemixer_direct', 'mtan_direct', 'context_head', 'query_decoder'}:
        raise ValueError(f'Unsupported prediction_mode: {mode}')
    return resolved


def _resolve_context_head_input(mode: str) -> str:
    resolved = str(mode or 'context_hidden').lower()
    if resolved not in {'context_hidden', 'context_vec'}:
        raise ValueError(f'Unsupported context_head_input: {mode}')
    return resolved


def _resolve_timemixer_pred_len(cfg: DualTowerConfig) -> int:
    if cfg.timemixer_pred_len and cfg.timemixer_pred_len > 0:
        return cfg.timemixer_pred_len
    return cfg.context_max_len


def _load_context_state_dict(module: nn.Module, checkpoint_path: str) -> None:
    """从完整模型或 context 子模块 checkpoint 中尽量匹配加载 context tower 权重。"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('model_state_dict', checkpoint) if isinstance(checkpoint, dict) else checkpoint
    if not isinstance(state_dict, dict):
        raise TypeError(f'Unsupported checkpoint format: {checkpoint_path}')

    candidates = []
    candidates.append(state_dict)
    candidates.append({
        key.removeprefix('context_tower.'): value
        for key, value in state_dict.items()
        if key.startswith('context_tower.')
    })
    candidates.append({
        f'timemixer_backbone.{key.removeprefix("context_tower.timemixer_backbone.")}': value
        for key, value in state_dict.items()
        if key.startswith('context_tower.timemixer_backbone.')
    })
    candidates.append({
        f'timemixer_backbone.timemixer.{key.removeprefix("timemixer.")}': value
        for key, value in state_dict.items()
        if key.startswith('timemixer.')
    })
    candidates.append({
        f'timemixer_backbone.timemixer.{key}': value
        for key, value in state_dict.items()
    })

    best = {}
    own_state = module.state_dict()
    for candidate in candidates:
        matched = {
            key: value
            for key, value in candidate.items()
            if key in own_state and own_state[key].shape == value.shape
        }
        if len(matched) > len(best):
            best = matched

    if not best:
        raise RuntimeError(f'No compatible context weights found in {checkpoint_path}')
    missing, unexpected = module.load_state_dict(best, strict=False)
    print(
        f'Loaded {len(best)} context tensors from {checkpoint_path} '
        f'(missing={len(missing)}, unexpected={len(unexpected)})'
    )


def _freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad_(False)
    module.eval()


class SharedDeviceEmbedding(nn.Module):
    """共享设备嵌入 - 在两个 Tower 之间共享权重"""
    def __init__(self, num_sensors: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(num_sensors, d_model)

    def forward(self, sensor_idx: torch.Tensor) -> torch.Tensor:
        """sensor_idx: [B, N]"""
        return self.embedding(sensor_idx)


class ValueProjection(nn.Module):
    """值投影层 - 将传感器值投影到 d_model 维度"""
    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class ResidualFeedForwardBlock(nn.Module):
    """轻量级 token FFN block，供 query tower 与 attention 后处理复用。"""
    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class SeriesDecomposition(nn.Module):
    """序列分解 - 分离季节性和趋势"""
    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = nn.AvgPool1d(kernel_size, stride=1, padding=kernel_size//2)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        x: [B, D, L]
        return: (season, trend)
        """
        # moving_avg 期望 [B, C, L] 格式
        # x 已经是 [B, D, L]，直接应用池化
        trend = self.moving_avg(x)
        season = x - trend
        return season, trend


class MultiScaleSeasonMixing(nn.Module):
    """多尺度季节性混合 (Bottom-up)"""
    def __init__(self, d_model: int, num_scales: int):
        super().__init__()
        self.d_model = d_model
        self.num_scales = num_scales
        # 每个尺度一个轻量级混合器
        self.mixers = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_scales)
        ])

    def forward(self, multi_scale_features: list) -> torch.Tensor:
        """
        multi_scale_features: 不同尺度的特征列表，从细到粗
        """
        # Bottom-up: 从最细粒度开始，逐步融合
        output = multi_scale_features[0]
        for i, feat in enumerate(multi_scale_features[1:], 1):
            # 上采样到当前尺度
            feat_upsampled = F.interpolate(
                feat.unsqueeze(1),
                size=output.size(-1),
                mode='linear',
                align_corners=False
            ).squeeze(1)
            # 混合
            output = self.mixers[i](feat_upsampled) + output
        return output


class SeqScaleMixing(nn.Module):
    """序列级别多尺度混合 (参考 TimeMixer MultiScale Mixing)
    
    在序列长度维度上进行多尺度混合：
    - Down-sampling: L -> L/2 -> L/4
    - Up-sampling: L/4 -> L/2 -> L
    """
    def __init__(self, seq_len: int, hidden_size: int, num_layers: int, down_sampling_window: int = 2):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.down_sampling_window = down_sampling_window
        
        # 下采样层
        self.down_layers = nn.ModuleList([
            nn.Linear(
                seq_len // (down_sampling_window ** i),
                seq_len // (down_sampling_window ** (i + 1))
            )
            for i in range(num_layers)
        ])
        
        # 上采样层
        self.up_layers = nn.ModuleList([
            nn.Linear(
                seq_len // (down_sampling_window ** (i + 1)),
                seq_len // (down_sampling_window ** i)
            )
            for i in range(num_layers)
        ])
        
        # 激活函数
        self.gelu = nn.GELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, L, D] 输入序列
        Returns:
            [B, L, D] 混合后的序列
        """
        B, L, D = x.shape
        
        # 下采样路径
        down_samples = []
        current = x
        for i in range(self.num_layers):
            # 变换: [B, L, D] -> [B, D, L] -> [B, D, L_down] -> [B, L_down, D]
            current_T = current.permute(0, 2, 1)
            down = self.gelu(self.down_layers[i](current_T))
            down = down.permute(0, 2, 1)
            down_samples.append(down)
            current = down
        
        # 上采样路径
        for i in range(self.num_layers - 1, -1, -1):
            # 上采样到原始长度
            current_T = current.permute(0, 2, 1)
            up = self.gelu(self.up_layers[i](current_T))
            up = up.permute(0, 2, 1)
            
            if i == 0:
                # 最后一层上采样后与原始输入残差连接
                current = up + x
            else:
                # 与对应层的下采样结果残差连接
                current = up + down_samples[i - 1]
        
        return current


class MultiScaleTrendMixing(nn.Module):
    """多尺度趋势混合 (Top-down)"""
    def __init__(self, d_model: int, num_scales: int):
        super().__init__()
        self.d_model = d_model
        self.num_scales = num_scales
        self.mixers = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(num_scales)
        ])

    def forward(self, multi_scale_features: list) -> torch.Tensor:
        """
        multi_scale_features: 不同尺度的特征列表，从细到粗
        """
        # Top-down: 从最粗粒度开始，逐步下采样
        output = multi_scale_features[-1]
        for i in range(len(multi_scale_features) - 2, -1, -1):
            # 下采样到当前尺度
            feat_downsampled = F.adaptive_avg_pool1d(
                output.unsqueeze(1),
                multi_scale_features[i].size(-1)
            ).squeeze(1)
            # 混合
            output = self.mixers[i](feat_downsampled) + multi_scale_features[i]
        return output


class PastDecomposableMixingBlock(nn.Module):
    """PDM 块 - TimeMixer 的核心组件"""
    def __init__(self, d_model: int, moving_avg: int = 25, channel_independence: bool = True):
        super().__init__()
        self.d_model = d_model
        self.channel_independence = channel_independence

        self.decomposition = SeriesDecomposition(moving_avg)

        # 季节性混合 (多尺度)
        self.season_mixing = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(3)  # 3个尺度
        ])

        # 趋势混合 (多尺度)
        self.trend_mixing = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(3)
        ])

        # 门控机制
        self.gate_season = nn.Linear(d_model, d_model)
        self.gate_trend = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, D]
        """
        B, L, D = x.shape

        # 1. 序列分解
        # x: [B, L, D] -> [B, D, L]
        x_t = x.permute(0, 2, 1)
        season_init, trend_init = self.decomposition(x_t)
        season_init = season_init.permute(0, 2, 1)  # [B, L, D]
        trend_init = trend_init.permute(0, 2, 1)

        # 2. 多尺度特征提取 (通过下采样)
        # 原始序列 -> 2倍下采样 -> 4倍下采样
        scales = []
        x_curr = x
        for i in range(3):  # 3个尺度
            if i > 0:
                # 下采样: [B, L, D] -> [B, L//2^i, D]
                x_curr = F.avg_pool1d(
                    x_curr.permute(0, 2, 1),
                    kernel_size=2,
                    stride=2
                ).permute(0, 2, 1)
            scales.append(x_curr)

        # 3. 季节性混合 (Bottom-up)
        season_mixed = self.season_mixing[0](scales[0])
        for i in range(1, 3):
            if i < len(scales):
                # 使用插值来对齐不同尺度的特征
                feat = F.interpolate(
                    scales[i].permute(0, 2, 1),  # [B, D, L]
                    size=season_mixed.size(1),
                    mode='linear',
                    align_corners=False
                ).permute(0, 2, 1)  # [B, L, D]
                season_mixed = self.season_mixing[i](feat) + season_mixed

        # 4. 趋势混合 (Top-down)
        trend_mixed = self.trend_mixing[2](scales[-1])
        for i in range(2, -1, -1):
            if i < len(scales):
                if i < len(scales) - 1:
                    # 使用插值而不是 adaptive_avg_pool1d，避免维度问题
                    feat = F.interpolate(
                        trend_mixed.permute(0, 2, 1),  # [B, D, L]
                        size=scales[i].size(1),
                        mode='linear',
                        align_corners=False
                    ).permute(0, 2, 1)  # [B, L, D]
                else:
                    feat = trend_mixed
                trend_mixed = self.trend_mixing[i](feat) + scales[i]

        # 5. 门控融合
        season_gate = torch.sigmoid(self.gate_season(season_mixed))
        trend_gate = torch.sigmoid(self.gate_trend(trend_mixed))

        if self.channel_independence:
            # 季节性和趋势分别与原始输入相加
            season_out = x + season_gate * season_mixed
            trend_out = x + trend_gate * trend_mixed
            return season_out + trend_out
        else:
            # 季节性和趋势混合
            mixed = season_gate * season_mixed + trend_gate * trend_mixed
            return x + mixed


class TimeMixerContextBackbone(nn.Module):
    """直接使用 TimeMixer 完整模型作为 context 编码 backbone。"""

    def __init__(self, cfg: DualTowerConfig, time_encoder: TimeFeatureEncoder):
        super().__init__()
        self.cfg = cfg
        self.time_encoder = time_encoder
        TimeMixerModel = _load_src_timemixer_class()
        # src/model/timemixer.py 接口:
        # TimeMixer(data_shape, hidden_size, target_size, seq_len, pred_len)
        data_shape = (cfg.context_max_len, 1)  # 仅保留 value 序列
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

    def _build_timemixer_inputs(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 组装 src/model/timemixer.py 需要的输入:
        # data: [B, L, 1] = value
        # sensor_ids: [B, L]，保留 token 级 device identity
        value_feat = values.float()

        if key_padding_mask is not None:
            valid = (~key_padding_mask.bool()).unsqueeze(-1).float()
            value_feat = value_feat * valid
        sensor_ids = sensor_idx.long().clamp(min=0, max=127)
        x_enc = value_feat  # [B, L, 1]
        return x_enc, sensor_ids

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

        timemixer_input = {
            'data': x_enc,
            'sensor_ids': sensor_ids,
            'sensor_mask': key_padding_mask,
            'time_emb': time_emb,
            'time_mask': key_padding_mask,
        }
        if self.cfg.timemixer_decoder_scales is not None:
            timemixer_input['decoder_scale_indices'] = self.cfg.timemixer_decoder_scales
        if self.cfg.timemixer_decoder_projection_order is not None:
            timemixer_input['decoder_projection_order'] = self.cfg.timemixer_decoder_projection_order
        outputs = self.timemixer(timemixer_input)
        context_hidden = outputs['context_hidden']  # [B, L, D]

        if key_padding_mask is not None:
            valid = (~key_padding_mask.bool()).unsqueeze(-1).float()
            context_hidden = context_hidden * valid
            context_vec = context_hidden.sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            context_vec = context_hidden.mean(dim=1)  # [B, D]

        return {
            'context_hidden': context_hidden,
            'context_vec': context_vec,
            'context_mask': key_padding_mask,
            'timemixer_predicted_steps': outputs.get('predicted_steps'),
        }

    def denormalize_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        """Apply the TimeMixer window denorm from the most recent forward pass."""
        return self.timemixer.normalize_layers[0](prediction, 'denorm')

    def scale0_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project scale-0 hidden states to a one-dimensional prediction."""
        return self.timemixer.projection_layer(hidden)

    def scale0_temporal_weight(self) -> torch.Tensor:
        return self.timemixer.predict_layers[0].weight

    def scale0_temporal_bias(self) -> Optional[torch.Tensor]:
        return self.timemixer.predict_layers[0].bias




class TFMixerContextBackbone(nn.Module):
    """TFMixer-style irregular context backbone with the existing query decoder API.

    This adapter keeps the current event-token data pipeline intact while replacing
    TimeMixer's context encoder with a time-frequency mixer: a learnable NUDFT-style
    global branch plus query-based patch mixing over irregular context tokens.
    """

    def __init__(
        self,
        cfg: DualTowerConfig,
        time_encoder: TimeFeatureEncoder,
        device_embedding: SharedDeviceEmbedding,
    ):
        super().__init__()
        self.cfg = cfg
        self.time_encoder = time_encoder
        self.device_embedding = device_embedding
        self.value_proj = ValueProjection(1, cfg.d_model)

        self.num_freqs = max(1, int(cfg.tfmixer_num_freqs))
        self.npatch = max(1, int(cfg.tfmixer_npatch))
        self.num_queries = max(1, int(cfg.tfmixer_num_queries))
        self.time_scale_sec = max(float(cfg.tfmixer_time_scale_sec), 1.0)
        heads = _resolve_attention_heads(cfg.d_model, cfg.attention_heads)
        ff_mult = max(1, int(cfg.tfmixer_ff_mult))

        self.freqs = nn.Parameter(torch.linspace(1.0, float(self.num_freqs), self.num_freqs))
        self.spectrum_encoder = nn.Sequential(
            nn.LayerNorm(self.num_freqs * 2),
            nn.Linear(self.num_freqs * 2, self.num_freqs * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(self.num_freqs * 2, self.num_freqs * 2),
        )
        self.freq_mlp = nn.Sequential(
            nn.Linear(self.num_freqs * 2, cfg.d_model * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )

        self.query_patches = nn.Parameter(torch.randn(1, self.num_queries, cfg.d_model) * 0.02)
        self.patch_pos = nn.Parameter(torch.randn(1, self.npatch, cfg.d_model) * 0.02)
        self.patch_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.patch_mixers = nn.ModuleList()
        self.patch_norms = nn.ModuleList()
        for _ in range(max(1, int(cfg.tfmixer_layers))):
            self.patch_mixers.append(
                nn.Sequential(
                    nn.Linear(cfg.d_model, cfg.d_model * ff_mult),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.d_model * ff_mult, cfg.d_model),
                    nn.Dropout(cfg.dropout),
                )
            )
            self.patch_norms.append(nn.LayerNorm(cfg.d_model))

        self.summary_mlp = nn.Sequential(
            nn.LayerNorm(cfg.d_model * self.num_queries),
            nn.Linear(cfg.d_model * self.num_queries, cfg.d_model * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
        )
        self.global_fuse = nn.Sequential(
            nn.LayerNorm(cfg.d_model * 2),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.fusion_gate = nn.Linear(cfg.d_model * 2, cfg.d_model)
        self.output_norm = nn.LayerNorm(cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

        self.projection_layer = nn.Linear(cfg.d_model, 1)
        self.temporal_weight = nn.Linear(cfg.context_max_len, cfg.pred_len)

    def _direct_prediction(self, context_hidden: torch.Tensor) -> torch.Tensor:
        hidden = context_hidden.transpose(1, 2)
        expected_len = self.temporal_weight.in_features
        if hidden.size(-1) < expected_len:
            hidden = F.pad(hidden, (0, expected_len - hidden.size(-1)), value=0.0)
        elif hidden.size(-1) > expected_len:
            hidden = hidden[..., -expected_len:]
        pred_hidden = self.temporal_weight(hidden).transpose(1, 2)
        return self.projection_layer(pred_hidden)

    def _relative_time(
        self,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if anchor_time is None:
            anchor_time = _infer_anchor_time(timestamps, key_padding_mask)
        rel = (timestamps.float() - anchor_time.float().view(-1, 1)) / self.time_scale_sec
        return rel.clamp(min=-16.0, max=1.0)

    def _frequency_summary(
        self,
        values: torch.Tensor,
        rel_time: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        x = values.float().squeeze(-1)
        args = 6.283185307179586 * rel_time.unsqueeze(-1) * self.freqs.view(1, 1, -1)
        valid_f = valid.float().unsqueeze(-1)
        x = x.unsqueeze(-1) * valid_f
        denom = valid_f.sum(dim=1).clamp_min(1.0)
        real = (x * torch.cos(args)).sum(dim=1) / denom
        imag = (x * -torch.sin(args)).sum(dim=1) / denom
        spectrum = torch.cat([real, imag], dim=-1)
        spectrum = self.spectrum_encoder(spectrum)
        return self.freq_mlp(spectrum)

    def _patch_summary(self, hidden: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, D = hidden.shape
        patch_count = min(self.npatch, max(1, L))
        patch_len = (L + patch_count - 1) // patch_count
        padded_len = patch_count * patch_len
        pad_len = padded_len - L
        if pad_len > 0:
            hidden = F.pad(hidden, (0, 0, 0, pad_len), value=0.0)
            valid = F.pad(valid.float(), (0, pad_len), value=0.0).bool()
        patch_hidden = hidden.view(B, patch_count, patch_len, D)
        patch_valid = valid.view(B, patch_count, patch_len)
        denom = patch_valid.float().sum(dim=2, keepdim=True).clamp_min(1.0)
        patch_repr = (patch_hidden * patch_valid.unsqueeze(-1).float()).sum(dim=2) / denom
        patch_mask = patch_valid.sum(dim=2) == 0
        if patch_mask.any():
            all_masked = patch_mask.all(dim=1)
            if all_masked.any():
                patch_mask = patch_mask.clone()
                patch_mask[all_masked, 0] = False
        patch_repr = patch_repr + self.patch_pos[:, :patch_count, :]
        return patch_repr, patch_mask

    def forward(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        if key_padding_mask is None:
            invalid = torch.zeros(sensor_idx.shape, dtype=torch.bool, device=sensor_idx.device)
        else:
            invalid = key_padding_mask.bool()
        valid = ~invalid

        rel_time = self._relative_time(timestamps, anchor_time, invalid)
        token_hidden = (
            self.device_embedding(sensor_idx.long())
            + self.value_proj(values.float())
            + self.time_encoder(timestamps, anchor_time=anchor_time, key_padding_mask=invalid)
        )
        token_hidden = token_hidden.masked_fill(invalid.unsqueeze(-1), 0.0)

        freq_summary = self._frequency_summary(values, rel_time, valid)
        patch_repr, patch_mask = self._patch_summary(token_hidden, valid)
        query = self.query_patches.expand(sensor_idx.size(0), -1, -1)
        patch_tokens, _ = self.patch_attn(
            query=query,
            key=patch_repr,
            value=patch_repr,
            key_padding_mask=patch_mask,
            need_weights=False,
        )
        for mixer, norm in zip(self.patch_mixers, self.patch_norms):
            patch_tokens = norm(patch_tokens + mixer(patch_tokens))
        local_summary = self.summary_mlp(patch_tokens.reshape(sensor_idx.size(0), -1))
        global_summary = self.global_fuse(torch.cat([local_summary, freq_summary], dim=-1))

        global_tokens = global_summary.unsqueeze(1).expand_as(token_hidden)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([token_hidden, global_tokens], dim=-1)))
        context_hidden = self.output_norm(token_hidden + gate * self.dropout(global_tokens))
        context_hidden = context_hidden.masked_fill(invalid.unsqueeze(-1), 0.0)

        denom = valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        context_vec = context_hidden.sum(dim=1) / denom
        return {
            'context_hidden': context_hidden,
            'context_vec': context_vec,
            'context_mask': invalid,
            'timemixer_predicted_steps': self._direct_prediction(context_hidden),
        }

    def denormalize_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        return prediction

    def scale0_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.projection_layer(hidden)

    def scale0_temporal_weight(self) -> torch.Tensor:
        return self.temporal_weight.weight

    def scale0_temporal_bias(self) -> Optional[torch.Tensor]:
        return self.temporal_weight.bias



class MTANContextBackbone(nn.Module):
    """mTAN-style encoder/decoder for irregular query-time forecasting.

    The encoder maps irregular observed events to learned reference-time states.
    The direct decoder attends from each requested future query time to those states,
    so predictions are aligned to `batch["query_time"]` instead of fixed slots.
    """

    def __init__(
        self,
        cfg: DualTowerConfig,
        time_encoder: TimeFeatureEncoder,
        device_embedding: SharedDeviceEmbedding,
    ):
        super().__init__()
        self.cfg = cfg
        self.time_encoder = time_encoder
        self.device_embedding = device_embedding
        self.value_proj = ValueProjection(1, cfg.d_model)
        self.num_ref_points = max(1, int(cfg.mtan_num_ref_points))
        self.time_scale_sec = max(float(cfg.mtan_time_scale_sec), 1.0)
        heads = _resolve_attention_heads(cfg.d_model, cfg.attention_heads)
        ff_dim = cfg.d_model * max(1, int(cfg.mtan_ff_mult))

        ref_init = torch.linspace(0.0, 1.0, self.num_ref_points).view(1, self.num_ref_points)
        self.ref_points = nn.Parameter(ref_init)
        self.ref_token = nn.Parameter(torch.randn(1, self.num_ref_points, cfg.d_model) * 0.02)
        self.input_norm = nn.LayerNorm(cfg.d_model)
        self.obs_to_ref_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.ref_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=heads,
                dim_feedforward=ff_dim,
                dropout=cfg.dropout,
                activation='gelu',
                batch_first=True,
                norm_first=True,
            )
            for _ in range(max(1, int(cfg.mtan_layers)))
        ])
        self.query_attn = nn.MultiheadAttention(
            embed_dim=cfg.d_model,
            num_heads=heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.query_norm = nn.LayerNorm(cfg.d_model)
        self.query_ff = nn.Sequential(
            nn.Linear(cfg.d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(ff_dim, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )
        self.query_ff_norm = nn.LayerNorm(cfg.d_model)
        self.pred_head = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 1),
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def _reference_times(
        self,
        timestamps: torch.Tensor,
        invalid: torch.Tensor,
        anchor_time: torch.Tensor,
    ) -> torch.Tensor:
        valid = ~invalid.bool()
        start_time = timestamps.float().masked_fill(~valid, float('inf')).min(dim=1).values
        start_time = torch.where(torch.isfinite(start_time), start_time, anchor_time.float())
        span = (anchor_time.float() - start_time).clamp_min(1.0)
        ref_pos = self.ref_points.clamp(min=0.0, max=1.0).expand(anchor_time.size(0), -1)
        return start_time.view(-1, 1) + span.view(-1, 1) * ref_pos

    def forward(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        if key_padding_mask is None:
            invalid = torch.zeros(sensor_idx.shape, dtype=torch.bool, device=sensor_idx.device)
        else:
            invalid = key_padding_mask.bool()
        if anchor_time is None:
            anchor_time = _infer_anchor_time(timestamps, invalid)

        obs_hidden = (
            self.device_embedding(sensor_idx.long())
            + self.value_proj(values.float())
            + self.time_encoder(timestamps, anchor_time=anchor_time, key_padding_mask=invalid)
        )
        obs_hidden = self.input_norm(obs_hidden)
        obs_hidden = obs_hidden.masked_fill(invalid.unsqueeze(-1), 0.0)

        ref_time = self._reference_times(timestamps, invalid, anchor_time)
        ref_query = self.time_encoder(ref_time, anchor_time=anchor_time) + self.ref_token
        ref_hidden, _ = self.obs_to_ref_attn(
            query=ref_query,
            key=obs_hidden,
            value=obs_hidden,
            key_padding_mask=invalid,
            need_weights=False,
        )
        ref_hidden = ref_query + self.dropout(ref_hidden)
        for layer in self.ref_layers:
            ref_hidden = layer(ref_hidden)

        ref_mask = torch.zeros(
            ref_hidden.shape[:2],
            dtype=torch.bool,
            device=ref_hidden.device,
        )
        context_vec = ref_hidden.mean(dim=1)
        return {
            'context_hidden': ref_hidden,
            'context_vec': context_vec,
            'context_mask': ref_mask,
        }

    def direct_predict(
        self,
        context_outputs: dict,
        query_sensor: torch.Tensor,
        query_time: torch.Tensor,
        anchor_time: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ref_hidden = context_outputs['context_hidden']
        ref_mask = context_outputs.get('context_mask')
        query_hidden = (
            self.device_embedding(query_sensor.long())
            + self.time_encoder(
                query_time,
                anchor_time=anchor_time,
                key_padding_mask=query_padding_mask,
            )
        )
        attended, _ = self.query_attn(
            query=query_hidden,
            key=ref_hidden,
            value=ref_hidden,
            key_padding_mask=ref_mask,
            need_weights=False,
        )
        query_hidden = self.query_norm(query_hidden + self.dropout(attended))
        query_hidden = self.query_ff_norm(query_hidden + self.query_ff(query_hidden))
        prediction = self.pred_head(query_hidden)
        if query_padding_mask is not None:
            prediction = prediction.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return prediction

class ContextTower(nn.Module):
    """Context Tower - 历史编码器 (TimeMixer PDM)"""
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
        self.context_backbone = cfg.context_backbone

        if self.context_backbone == 'timemixer_full':
            self.timemixer_backbone = TimeMixerContextBackbone(cfg, time_encoder)
            if cfg.context_pretrained_ckpt:
                _load_context_state_dict(self, cfg.context_pretrained_ckpt)
            if cfg.freeze_context:
                _freeze_module(self)
            return

        if self.context_backbone == 'tfmixer':
            self.tfmixer_backbone = TFMixerContextBackbone(cfg, time_encoder, device_embedding)
            if cfg.context_pretrained_ckpt:
                _load_context_state_dict(self, cfg.context_pretrained_ckpt)
            if cfg.freeze_context:
                _freeze_module(self)
            return

        if self.context_backbone == 'mtan':
            self.mtan_backbone = MTANContextBackbone(cfg, time_encoder, device_embedding)
            if cfg.context_pretrained_ckpt:
                _load_context_state_dict(self, cfg.context_pretrained_ckpt)
            if cfg.freeze_context:
                _freeze_module(self)
            return

        self.value_proj = ValueProjection(1, cfg.d_model)

        # PDM 块堆叠
        self.pdm_blocks = nn.ModuleList([
            PastDecomposableMixingBlock(
                d_model=cfg.d_model,
                moving_avg=cfg.moving_avg,
                channel_independence=cfg.channel_independence
            )
            for _ in range(cfg.context_layers)
        ])

        # 新增：序列级别混合层
        if cfg.enable_seq_mixing:
            self.seq_mixing = SeqScaleMixing(
                seq_len=cfg.context_max_len,
                hidden_size=cfg.d_model,
                num_layers=cfg.seq_mixing_layers,
                down_sampling_window=cfg.down_sampling_window
            )
        else:
            self.seq_mixing = None

        # Dropout 层
        self.dropout = nn.Dropout(0.15)

        # 层归一化
        self.layer_norm = nn.LayerNorm(cfg.d_model)
        if cfg.context_pretrained_ckpt:
            _load_context_state_dict(self, cfg.context_pretrained_ckpt)
        if cfg.freeze_context:
            _freeze_module(self)

    def forward(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Args:
            sensor_idx: [B, L] 设备索引
            values: [B, L, 1] 传感器值
            timestamps: [B, L] 时间戳 (秒)
            key_padding_mask: [B, L] 填充掩码

        Returns:
            ctx_vector: [B, D] 上下文向量
        """
        if self.context_backbone == 'timemixer_full':
            return self.timemixer_backbone(
                sensor_idx=sensor_idx,
                values=values,
                timestamps=timestamps,
                anchor_time=anchor_time,
                key_padding_mask=key_padding_mask,
            )

        if self.context_backbone == 'tfmixer':
            return self.tfmixer_backbone(
                sensor_idx=sensor_idx,
                values=values,
                timestamps=timestamps,
                anchor_time=anchor_time,
                key_padding_mask=key_padding_mask,
            )

        if self.context_backbone == 'mtan':
            return self.mtan_backbone(
                sensor_idx=sensor_idx,
                values=values,
                timestamps=timestamps,
                anchor_time=anchor_time,
                key_padding_mask=key_padding_mask,
            )

        B, L = sensor_idx.shape

        # 1. 嵌入融合
        device_emb = self.device_embedding(sensor_idx)  # [B, L, D]
        value_emb = self.value_proj(values)              # [B, L, D]
        time_emb = self.time_encoder(
            timestamps,
            anchor_time=anchor_time,
            key_padding_mask=key_padding_mask,
        )  # [B, L, D]

        # 元素级别相加融合
        hidden = device_emb + value_emb + time_emb
        if key_padding_mask is not None:
            hidden = hidden.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        # 2. PDM 块处理
        for pdm_block in self.pdm_blocks:
            hidden = pdm_block(hidden)

        # 3. 序列级别混合 (新增)
        if self.seq_mixing is not None:
            hidden = self.seq_mixing(hidden)

        # Dropout
        hidden = self.dropout(hidden)

        hidden = self.layer_norm(hidden)

        # 4. 池化 (全局平均池化)
        if key_padding_mask is not None:
            # 考虑填充掩码 (0=有效, 1=填充)
            # 先确保是布尔类型再取反
            mask = (~key_padding_mask.bool()).float().unsqueeze(-1)  # [B, L, 1]
            hidden = hidden * mask
            ctx_vector = hidden.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            ctx_vector = hidden.mean(dim=1)  # [B, D]

        return {
            'context_hidden': hidden,
            'context_vec': ctx_vector,
            'context_mask': key_padding_mask,
        }

    def mtan_direct_predict(
        self,
        context_outputs: dict,
        query_sensor: torch.Tensor,
        query_time: torch.Tensor,
        anchor_time: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.context_backbone != 'mtan':
            raise RuntimeError("mtan_direct_predict requires context_backbone='mtan'.")
        return self.mtan_backbone.direct_predict(
            context_outputs=context_outputs,
            query_sensor=query_sensor,
            query_time=query_time,
            anchor_time=anchor_time,
            query_padding_mask=query_padding_mask,
        )

    def denormalize_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        if self.context_backbone == 'tfmixer':
            return self.tfmixer_backbone.denormalize_prediction(prediction)
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("Decoder denorm is only available with context_backbone='timemixer_full' or 'tfmixer'.")
        return self.timemixer_backbone.denormalize_prediction(prediction)

    def scale0_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.context_backbone == 'tfmixer':
            return self.tfmixer_backbone.scale0_projection(hidden)
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("Decoder projection is only available with context_backbone='timemixer_full' or 'tfmixer'.")
        return self.timemixer_backbone.scale0_projection(hidden)

    def scale0_temporal_weight(self) -> torch.Tensor:
        if self.context_backbone == 'tfmixer':
            return self.tfmixer_backbone.scale0_temporal_weight()
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("Decoder temporal weights are only available with context_backbone='timemixer_full' or 'tfmixer'.")
        return self.timemixer_backbone.scale0_temporal_weight()

    def scale0_temporal_bias(self) -> Optional[torch.Tensor]:
        if self.context_backbone == 'tfmixer':
            return self.tfmixer_backbone.scale0_temporal_bias()
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("Decoder temporal bias is only available with context_backbone='timemixer_full' or 'tfmixer'.")
        return self.timemixer_backbone.scale0_temporal_bias()


class QueryTower(nn.Module):
    """Query Tower - 共享时间编码 + 设备嵌入融合"""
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
        self.query_input_mode = _resolve_query_input_mode(cfg.query_input_mode)
        self.query_tower_mode = _resolve_query_tower_mode(
            cfg.query_tower_mode,
            cfg.query_mlp_layers,
        )
        if self.query_input_mode in {'horizon_sensor', 'horizon_only', 'explicit_future_horizon'}:
            self.horizon_embedding = nn.Embedding(max(1, cfg.pred_len), cfg.d_model)
        else:
            self.horizon_embedding = None

        if self.query_tower_mode == 'mlp':
            num_blocks = max(1, cfg.query_mlp_layers)
            self.query_blocks = nn.ModuleList([
                ResidualFeedForwardBlock(
                    d_model=cfg.d_model,
                    hidden_dim=cfg.query_mlp_hidden,
                    dropout=cfg.dropout,
                )
                for _ in range(num_blocks)
            ])
            self.output_norm = nn.LayerNorm(cfg.d_model)
        else:
            self.query_blocks = nn.ModuleList()
            self.output_norm = None

    def forward(
        self,
        sensor_idx: torch.Tensor,
        query_times: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
        role_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            sensor_idx: [B, N] 目标设备索引
            query_times: [B, N] 目标时间戳 (秒)

        Returns:
            query_vec: [B, N, D] 查询向量
        """
        B, N = sensor_idx.shape

        if self.query_input_mode in {'explicit_future', 'explicit_time_only', 'explicit_future_horizon'}:
            # 共享时间编码
            time_emb = self.time_encoder(
                query_times,
                anchor_time=anchor_time,
                key_padding_mask=query_padding_mask,
            )  # [B, N, D]
            if self.query_input_mode == 'explicit_time_only':
                query_vec = time_emb
            elif self.query_input_mode == 'explicit_future_horizon':
                step_idx = torch.arange(N, device=sensor_idx.device).unsqueeze(0).expand(B, N)
                if self.horizon_embedding is None:
                    raise RuntimeError("explicit_future_horizon 模式缺少 horizon_embedding。")
                step_idx = step_idx.remainder(self.horizon_embedding.num_embeddings)
                query_vec = time_emb + self.horizon_embedding(step_idx)
            else:
                # 设备嵌入
                device_emb = self.device_embedding(sensor_idx)  # [B, N, D]
                query_vec = device_emb + time_emb
        else:
            step_idx = torch.arange(N, device=sensor_idx.device).unsqueeze(0).expand(B, N)
            if self.horizon_embedding is None:
                raise RuntimeError("horizon query 模式缺少 horizon_embedding。")
            step_idx = step_idx.remainder(self.horizon_embedding.num_embeddings)
            horizon_emb = self.horizon_embedding(step_idx)
            if self.query_input_mode == 'horizon_sensor':
                device_emb = self.device_embedding(sensor_idx)
                query_vec = device_emb + horizon_emb
            else:
                query_vec = horizon_emb
        if role_emb is not None:
            query_vec = query_vec + role_emb
        if self.query_tower_mode == 'mlp':
            for block in self.query_blocks:
                query_vec = block(query_vec)
            query_vec = self.output_norm(query_vec)
        if query_padding_mask is not None:
            query_vec = query_vec.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)

        return query_vec


class CrossAttentionInteraction(nn.Module):
    """Cross-attention 交互：query attend 到 context hidden。"""
    def __init__(self, d_model: int, num_heads: int, hidden_dim: int, dropout: float):
        super().__init__()
        resolved_heads = _resolve_attention_heads(d_model, num_heads)
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=resolved_heads,
            dropout=dropout,
            batch_first=True,
        )
        # Start cross-attention as a small residual perturbation so early training
        # does not immediately overwrite the query representation.
        nn.init.normal_(self.attn.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.attn.out_proj.bias)
        self.dropout = nn.Dropout(dropout)
        self.ffn_block = ResidualFeedForwardBlock(d_model, hidden_dim, dropout)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query_tokens: torch.Tensor,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out, _ = self.attn(
            query=self.query_norm(query_tokens),
            key=self.context_norm(context_hidden),
            value=self.context_norm(context_hidden),
            key_padding_mask=context_mask,
            need_weights=False,
        )
        hidden = query_tokens + self.dropout(attn_out)
        hidden = self.ffn_block(hidden)
        hidden = self.output_norm(hidden)
        if query_padding_mask is not None:
            hidden = hidden.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return hidden


class ContextBroadcastInteraction(nn.Module):
    """使用 pooled context 广播替代 token-level attention，用于 attention 消融。"""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.context_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.ffn_block = ResidualFeedForwardBlock(d_model, hidden_dim, dropout)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        query_tokens: torch.Tensor,
        context_vec: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden = query_tokens + self.dropout(self.context_norm(context_vec).unsqueeze(1))
        hidden = self.ffn_block(hidden)
        hidden = self.output_norm(hidden)
        if query_padding_mask is not None:
            hidden = hidden.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return hidden


class ContextHiddenPredictionHead(nn.Module):
    """从 token-level context hidden 直接预测未来步长。"""

    def __init__(self, seq_len: int, d_model: int, pred_len: int):
        super().__init__()
        self.token_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )
        self.temporal_proj = nn.Linear(seq_len, pred_len)

    def forward(
        self,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        token_scores = self.token_proj(context_hidden).squeeze(-1)  # [B, L]
        if context_mask is not None:
            token_scores = token_scores.masked_fill(context_mask.bool(), 0.0)
        prediction = self.temporal_proj(token_scores)  # [B, pred_len]
        return prediction.unsqueeze(-1)


class ContextVectorPredictionHead(nn.Module):
    """从 pooled context vector 直接预测未来步长。"""

    def __init__(self, d_model: int, pred_len: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, pred_len),
        )

    def forward(self, context_vec: torch.Tensor) -> torch.Tensor:
        return self.proj(context_vec).unsqueeze(-1)


class DualTowerModel(nn.Module):
    """
    Dual-Tower Neural Network

    架构:
    1. Context Tower: 编码历史状态序列 -> 上下文记忆
    2. Query Tower: 编码目标时间和设备 -> 查询 token
    3. Cross-Attention: query attend 到 context hidden
    4. Linear Head: 生成最终预测
    """
    def __init__(self, cfg: DualTowerConfig):
        super().__init__()
        self.cfg = cfg

        # 共享设备嵌入
        self.device_embedding = SharedDeviceEmbedding(
            num_sensors=cfg.num_sensors,
            d_model=cfg.d_model
        )

        # 共享时间编码器：context/query 统一使用同一套时间语义。
        self.time_encoder = TimeFeatureEncoder(
            TimeFeatureConfig(
                d_model=cfg.d_model,
                rff_dim=cfg.rff_dim,
                rff_scale=cfg.rff_scale,
                mlp_hidden_dim=max(cfg.d_model, cfg.query_mlp_hidden),
            )
        )

        # 两个 Tower
        self.context_tower = ContextTower(cfg, self.device_embedding, self.time_encoder)
        self.query_tower = QueryTower(cfg, self.device_embedding, self.time_encoder)
        self.prediction_mode = _resolve_prediction_mode(cfg.prediction_mode)
        self.context_head_input = _resolve_context_head_input(cfg.context_head_input)
        self.use_role_embedding = bool(cfg.use_role_embedding)
        self.interaction_mode = _resolve_interaction_mode(cfg.interaction_mode)
        self.head_mode = _resolve_head_mode(cfg.head_mode)

        if self.use_role_embedding:
            self.context_role_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            self.query_role_emb = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        else:
            self.context_role_emb = None
            self.query_role_emb = None

        if self.interaction_mode == 'cross_attention':
            self.interaction_layer = CrossAttentionInteraction(
                d_model=cfg.d_model,
                num_heads=cfg.attention_heads,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )
        else:
            self.interaction_layer = ContextBroadcastInteraction(
                d_model=cfg.d_model,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )

        if self.prediction_mode == 'context_head':
            self.context_hidden_head = ContextHiddenPredictionHead(
                seq_len=cfg.context_max_len,
                d_model=cfg.d_model,
                pred_len=cfg.pred_len,
            )
            self.context_vector_head = ContextVectorPredictionHead(
                d_model=cfg.d_model,
                pred_len=cfg.pred_len,
            )
        else:
            self.context_hidden_head = None
            self.context_vector_head = None

        if self.head_mode == 'linear':
            self.pred_head = nn.Linear(cfg.d_model, 1)
        elif self.head_mode == 'per_device':
            # 每个设备一个独立的线性输出 head（共享 encoder + cross-attention，
            # 仅输出层 per-device），作为 hypernetwork(query_decoder) 的非动态对照。
            self.pred_head = None
            self.pred_head_per_device = nn.Linear(cfg.d_model, cfg.num_sensors)
        else:
            self.pred_head = nn.Sequential(
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, cfg.query_mlp_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.query_mlp_hidden, 1),
            )

        self.query_decoder_mode = str(cfg.query_decoder_mode or 'bias').lower()
        self.query_decoder_delta_scale = float(cfg.query_decoder_delta_scale)
        self.query_decoder_bias = None
        self.query_decoder_scale_bias = None
        self.query_decoder_delta_weight = None
        self.free_temporal_delta_weight = None
        self.content_aware_temporal_scorer = None
        self.ca_query_norm = None
        self.ca_context_norm = None
        self.ca_temporal_attn = None
        self.ca_residual_alpha = None
        self.ca_aux_gate = None
        self.ca_select_q_proj = None
        self.ca_select_k_proj = None
        self.ca_select_bias = None
        self.ca_select_alpha = None
        self.slot_role_emb = None
        self.slot_time_bin_emb = None
        self.slot_relation_emb = None
        self.slot_function_emb = None
        self.slot_query_proj = None
        self.slot_q_proj = None
        self.slot_k_proj = None
        self.slot_v_proj = None
        self.slot_out_proj = None
        self.slot_context_norm = None
        self.slot_input_norm = None
        self.slot_output_norm = None
        self.slot_self_attn = None
        self.slot_self_norm = None
        self.slot_dropout = None
        self.slot_weight = None
        self.slot_gate = None
        self.semantic_slot_tokens = None
        self.semantic_slot_q_proj = None
        self.semantic_slot_k_proj = None
        self.semantic_slot_v_proj = None
        self.semantic_slot_device_key = None
        self.semantic_slot_device_query = None
        self.semantic_slot_time_key = None
        self.semantic_slot_time_query = None
        self.semantic_slot_out_proj = None
        self.semantic_slot_context_norm = None
        self.semantic_slot_output_norm = None
        self.semantic_slot_self_attn = None
        self.semantic_slot_self_norm = None
        self.semantic_slot_weight = None
        self.semantic_slot_dropout = None
        self.metadata_attn_use_value = bool(cfg.metadata_attn_use_value)
        self.metadata_attn_concat_query = bool(cfg.metadata_attn_concat_query)
        self.metadata_attn_direct_score = bool(cfg.metadata_attn_direct_score)
        self.metadata_value_proj = None
        self.metadata_q_proj = None
        self.metadata_k_proj = None
        self.metadata_v_proj = None
        self.metadata_hyper_norm = None
        self.metadata_hyper_linear = None
        self.register_buffer('room_sensor_to_group', None, persistent=False)
        self.register_buffer('room_time_bin_edges', None, persistent=False)
        self.register_buffer('room_slot_group_ids', None, persistent=False)
        self.register_buffer('room_slot_time_bin_ids', None, persistent=False)
        if self.query_decoder_mode not in {
            'bias',
            'scale_bias',
            'temporal_weights',
            'free_temporal_weights',
            'query_temporal_weights_only',
            'content_aware_temporal_weights',
            'cross_attention_temporal',
            'f0_attention_residual',
            'base_attention_residual',
            'f0_aux_attention_gated',
            'f0_select_then_aggregate',
            'select_then_aggregate_with_base',
            'f0_aux_select_gated',
            'f0_select_modulate',
            'f0_slot_context_hypernetwork',
            'semantic_slot_hypernetwork',
            'room_masked_semantic_slot_hypernetwork',
            'metadata_attention_hypernetwork',
        }:
            raise ValueError(f'Unsupported query_decoder_mode: {cfg.query_decoder_mode}')
        if self.query_decoder_mode == 'bias':
            self.query_decoder_bias = nn.Linear(cfg.d_model, 1)
            nn.init.zeros_(self.query_decoder_bias.weight)
            nn.init.zeros_(self.query_decoder_bias.bias)
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None
        elif self.query_decoder_mode == 'scale_bias':
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = nn.Linear(cfg.d_model, 2)
            nn.init.zeros_(self.query_decoder_scale_bias.weight)
            nn.init.zeros_(self.query_decoder_scale_bias.bias)
            self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None
        elif self.query_decoder_mode == 'free_temporal_weights':
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = nn.Parameter(
                torch.zeros(cfg.pred_len, cfg.context_max_len)
            )
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None
        elif self.query_decoder_mode == 'content_aware_temporal_weights':
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = nn.Sequential(
                nn.LayerNorm(cfg.d_model * 4),
                nn.Linear(cfg.d_model * 4, cfg.query_mlp_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.query_mlp_hidden, 1),
            )
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None
        elif self.query_decoder_mode in {
            'cross_attention_temporal',
            'f0_attention_residual',
            'base_attention_residual',
            'f0_aux_attention_gated',
            'f0_aux_select_gated',
        }:
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            if self.query_decoder_mode in {'f0_attention_residual', 'f0_aux_attention_gated', 'f0_aux_select_gated'}:
                self.query_decoder_delta_weight = nn.Linear(cfg.d_model, cfg.context_max_len)
                nn.init.zeros_(self.query_decoder_delta_weight.weight)
                nn.init.zeros_(self.query_decoder_delta_weight.bias)
            else:
                self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = nn.LayerNorm(cfg.d_model)
            self.ca_context_norm = nn.LayerNorm(cfg.d_model)
            self.ca_temporal_attn = nn.MultiheadAttention(
                embed_dim=cfg.d_model,
                num_heads=_resolve_attention_heads(cfg.d_model, cfg.attention_heads),
                dropout=cfg.dropout,
                batch_first=True,
            )
            nn.init.normal_(self.ca_temporal_attn.out_proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.ca_temporal_attn.out_proj.bias)
            if self.query_decoder_mode in {'f0_attention_residual', 'base_attention_residual'}:
                self.ca_residual_alpha = nn.Parameter(torch.tensor(0.01, dtype=torch.float32))
            if self.query_decoder_mode == 'f0_aux_attention_gated':
                self.ca_aux_gate = nn.Sequential(
                    nn.LayerNorm(cfg.d_model * 3),
                    nn.Linear(cfg.d_model * 3, cfg.query_mlp_hidden),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.query_mlp_hidden, 1),
                )
                nn.init.zeros_(self.ca_aux_gate[-1].weight)
                nn.init.constant_(self.ca_aux_gate[-1].bias, -2.0)
            if self.query_decoder_mode == 'f0_aux_select_gated':
                self.ca_temporal_attn = None
                self.ca_select_q_proj = nn.Linear(cfg.d_model, cfg.d_model)
                self.ca_select_k_proj = nn.Linear(cfg.d_model, cfg.d_model)
                nn.init.zeros_(self.ca_select_q_proj.bias)
                nn.init.zeros_(self.ca_select_k_proj.bias)
                self.ca_select_bias = nn.Parameter(
                    torch.tensor(float(cfg.ca_select_init_bias), dtype=torch.float32)
                )
                self.ca_aux_gate = nn.Sequential(
                    nn.LayerNorm(cfg.d_model * 3),
                    nn.Linear(cfg.d_model * 3, cfg.query_mlp_hidden),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.query_mlp_hidden, 1),
                )
                nn.init.zeros_(self.ca_aux_gate[-1].weight)
                nn.init.constant_(self.ca_aux_gate[-1].bias, -2.0)
        elif self.query_decoder_mode in {'f0_select_then_aggregate', 'select_then_aggregate_with_base', 'f0_select_modulate'}:
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = nn.Linear(cfg.d_model, cfg.context_max_len)
            nn.init.zeros_(self.query_decoder_delta_weight.weight)
            nn.init.zeros_(self.query_decoder_delta_weight.bias)
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = nn.LayerNorm(cfg.d_model)
            self.ca_context_norm = nn.LayerNorm(cfg.d_model)
            self.ca_temporal_attn = None
            self.ca_select_q_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.ca_select_k_proj = nn.Linear(cfg.d_model, cfg.d_model)
            nn.init.zeros_(self.ca_select_q_proj.bias)
            nn.init.zeros_(self.ca_select_k_proj.bias)
            self.ca_select_bias = nn.Parameter(
                torch.tensor(float(cfg.ca_select_init_bias), dtype=torch.float32)
            )
            if self.query_decoder_mode == 'f0_select_modulate':
                self.ca_select_alpha = nn.Parameter(
                    torch.tensor(float(cfg.ca_select_modulation_alpha), dtype=torch.float32)
                )
        elif self.query_decoder_mode == 'f0_slot_context_hypernetwork':
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = nn.Linear(cfg.d_model, cfg.context_max_len)
            nn.init.zeros_(self.query_decoder_delta_weight.weight)
            nn.init.zeros_(self.query_decoder_delta_weight.bias)
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None

            slot_num = max(1, int(cfg.slot_num))
            slot_ids = torch.arange(slot_num, dtype=torch.long)
            # Fixed semantic layout: role(target/aux/all) x time-bin(short/mid/long/all)
            # plus relation/function embeddings. These IDs are buffers; the component
            # embeddings are learnable and define each slot's initial semantics.
            self.register_buffer('slot_role_ids', slot_ids % 3, persistent=False)
            self.register_buffer('slot_time_bin_ids', (slot_ids // 3) % 4, persistent=False)
            self.register_buffer('slot_relation_ids', (slot_ids // 12) % 4, persistent=False)
            self.register_buffer('slot_function_ids', slot_ids % 4, persistent=False)
            self.slot_role_emb = nn.Embedding(3, cfg.d_model)
            self.slot_time_bin_emb = nn.Embedding(4, cfg.d_model)
            self.slot_relation_emb = nn.Embedding(4, cfg.d_model)
            self.slot_function_emb = nn.Embedding(4, cfg.d_model)
            self.slot_query_proj = nn.Linear(cfg.d_model, cfg.d_model) if cfg.slot_query_condition else None
            if self.slot_query_proj is not None:
                nn.init.zeros_(self.slot_query_proj.weight)
                nn.init.zeros_(self.slot_query_proj.bias)
            self.slot_q_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.slot_k_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.slot_v_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.slot_out_proj = nn.Linear(cfg.d_model, cfg.d_model)
            nn.init.normal_(self.slot_out_proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.slot_out_proj.bias)
            self.slot_context_norm = nn.LayerNorm(cfg.d_model)
            self.slot_input_norm = nn.LayerNorm(cfg.d_model)
            self.slot_output_norm = nn.LayerNorm(cfg.d_model)
            self.slot_dropout = nn.Dropout(cfg.dropout)
            if cfg.slot_self_attention:
                self.slot_self_attn = nn.MultiheadAttention(
                    embed_dim=cfg.d_model,
                    num_heads=_resolve_attention_heads(cfg.d_model, cfg.attention_heads),
                    dropout=cfg.dropout,
                    batch_first=True,
                )
                nn.init.normal_(self.slot_self_attn.out_proj.weight, mean=0.0, std=1e-3)
                nn.init.zeros_(self.slot_self_attn.out_proj.bias)
                self.slot_self_norm = nn.LayerNorm(cfg.d_model)
            self.slot_weight = nn.Linear(cfg.d_model, slot_num)
            nn.init.zeros_(self.slot_weight.weight)
            nn.init.zeros_(self.slot_weight.bias)
            self.slot_gate = nn.Sequential(
                nn.LayerNorm(cfg.d_model * 3),
                nn.Linear(cfg.d_model * 3, cfg.query_mlp_hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.query_mlp_hidden, 1),
            )
            nn.init.zeros_(self.slot_gate[-1].weight)
            nn.init.constant_(self.slot_gate[-1].bias, float(cfg.slot_gate_init_bias))
        elif self.query_decoder_mode in {'semantic_slot_hypernetwork', 'room_masked_semantic_slot_hypernetwork'}:
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None

            slot_num = max(1, int(cfg.slot_num))
            self.semantic_slot_tokens = nn.Parameter(torch.zeros(slot_num, cfg.d_model))
            nn.init.normal_(self.semantic_slot_tokens, mean=0.0, std=0.02)
            self.semantic_slot_q_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.semantic_slot_k_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.semantic_slot_v_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.semantic_slot_device_key = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.semantic_slot_device_query = nn.Parameter(torch.zeros(slot_num, cfg.d_model))
            nn.init.normal_(self.semantic_slot_device_query, mean=0.0, std=0.02)
            self.semantic_slot_time_key = nn.Sequential(
                nn.Linear(1, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
            )
            self.semantic_slot_time_query = nn.Parameter(torch.zeros(slot_num, cfg.d_model))
            nn.init.normal_(self.semantic_slot_time_query, mean=0.0, std=0.02)
            self.semantic_slot_out_proj = nn.Linear(cfg.d_model, cfg.d_model)
            nn.init.normal_(self.semantic_slot_out_proj.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.semantic_slot_out_proj.bias)
            self.semantic_slot_context_norm = nn.LayerNorm(cfg.d_model)
            self.semantic_slot_output_norm = nn.LayerNorm(cfg.d_model)
            self.semantic_slot_dropout = nn.Dropout(cfg.dropout)
            if cfg.slot_self_attention:
                self.semantic_slot_self_attn = nn.MultiheadAttention(
                    embed_dim=cfg.d_model,
                    num_heads=_resolve_attention_heads(cfg.d_model, cfg.attention_heads),
                    dropout=cfg.dropout,
                    batch_first=True,
                )
                nn.init.normal_(self.semantic_slot_self_attn.out_proj.weight, mean=0.0, std=1e-3)
                nn.init.zeros_(self.semantic_slot_self_attn.out_proj.bias)
                self.semantic_slot_self_norm = nn.LayerNorm(cfg.d_model)
            self.semantic_slot_weight = nn.Linear(cfg.d_model, slot_num)
            if self.query_decoder_mode == 'room_masked_semantic_slot_hypernetwork':
                groups = cfg.semantic_slot_sensor_groups or []
                if not groups:
                    raise ValueError("room_masked_semantic_slot_hypernetwork requires semantic_slot_sensor_groups.")
                time_bins = cfg.semantic_slot_time_bins_sec or [600.0, 1800.0, 7200.0, 21600.0]
                if not time_bins:
                    raise ValueError("room_masked_semantic_slot_hypernetwork requires semantic_slot_time_bins_sec.")
                sensor_to_group = torch.full((cfg.num_sensors,), -1, dtype=torch.long)
                for group_id, sensor_ids in enumerate(groups):
                    for sensor_id in sensor_ids:
                        sid = int(sensor_id)
                        if 0 <= sid < cfg.num_sensors:
                            sensor_to_group[sid] = group_id
                slot_ids = torch.arange(slot_num, dtype=torch.long)
                num_time_bins = len(time_bins)
                self.register_buffer('room_sensor_to_group', sensor_to_group, persistent=False)
                self.register_buffer('room_time_bin_edges', torch.tensor(time_bins, dtype=torch.float32), persistent=False)
                self.register_buffer('room_slot_group_ids', (slot_ids // num_time_bins) % len(groups), persistent=False)
                self.register_buffer('room_slot_time_bin_ids', slot_ids % num_time_bins, persistent=False)
        elif self.query_decoder_mode == 'metadata_attention_hypernetwork':
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = None
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None

            self.metadata_q_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.metadata_k_proj = nn.Linear(cfg.d_model, cfg.d_model)
            self.metadata_v_proj = nn.Linear(cfg.d_model, cfg.d_model)
            if self.metadata_attn_use_value:
                self.metadata_value_proj = nn.Linear(1, cfg.d_model)
            if self.metadata_attn_direct_score:
                self.metadata_hyper_norm = nn.LayerNorm(cfg.context_max_len)
                self.metadata_hyper_linear = nn.Linear(cfg.context_max_len, cfg.context_max_len)
                nn.init.zeros_(self.metadata_hyper_linear.weight)
                nn.init.zeros_(self.metadata_hyper_linear.bias)
            else:
                hyper_in_dim = cfg.d_model * (2 if self.metadata_attn_concat_query else 1)
                self.metadata_hyper_norm = nn.LayerNorm(hyper_in_dim)
                self.metadata_hyper_linear = nn.Linear(hyper_in_dim, cfg.context_max_len)
                nn.init.zeros_(self.metadata_hyper_linear.weight)
                nn.init.zeros_(self.metadata_hyper_linear.bias)
        else:
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = nn.Linear(cfg.d_model, cfg.context_max_len)
            nn.init.zeros_(self.query_decoder_delta_weight.weight)
            nn.init.zeros_(self.query_decoder_delta_weight.bias)
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None

    def _cross_attention_temporal_hidden(
        self,
        context_hidden: torch.Tensor,
        query_vec: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.ca_query_norm is None or self.ca_context_norm is None or self.ca_temporal_attn is None:
            raise RuntimeError(f"{self.query_decoder_mode} 模式缺少 attention decoder。")
        key_value = self.ca_context_norm(context_hidden)
        decoded_hidden, _ = self.ca_temporal_attn(
            query=self.ca_query_norm(query_vec),
            key=key_value,
            value=key_value,
            key_padding_mask=context_mask,
            need_weights=False,
        )
        return decoded_hidden

    def _f0_temporal_hidden(
        self,
        context_hidden: torch.Tensor,
        query_vec: torch.Tensor,
        base_weight: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.query_decoder_delta_weight is None:
            raise RuntimeError(f"{self.query_decoder_mode} 模式缺少 query temporal weight layer。")
        if query_vec.size(1) != base_weight.size(0):
            raise ValueError(
                f"query length {query_vec.size(1)} does not match TimeMixer pred_len {base_weight.size(0)}"
            )
        if context_hidden.size(1) != base_weight.size(1):
            raise ValueError(
                f"context length {context_hidden.size(1)} does not match TimeMixer seq_len {base_weight.size(1)}"
            )
        if context_mask is not None:
            context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)
        temporal_weight = self.query_decoder_delta_scale * self.query_decoder_delta_weight(query_vec)
        return torch.einsum('bld,bnl->bnd', context_hidden, temporal_weight)

    def _base_temporal_hidden(
        self,
        context_hidden: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if context_hidden.size(1) != base_weight.size(1):
            raise ValueError(
                f"context length {context_hidden.size(1)} does not match TimeMixer seq_len {base_weight.size(1)}"
            )
        decoded_hidden = torch.einsum('bld,nl->bnd', context_hidden, base_weight)
        if base_bias is not None:
            decoded_hidden = decoded_hidden + base_bias.view(1, -1, 1)
        return decoded_hidden

    def _slot_initial_tokens(self, query_vec: torch.Tensor) -> torch.Tensor:
        if (
            self.slot_role_emb is None
            or self.slot_time_bin_emb is None
            or self.slot_relation_emb is None
            or self.slot_function_emb is None
        ):
            raise RuntimeError("slot context 模式缺少 slot 初始化 embedding。")

        role_ids = self.slot_role_ids.to(query_vec.device)
        time_ids = self.slot_time_bin_ids.to(query_vec.device)
        relation_ids = self.slot_relation_ids.to(query_vec.device)
        function_ids = self.slot_function_ids.to(query_vec.device)
        slot_init = (
            self.slot_role_emb(role_ids)
            + self.slot_time_bin_emb(time_ids)
            + self.slot_relation_emb(relation_ids)
            + self.slot_function_emb(function_ids)
        )
        slot_init = slot_init.view(1, 1, slot_init.size(0), slot_init.size(1))
        slot_init = slot_init.expand(query_vec.size(0), query_vec.size(1), -1, -1)
        if self.slot_query_proj is not None:
            slot_init = slot_init + self.slot_query_proj(query_vec).unsqueeze(2)
        return slot_init

    def _slot_context_allowed_mask(
        self,
        context_mask: torch.Tensor,
        context_aux_mask: torch.Tensor,
        context_time: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return slot-specific key mask [B, S, L] and no-valid-slot mask [B, S]."""
        invalid = context_mask.bool()
        aux = context_aux_mask.bool() & ~invalid
        target = ~aux & ~invalid
        role_ids = self.slot_role_ids.to(context_mask.device)

        allowed_by_role = []
        for role_id in role_ids.tolist():
            if role_id == 0:
                allowed_by_role.append(target)
            elif role_id == 1:
                allowed_by_role.append(aux)
            else:
                allowed_by_role.append(~invalid)
        allowed = torch.stack(allowed_by_role, dim=1)  # [B, S, L]

        if context_time is not None and anchor_time is not None:
            age = (anchor_time.float().unsqueeze(1) - context_time.float()).clamp_min(0.0)
            short = age <= float(self.cfg.slot_short_window_sec)
            mid = (age > float(self.cfg.slot_short_window_sec)) & (age <= float(self.cfg.slot_mid_window_sec))
            long = age > float(self.cfg.slot_mid_window_sec)
            all_time = torch.ones_like(short, dtype=torch.bool)
            time_ids = self.slot_time_bin_ids.to(context_mask.device)
            allowed_by_time = []
            for time_id in time_ids.tolist():
                if time_id == 0:
                    allowed_by_time.append(short)
                elif time_id == 1:
                    allowed_by_time.append(mid)
                elif time_id == 2:
                    allowed_by_time.append(long)
                else:
                    allowed_by_time.append(all_time)
            allowed = allowed & torch.stack(allowed_by_time, dim=1)

        allowed = allowed & ~invalid.unsqueeze(1)
        no_valid = ~allowed.any(dim=-1)
        return ~allowed, no_valid

    def _slot_context_summary(
        self,
        context_hidden: torch.Tensor,
        query_vec: torch.Tensor,
        context_mask: torch.Tensor,
        context_aux_mask: torch.Tensor,
        context_time: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            self.slot_q_proj is None
            or self.slot_k_proj is None
            or self.slot_v_proj is None
            or self.slot_out_proj is None
            or self.slot_context_norm is None
            or self.slot_input_norm is None
            or self.slot_output_norm is None
        ):
            raise RuntimeError("f0_slot_context_hypernetwork 模式缺少 slot attention 模块。")

        batch_size, query_len, _ = query_vec.shape
        context_len = context_hidden.size(1)
        slot_init = self._slot_initial_tokens(query_vec)
        slot_num = slot_init.size(2)

        slot_key_mask, no_valid = self._slot_context_allowed_mask(
            context_mask=context_mask,
            context_aux_mask=context_aux_mask,
            context_time=context_time,
            anchor_time=anchor_time,
        )
        safe_slot_key_mask = slot_key_mask.clone()
        if context_len > 0 and no_valid.any():
            safe_slot_key_mask = safe_slot_key_mask.reshape(-1, context_len)
            safe_slot_key_mask[no_valid.reshape(-1), 0] = False
            safe_slot_key_mask = safe_slot_key_mask.reshape(batch_size, slot_num, context_len)

        slot_flat = slot_init.reshape(batch_size * query_len, slot_num, -1)
        context_flat = (
            context_hidden.unsqueeze(1)
            .expand(-1, query_len, -1, -1)
            .reshape(batch_size * query_len, context_len, -1)
        )
        mask_flat = (
            safe_slot_key_mask.unsqueeze(1)
            .expand(-1, query_len, -1, -1)
            .reshape(batch_size * query_len, slot_num, context_len)
        )
        no_valid_flat = (
            no_valid.unsqueeze(1)
            .expand(-1, query_len, -1)
            .reshape(batch_size * query_len, slot_num)
        )

        q = self.slot_q_proj(self.slot_input_norm(slot_flat))
        k = self.slot_k_proj(self.slot_context_norm(context_flat))
        v = self.slot_v_proj(self.slot_context_norm(context_flat))
        scores = torch.einsum('bsd,bld->bsl', q, k) / (q.size(-1) ** 0.5)
        scores = scores.masked_fill(mask_flat, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attended = torch.einsum('bsl,bld->bsd', attn, v)
        attended = self.slot_out_proj(attended)
        if self.slot_dropout is not None:
            attended = self.slot_dropout(attended)
        slot_hidden = self.slot_output_norm(slot_flat + attended)
        slot_hidden = slot_hidden.masked_fill(no_valid_flat.unsqueeze(-1), 0.0)

        if self.slot_self_attn is not None and self.slot_self_norm is not None:
            slot_update, _ = self.slot_self_attn(
                query=slot_hidden,
                key=slot_hidden,
                value=slot_hidden,
                need_weights=False,
            )
            if self.slot_dropout is not None:
                slot_update = self.slot_dropout(slot_update)
            slot_hidden = self.slot_self_norm(slot_hidden + slot_update)
            slot_hidden = slot_hidden.masked_fill(no_valid_flat.unsqueeze(-1), 0.0)

        return slot_hidden.reshape(batch_size, query_len, slot_num, -1)

    def _semantic_slot_context_summary(
        self,
        context_hidden: torch.Tensor,
        context_sensor: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        context_time: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
        slot_key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build fixed-count learned memory slots from mixed-device context tokens."""
        if (
            self.semantic_slot_tokens is None
            or self.semantic_slot_q_proj is None
            or self.semantic_slot_k_proj is None
            or self.semantic_slot_v_proj is None
            or self.semantic_slot_device_key is None
            or self.semantic_slot_time_key is None
            or self.semantic_slot_out_proj is None
            or self.semantic_slot_context_norm is None
            or self.semantic_slot_output_norm is None
        ):
            raise RuntimeError("semantic_slot_hypernetwork 模式缺少 semantic slot 模块。")

        batch_size, context_len, d_model = context_hidden.shape
        if context_mask is None:
            context_mask = torch.zeros(
                batch_size,
                context_len,
                dtype=torch.bool,
                device=context_hidden.device,
            )
        context_mask = context_mask.bool()

        key_mask = context_mask.unsqueeze(1).expand(-1, self.semantic_slot_tokens.size(0), -1)
        if slot_key_mask is not None:
            key_mask = key_mask | slot_key_mask.bool()

        slot = self.semantic_slot_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        context_norm = self.semantic_slot_context_norm(context_hidden)
        q = self.semantic_slot_q_proj(slot)
        k = self.semantic_slot_k_proj(context_norm)
        v = self.semantic_slot_v_proj(context_norm)
        scores = torch.einsum('bsd,bld->bsl', q, k)

        if context_sensor is not None:
            context_device = self.device_embedding(context_sensor.long())
            device_key = self.semantic_slot_device_key(context_device)
            scores = scores + torch.einsum(
                'sd,bld->bsl',
                self.semantic_slot_device_query,
                device_key,
            )

        if context_time is not None and anchor_time is not None:
            age_sec = (anchor_time.float().unsqueeze(1) - context_time.float()).clamp_min(0.0)
            # log1p keeps long 6h histories in a compact range while preserving recency order.
            age_feat = torch.log1p(age_sec / 3600.0).unsqueeze(-1)
            time_key = self.semantic_slot_time_key(age_feat)
            scores = scores + torch.einsum(
                'sd,bld->bsl',
                self.semantic_slot_time_query,
                time_key,
            )

        scores = scores / (d_model ** 0.5)
        no_valid = (~key_mask).sum(dim=-1) == 0
        safe_mask = key_mask
        if context_len > 0 and no_valid.any():
            safe_mask = safe_mask.clone().reshape(-1, context_len)
            safe_mask[no_valid.reshape(-1), 0] = False
            safe_mask = safe_mask.reshape(batch_size, self.semantic_slot_tokens.size(0), context_len)
        scores = scores.masked_fill(safe_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attended = torch.einsum('bsl,bld->bsd', attn, v)
        attended = self.semantic_slot_out_proj(attended)
        if self.semantic_slot_dropout is not None:
            attended = self.semantic_slot_dropout(attended)
        slot_hidden = self.semantic_slot_output_norm(slot + attended)
        if no_valid.any():
            slot_hidden = slot_hidden.masked_fill(no_valid.unsqueeze(-1), 0.0)

        if self.semantic_slot_self_attn is not None and self.semantic_slot_self_norm is not None:
            slot_update, _ = self.semantic_slot_self_attn(
                query=slot_hidden,
                key=slot_hidden,
                value=slot_hidden,
                need_weights=False,
            )
            if self.semantic_slot_dropout is not None:
                slot_update = self.semantic_slot_dropout(slot_update)
            slot_hidden = self.semantic_slot_self_norm(slot_hidden + slot_update)
            if no_valid.any():
                slot_hidden = slot_hidden.masked_fill(no_valid.unsqueeze(-1), 0.0)

        return slot_hidden

    def _room_masked_slot_key_mask(
        self,
        context_sensor: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        context_time: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return slot-specific key mask [B, S, L] for room-group x time-bin slots."""
        if (
            context_sensor is None
            or self.room_sensor_to_group is None
            or self.room_slot_group_ids is None
            or self.room_slot_time_bin_ids is None
            or self.room_time_bin_edges is None
        ):
            raise RuntimeError("room_masked_semantic_slot_hypernetwork 缺少 room slot 分组信息。")

        batch_size, context_len = context_sensor.shape
        if context_mask is None:
            invalid = torch.zeros(batch_size, context_len, dtype=torch.bool, device=context_sensor.device)
        else:
            invalid = context_mask.bool()

        group_lookup = self.room_sensor_to_group.to(context_sensor.device)
        valid_sensor = (context_sensor >= 0) & (context_sensor < group_lookup.numel())
        safe_sensor = context_sensor.long().clamp(min=0, max=max(group_lookup.numel() - 1, 0))
        context_group = group_lookup[safe_sensor]
        slot_group = self.room_slot_group_ids.to(context_sensor.device)
        allowed = (
            context_group.unsqueeze(1) == slot_group.view(1, -1, 1)
        ) & valid_sensor.unsqueeze(1)

        if context_time is not None and anchor_time is not None:
            age = (anchor_time.float().unsqueeze(1) - context_time.float()).clamp_min(0.0)
            edges = self.room_time_bin_edges.to(context_sensor.device)
            slot_time = self.room_slot_time_bin_ids.to(context_sensor.device)
            time_allowed = []
            prev = torch.zeros_like(age)
            for idx in range(edges.numel()):
                upper = edges[idx]
                if idx == 0:
                    mask = age <= upper
                else:
                    mask = (age > prev) & (age <= upper)
                time_allowed.append(mask)
                prev = torch.full_like(age, float(upper.item()))
            time_allowed = torch.stack(time_allowed, dim=1)  # [B, T, L]
            selected_time = time_allowed[:, slot_time, :]
            allowed = allowed & selected_time

        allowed = allowed & ~invalid.unsqueeze(1)
        return ~allowed

    def _metadata_context_repr(
        self,
        context_sensor: Optional[torch.Tensor],
        context_time: Optional[torch.Tensor],
        context_value: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Encode each context token's layout metadata: device + relative time (+ optional value)."""
        if context_sensor is None:
            raise RuntimeError("metadata_attention_hypernetwork requires context_sensor.")
        metadata = self.device_embedding(context_sensor.long())
        if context_time is not None:
            metadata = metadata + self.time_encoder(
                context_time,
                anchor_time=anchor_time,
                key_padding_mask=context_mask,
            )
        if self.metadata_attn_use_value:
            if context_value is None or self.metadata_value_proj is None:
                raise RuntimeError("metadata_attn_use_value=True requires context_value.")
            metadata = metadata + self.metadata_value_proj(context_value.float())
        if context_mask is not None:
            metadata = metadata.masked_fill(context_mask.bool().unsqueeze(-1), 0.0)
        return metadata

    def _metadata_attention_temporal_weight(
        self,
        query_vec: torch.Tensor,
        context_sensor: Optional[torch.Tensor],
        context_time: Optional[torch.Tensor],
        context_value: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            self.metadata_q_proj is None
            or self.metadata_k_proj is None
            or self.metadata_v_proj is None
            or self.metadata_hyper_norm is None
            or self.metadata_hyper_linear is None
        ):
            raise RuntimeError("metadata_attention_hypernetwork 模式缺少必要模块。")

        metadata = self._metadata_context_repr(
            context_sensor=context_sensor,
            context_time=context_time,
            context_value=context_value,
            context_mask=context_mask,
            anchor_time=anchor_time,
        )
        q = self.metadata_q_proj(query_vec)
        k = self.metadata_k_proj(metadata)
        scores = torch.einsum('bnd,bld->bnl', q, k) / (q.size(-1) ** 0.5)
        if context_mask is not None:
            mask = context_mask.bool()
            no_valid = (~mask).sum(dim=-1) == 0
            if no_valid.any() and mask.size(1) > 0:
                mask = mask.clone()
                mask[no_valid, 0] = False
            scores = scores.masked_fill(mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)

        if self.metadata_attn_direct_score:
            hyper_input = self.metadata_hyper_norm(attn)
            return self.query_decoder_delta_scale * self.metadata_hyper_linear(hyper_input)

        v = self.metadata_v_proj(metadata)
        h_q = torch.einsum('bnl,bld->bnd', attn, v)
        if self.metadata_attn_concat_query:
            hyper_input = torch.cat([query_vec, h_q], dim=-1)
        else:
            hyper_input = h_q
        hyper_input = self.metadata_hyper_norm(hyper_input)
        return self.query_decoder_delta_scale * self.metadata_hyper_linear(hyper_input)

    def _query_conditioned_decoder(
        self,
        context_hidden: torch.Tensor,
        query_vec: torch.Tensor,
        base_prediction: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        context_sensor: Optional[torch.Tensor] = None,
        context_aux_mask: Optional[torch.Tensor] = None,
        context_time: Optional[torch.Tensor] = None,
        context_value: Optional[torch.Tensor] = None,
        anchor_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bridge decoder experiments D1-D3 around the TimeMixer scale-0 decoder."""
        if self.cfg.context_backbone not in {'timemixer_full', 'tfmixer'}:
            raise RuntimeError("query_decoder requires context_backbone='timemixer_full' or 'tfmixer'.")
        if context_mask is not None:
            context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)

        if self.query_decoder_mode == 'bias':
            correction = self.query_decoder_bias(query_vec)
            return base_prediction + self.query_decoder_delta_scale * correction

        if self.query_decoder_mode == 'scale_bias':
            scale_bias = self.query_decoder_scale_bias(query_vec)
            scale = torch.tanh(scale_bias[..., :1])
            bias = scale_bias[..., 1:]
            return base_prediction * (1.0 + self.query_decoder_delta_scale * scale) + bias

        if self.query_decoder_mode == 'cross_attention_temporal':
            decoded_hidden = self._cross_attention_temporal_hidden(
                context_hidden=context_hidden,
                query_vec=query_vec,
                context_mask=context_mask,
            )
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)

        base_weight = self.context_tower.scale0_temporal_weight()  # [pred_len, seq_len]
        base_bias = self.context_tower.scale0_temporal_bias()
        if self.query_decoder_mode == 'f0_attention_residual':
            if self.ca_residual_alpha is None:
                raise RuntimeError("f0_attention_residual 模式缺少 alpha 参数。")
            f0_hidden = self._f0_temporal_hidden(context_hidden, query_vec, base_weight, context_mask)
            attn_hidden = self._cross_attention_temporal_hidden(context_hidden, query_vec, context_mask)
            decoded_hidden = f0_hidden + self.ca_residual_alpha * attn_hidden
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode == 'base_attention_residual':
            if self.ca_residual_alpha is None:
                raise RuntimeError("base_attention_residual 模式缺少 alpha 参数。")
            base_hidden = self._base_temporal_hidden(context_hidden, base_weight, base_bias)
            attn_hidden = self._cross_attention_temporal_hidden(context_hidden, query_vec, context_mask)
            decoded_hidden = base_hidden + self.ca_residual_alpha * attn_hidden
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode in {'f0_select_then_aggregate', 'select_then_aggregate_with_base', 'f0_select_modulate'}:
            if (
                self.ca_select_q_proj is None
                or self.ca_select_k_proj is None
                or self.ca_query_norm is None
                or self.ca_context_norm is None
                or self.query_decoder_delta_weight is None
                or self.ca_select_bias is None
            ):
                raise RuntimeError(f"{self.query_decoder_mode} 模式缺少必要模块。")
            if query_vec.size(1) != base_weight.size(0):
                raise ValueError(
                    f"query length {query_vec.size(1)} does not match TimeMixer pred_len {base_weight.size(0)}"
                )
            if context_hidden.size(1) != base_weight.size(1):
                raise ValueError(
                    f"context length {context_hidden.size(1)} does not match TimeMixer seq_len {base_weight.size(1)}"
                )
            q_proj = self.ca_select_q_proj(self.ca_query_norm(query_vec))
            k_proj = self.ca_select_k_proj(self.ca_context_norm(context_hidden))
            d_model = q_proj.size(-1)
            scores = torch.einsum('bld,bnd->bln', q_proj, k_proj) / (d_model ** 0.5)
            scores = scores + self.ca_select_bias
            if context_mask is not None:
                scores = scores.masked_fill(context_mask.unsqueeze(1), -1e9)
            sel_score = torch.sigmoid(scores)
            delta_weight = self.query_decoder_delta_weight(query_vec)
            scaled_delta = self.query_decoder_delta_scale * delta_weight
            if self.query_decoder_mode == 'f0_select_modulate':
                if self.ca_select_alpha is None:
                    raise RuntimeError("f0_select_modulate 模式缺少 alpha 参数。")
                if context_mask is None:
                    sel_centered = sel_score - sel_score.mean(dim=-1, keepdim=True)
                else:
                    valid = (~context_mask.bool()).to(sel_score.dtype).unsqueeze(1)
                    denom = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
                    sel_mean = (sel_score * valid).sum(dim=-1, keepdim=True) / denom
                    sel_centered = (sel_score - sel_mean) * valid
                modulation = 1.0 + self.ca_select_alpha * sel_centered
                effective_weight = scaled_delta * modulation
            else:
                modulated_delta = sel_score * scaled_delta
                if self.query_decoder_mode == 'select_then_aggregate_with_base':
                    effective_weight = base_weight.unsqueeze(0) + modulated_delta
                else:
                    effective_weight = modulated_delta
            decoded_hidden = torch.einsum('bnd,bln->bld', context_hidden, effective_weight)
            if (
                self.query_decoder_mode == 'select_then_aggregate_with_base'
                and base_bias is not None
            ):
                decoded_hidden = decoded_hidden + base_bias.view(1, -1, 1)
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode == 'f0_slot_context_hypernetwork':
            if self.slot_weight is None or self.slot_gate is None:
                raise RuntimeError("f0_slot_context_hypernetwork 模式缺少 slot weight/gate。")
            if context_mask is None:
                context_mask = torch.zeros(
                    context_hidden.shape[:2],
                    dtype=torch.bool,
                    device=context_hidden.device,
                )
            if context_aux_mask is None:
                context_aux_mask = torch.zeros_like(context_mask)
            context_aux_mask = context_aux_mask.bool() & ~context_mask.bool()

            target_context_mask = context_mask.bool() | context_aux_mask
            f0_hidden = self._f0_temporal_hidden(context_hidden, query_vec, base_weight, target_context_mask)

            slot_hidden = self._slot_context_summary(
                context_hidden=context_hidden,
                query_vec=query_vec,
                context_mask=context_mask.bool(),
                context_aux_mask=context_aux_mask,
                context_time=context_time,
                anchor_time=anchor_time,
            )
            slot_weight = self.query_decoder_delta_scale * self.slot_weight(query_vec)
            slot_delta = torch.einsum('bnsd,bns->bnd', slot_hidden, slot_weight)
            gate = torch.sigmoid(self.slot_gate(torch.cat([query_vec, f0_hidden, slot_delta], dim=-1)))
            decoded_hidden = f0_hidden + gate * slot_delta
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode in {'semantic_slot_hypernetwork', 'room_masked_semantic_slot_hypernetwork'}:
            if self.semantic_slot_weight is None:
                raise RuntimeError(f"{self.query_decoder_mode} 模式缺少 query-to-slot weight。")
            slot_key_mask = None
            if self.query_decoder_mode == 'room_masked_semantic_slot_hypernetwork':
                slot_key_mask = self._room_masked_slot_key_mask(
                    context_sensor=context_sensor,
                    context_mask=context_mask,
                    context_time=context_time,
                    anchor_time=anchor_time,
                )
            slot_hidden = self._semantic_slot_context_summary(
                context_hidden=context_hidden,
                context_sensor=context_sensor,
                context_mask=context_mask,
                context_time=context_time,
                anchor_time=anchor_time,
                slot_key_mask=slot_key_mask,
            )
            slot_weight = torch.softmax(self.semantic_slot_weight(query_vec), dim=-1)
            decoded_hidden = torch.einsum('bsd,bns->bnd', slot_hidden, slot_weight)
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode == 'metadata_attention_hypernetwork':
            if query_vec.size(1) != base_weight.size(0):
                raise ValueError(
                    f"query length {query_vec.size(1)} does not match TimeMixer pred_len {base_weight.size(0)}"
                )
            if context_hidden.size(1) != base_weight.size(1):
                raise ValueError(
                    f"context length {context_hidden.size(1)} does not match TimeMixer seq_len {base_weight.size(1)}"
                )
            temporal_weight = self._metadata_attention_temporal_weight(
                query_vec=query_vec,
                context_sensor=context_sensor,
                context_time=context_time,
                context_value=context_value,
                context_mask=context_mask,
                anchor_time=anchor_time,
            )
            decoded_hidden = torch.einsum('bld,bnl->bnd', context_hidden, temporal_weight)
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode == 'f0_aux_select_gated':
            if (
                self.ca_aux_gate is None
                or self.ca_select_q_proj is None
                or self.ca_select_k_proj is None
                or self.ca_select_bias is None
                or self.ca_query_norm is None
                or self.ca_context_norm is None
                or self.query_decoder_delta_weight is None
            ):
                raise RuntimeError("f0_aux_select_gated 模式缺少必要模块。")
            if context_mask is None:
                context_mask = torch.zeros(
                    context_hidden.shape[:2],
                    dtype=torch.bool,
                    device=context_hidden.device,
                )
            if context_aux_mask is None:
                context_aux_mask = torch.zeros_like(context_mask)
            context_aux_mask = context_aux_mask.bool() & ~context_mask.bool()

            target_context_mask = context_mask.bool() | context_aux_mask
            f0_hidden = self._f0_temporal_hidden(context_hidden, query_vec, base_weight, target_context_mask)

            q_proj = self.ca_select_q_proj(self.ca_query_norm(query_vec))
            k_proj = self.ca_select_k_proj(self.ca_context_norm(context_hidden))
            d_model = q_proj.size(-1)
            scores = torch.einsum('bld,bnd->bln', q_proj, k_proj) / (d_model ** 0.5)
            scores = scores + self.ca_select_bias
            aux_key_mask = context_mask.bool() | ~context_aux_mask
            scores = scores.masked_fill(aux_key_mask.unsqueeze(1), -1e9)
            aux_select = torch.sigmoid(scores)

            delta_weight = self.query_decoder_delta_scale * self.query_decoder_delta_weight(query_vec)
            aux_weight = aux_select * delta_weight
            aux_delta = torch.einsum('bnd,bln->bld', context_hidden, aux_weight)

            gate = torch.sigmoid(self.ca_aux_gate(torch.cat([query_vec, f0_hidden, aux_delta], dim=-1)))
            decoded_hidden = f0_hidden + gate * aux_delta
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode == 'f0_aux_attention_gated':
            if self.ca_aux_gate is None:
                raise RuntimeError("f0_aux_attention_gated 模式缺少 aux gate。")
            if context_mask is None:
                context_mask = torch.zeros(
                    context_hidden.shape[:2],
                    dtype=torch.bool,
                    device=context_hidden.device,
                )
            if context_aux_mask is None:
                context_aux_mask = torch.zeros_like(context_mask)
            context_aux_mask = context_aux_mask.bool() & ~context_mask.bool()
            target_context_mask = context_mask.bool() | context_aux_mask
            f0_hidden = self._f0_temporal_hidden(context_hidden, query_vec, base_weight, target_context_mask)

            aux_key_mask = context_mask.bool() | ~context_aux_mask
            no_aux = (~aux_key_mask).sum(dim=1) == 0
            safe_aux_key_mask = aux_key_mask.clone()
            if safe_aux_key_mask.size(1) > 0 and no_aux.any():
                safe_aux_key_mask[no_aux, 0] = False
            aux_hidden = self._cross_attention_temporal_hidden(
                context_hidden=context_hidden,
                query_vec=query_vec,
                context_mask=safe_aux_key_mask,
            )
            if no_aux.any():
                aux_hidden = aux_hidden.masked_fill(no_aux.view(-1, 1, 1), 0.0)
            gate = torch.sigmoid(self.ca_aux_gate(torch.cat([query_vec, f0_hidden, aux_hidden], dim=-1)))
            decoded_hidden = f0_hidden + gate * aux_hidden
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        if self.query_decoder_mode == 'free_temporal_weights':
            if self.free_temporal_delta_weight is None:
                raise RuntimeError("free_temporal_weights 模式缺少 free_temporal_delta_weight。")
            if self.free_temporal_delta_weight.shape != base_weight.shape:
                raise ValueError(
                    f"free delta_W shape {tuple(self.free_temporal_delta_weight.shape)} "
                    f"does not match TimeMixer temporal weight {tuple(base_weight.shape)}"
                )
            delta_weight = self.free_temporal_delta_weight.unsqueeze(0)
        elif self.query_decoder_mode == 'content_aware_temporal_weights':
            if self.content_aware_temporal_scorer is None:
                raise RuntimeError("content_aware_temporal_weights 模式缺少 scorer。")
            if query_vec.size(1) != base_weight.size(0):
                raise ValueError(
                    f"query length {query_vec.size(1)} does not match TimeMixer pred_len {base_weight.size(0)}"
                )
            if context_hidden.size(1) != base_weight.size(1):
                raise ValueError(
                    f"context length {context_hidden.size(1)} does not match TimeMixer seq_len {base_weight.size(1)}"
                )
            q = query_vec.unsqueeze(2).expand(-1, -1, context_hidden.size(1), -1)
            c = context_hidden.unsqueeze(1).expand(-1, query_vec.size(1), -1, -1)
            pair_features = torch.cat([q, c, q * c, q - c], dim=-1)
            scores = self.content_aware_temporal_scorer(pair_features).squeeze(-1)
            if context_mask is not None:
                scores = scores.masked_fill(context_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
            temporal_weight = torch.softmax(scores, dim=-1)
            decoded_hidden = torch.einsum('bld,bnl->bnd', context_hidden, temporal_weight)
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            return self.context_tower.denormalize_prediction(prediction)
        else:
            if query_vec.size(1) != base_weight.size(0):
                raise ValueError(
                    f"query length {query_vec.size(1)} does not match TimeMixer pred_len {base_weight.size(0)}"
                )
            delta_weight = self.query_decoder_delta_weight(query_vec)
        if context_hidden.size(1) != base_weight.size(1):
            raise ValueError(
                f"context length {context_hidden.size(1)} does not match TimeMixer seq_len {base_weight.size(1)}"
            )

        query_only_temporal_weight = self.query_decoder_mode == 'query_temporal_weights_only'
        if query_only_temporal_weight:
            temporal_weight = self.query_decoder_delta_scale * delta_weight
        else:
            temporal_weight = base_weight.unsqueeze(0) + self.query_decoder_delta_scale * delta_weight
        decoded_hidden = torch.einsum('bld,bnl->bnd', context_hidden, temporal_weight)
        if base_bias is not None and not query_only_temporal_weight:
            decoded_hidden = decoded_hidden + base_bias.view(1, -1, 1)
        prediction = self.context_tower.scale0_projection(decoded_hidden)
        return self.context_tower.denormalize_prediction(prediction)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.freeze_context:
            self.context_tower.eval()
        return self

    def forward(self, batch: dict) -> dict:
        """
        Args:
            batch: {
                'context_sensor': [B, L] 历史设备索引
                'context_value': [B, L, 1] 历史值
                'context_time': [B, L] 历史时间戳
                'context_mask': [B, L] 掩码 (可选)
                'query_sensor': [B, N] 目标设备索引
                'query_time': [B, N] 目标时间戳
            }

        Returns:
            {
                'prediction': [B, N, 1] 预测值
                'context_vec': [B, D] 上下文向量
                'context_hidden': [B, L, D] 历史 token 表示
                'query_vec': [B, N, D] 查询向量
                'interaction': [B, N, D] cross-attention 输出
            }
        """
        anchor_time = batch.get('anchor_time')
        if anchor_time is None:
            anchor_time = _infer_anchor_time(
                batch['context_time'],
                batch.get('context_mask'),
            )

        # 1. Context Tower: 编码历史
        if self.cfg.freeze_context:
            with torch.no_grad():
                context_outputs = self.context_tower(
                    batch['context_sensor'],
                    batch['context_value'],
                    batch['context_time'],
                    anchor_time=anchor_time,
                    key_padding_mask=batch.get('context_mask')
                )
        else:
            context_outputs = self.context_tower(
                batch['context_sensor'],
                batch['context_value'],
                batch['context_time'],
                anchor_time=anchor_time,
                key_padding_mask=batch.get('context_mask')
            )
        context_hidden = context_outputs['context_hidden']
        context_vec = context_outputs['context_vec']
        context_mask = context_outputs.get('context_mask')
        query_mask = batch.get('query_mask')

        if self.prediction_mode == 'mtan_direct':
            if 'query_sensor' not in batch or 'query_time' not in batch:
                raise KeyError("mtan_direct requires query_sensor and query_time in batch.")
            prediction = self.context_tower.mtan_direct_predict(
                context_outputs=context_outputs,
                query_sensor=batch['query_sensor'],
                query_time=batch['query_time'],
                anchor_time=anchor_time,
                query_padding_mask=query_mask,
            )
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': None,
                'interaction': None,
            }

        if self.prediction_mode == 'timemixer_direct':
            prediction = context_outputs.get('timemixer_predicted_steps')
            if prediction is None:
                raise RuntimeError("当前 context_backbone 未提供 timemixer_predicted_steps。")
            if query_mask is not None:
                # TimeMixer 输出固定 pred_len 个槽位；对齐到当前 batch 的 query 长度 N。
                # query_mode='first' 下槽位 i 对应第 i 个未来事件，直接按前 N 个对齐。
                n_query = query_mask.size(1)
                if prediction.size(1) >= n_query:
                    prediction = prediction[:, :n_query, :]
                else:
                    pad_len = n_query - prediction.size(1)
                    prediction = F.pad(prediction, (0, 0, 0, pad_len), value=0.0)
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': None,
                'interaction': None,
                'timemixer_predicted_steps': prediction,
            }

        if self.prediction_mode == 'context_head':
            if self.context_hidden_head is None or self.context_vector_head is None:
                raise RuntimeError("context_head 模式缺少对应的 prediction head。")
            if self.context_head_input == 'context_vec':
                prediction = self.context_vector_head(context_vec)
            else:
                prediction = self.context_hidden_head(context_hidden, context_mask)
            if str(self.cfg.dual_tower_output_denorm).lower() in {'true', '1', 'yes', 'timemixer'}:
                prediction = self.context_tower.denormalize_prediction(prediction)
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': None,
                'interaction': None,
            }

        if self.prediction_mode == 'query_decoder' and self.query_decoder_mode == 'free_temporal_weights':
            base_prediction = context_outputs.get('timemixer_predicted_steps')
            if base_prediction is None and self.cfg.context_backbone == 'tfmixer':
                base_prediction = context_hidden.new_zeros(context_hidden.size(0), self.cfg.pred_len, 1)
            if base_prediction is None:
                raise RuntimeError("query_decoder 需要 TimeMixer scale-0 baseline prediction。")
            prediction = self._query_conditioned_decoder(
                context_hidden=context_hidden,
                query_vec=context_hidden.new_empty(0),
                base_prediction=base_prediction,
                context_mask=context_mask,
                context_sensor=batch.get('context_sensor'),
                context_aux_mask=batch.get('context_aux_mask'),
                context_time=batch.get('context_time'),
                context_value=batch.get('context_value'),
                anchor_time=anchor_time,
            )
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': None,
                'interaction': None,
                'timemixer_predicted_steps': base_prediction,
            }

        # 2. Query Tower: 编码目标
        if 'query_sensor' not in batch:
            raise KeyError("batch 缺少 query_sensor，当前模型要求显式提供每个 query 对应的设备 ID。")

        query_sensor = batch['query_sensor']
        query_time = batch['query_time']

        query_vec = self.query_tower(
            query_sensor,
            query_time,
            anchor_time=anchor_time,
            query_padding_mask=query_mask,
            role_emb=self.query_role_emb,
        )  # [B, N, D]

        if self.prediction_mode == 'query_decoder':
            base_prediction = context_outputs.get('timemixer_predicted_steps')
            if base_prediction is None and self.cfg.context_backbone == 'tfmixer':
                base_prediction = context_hidden.new_zeros(context_hidden.size(0), query_vec.size(1), 1)
            if base_prediction is None:
                raise RuntimeError("query_decoder 需要 TimeMixer scale-0 baseline prediction。")
            prediction = self._query_conditioned_decoder(
                context_hidden=context_hidden,
                query_vec=query_vec,
                base_prediction=base_prediction,
                context_mask=context_mask,
                context_sensor=batch.get('context_sensor'),
                context_aux_mask=batch.get('context_aux_mask'),
                context_time=batch.get('context_time'),
                context_value=batch.get('context_value'),
                anchor_time=anchor_time,
            )
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': query_vec,
                'interaction': None,
                'timemixer_predicted_steps': base_prediction,
            }

        # 3. 交互层
        if self.context_role_emb is not None:
            context_hidden = context_hidden + self.context_role_emb
        if context_mask is not None:
            context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)
        if self.interaction_mode == 'cross_attention':
            interaction = self.interaction_layer(
                query_vec,
                context_hidden,
                context_mask=context_mask,
                query_padding_mask=query_mask,
            )  # [B, N, D]
        else:
            interaction = self.interaction_layer(
                query_vec,
                context_vec,
                query_padding_mask=query_mask,
            )  # [B, N, D]
        if self.head_mode == 'per_device':
            # 每个 query 用其设备对应的 head：先投影到所有设备，再按 query_sensor gather。
            all_dev = self.pred_head_per_device(interaction)  # [B, N, num_sensors]
            query_sensor = batch['query_sensor'].long().unsqueeze(-1)  # [B, N, 1]
            prediction = torch.gather(all_dev, -1, query_sensor)  # [B, N, 1]
        else:
            prediction = self.pred_head(interaction)  # [B, N, 1]
        if str(self.cfg.dual_tower_output_denorm).lower() in {'true', '1', 'yes', 'timemixer'}:
            prediction = self.context_tower.denormalize_prediction(prediction)

        if query_mask is not None:
            prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)

        return {
            'prediction': prediction,
            'context_vec': context_vec,
            'context_hidden': context_hidden,
            'query_vec': query_vec,
            'interaction': interaction,
        }

    def get_embedding(self, sensor_idx: torch.Tensor) -> torch.Tensor:
        """获取设备嵌入"""
        return self.device_embedding(sensor_idx)
