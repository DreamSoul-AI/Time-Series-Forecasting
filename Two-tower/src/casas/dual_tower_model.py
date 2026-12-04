"""
Dual-Tower Model: Context Tower (History Encoder) + Query Tower (Spatiotemporal Locator)
使用共享时间编码器 + Cross-Attention 进行 context/query 交互
"""

import math
import sys
import importlib
import importlib.util
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .tfmixer_backbone import EventTFMixerEncoder, TFMixerBackboneConfig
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
    time_feature_scale_mode: str = 'all_tokens'  # all_tokens | valid_tokens
    # Query MLP 参数
    query_mlp_layers: int = 2  # MLP 层数
    query_mlp_hidden: int = 64  # MLP 隐藏层维度
    context_backbone: str = 'legacy'  # legacy | timemixer_full | tfmixer_full
    timemixer_pred_len: int = 0  # 0 表示沿用 context_max_len，仅在 timemixer_full 下生效
    timemixer_denorm_mode: str = 'legacy'  # legacy | inverse_affine
    timemixer_internal_normalization: bool = True
    sample_device_normalization: bool = False
    last_strategy: str = "none"
    change_gate_probability: float = 0.5
    tfmixer_num_freqs: int = 32
    tfmixer_npatch: int = 16
    tfmixer_te_dim: int = 8
    tfmixer_nlayer: int = 2
    tfmixer_tf_layer: int = 2
    tfmixer_k: int = 8
    tfmixer_time_scale_sec: float = 21600.0
    tfmixer_add_device_embedding: bool = True
    use_device_embedding: bool = True
    device_embedding_mode: str = 'learned'  # learned | semantic
    timemixer_share_device_embedding: bool = False
    semantic_device_embedding_path: str = ''
    semantic_device_names: Optional[list[str]] = None
    use_time_embedding: bool = True
    use_role_embedding: bool = True
    query_tower_mode: str = 'auto'  # auto | mlp | identity | timemixer
    query_backbone: str = 'mlp'  # mlp | timemixer
    # --- Stage 2 query-tower upgrades (document sec. 4.3) ---
    time_rff_trainable: bool = False       # RFF frequencies become nn.Parameter
    query_use_delta_embedding: bool = False  # bucketized log-spaced Δt=(t_q - anchor) embedding
    query_delta_num_buckets: int = 16
    query_delta_max_sec: float = 1800.0
    query_self_attention_layers: int = 0   # self-attention among query tokens
    # --- E3: 中层检索注入（导师建议「cross-attention 想做在中间层」）---
    # 单向注入：query 流读 context，context 塔不读 query，保持 context 编码
    # query-independent，「一次编码、任意 query 复用」的 dual-tower 性质不被破坏。
    query_midlayer_injection: bool = False
    # --- F1: 中层双向交互 ---
    # True 时两塔逐层交错前向：共享一套 W_Q/W_K 打出 S [B,N,L]，
    # c→q 用 S（掩码 context_mask），q→c 用 S^T（掩码 query_mask）。
    # 只交换 TimeMixer scale-0；A_q 与 A_c 零初始化，out_proj 保持常规初始化
    # （E3a 已证双零初始化会造成梯度死锁）。默认关闭，E3a 路径不变。
    query_midlayer_bidirectional: bool = False
    # --- F1o: 预测读出的来源塔 ---
    # 'context'：沿用现状，prediction = context_tower.scale0_projection(decoded_hidden)，
    #   query_vec 只经由注意力权重影响输出。
    # 'query_additive'：额外加一路 query_tower_output_head(query_vec)，末层零初始化，
    #   step-0 与 'context' 逐位相同，用于检验 query 表征是否含权重通道表达不了的信息。
    query_output_tower: str = 'context'  # context | query_additive
    # --- Stage 2/3 interaction upgrades (document sec. 4.4 / scheme B) ---
    interaction_layers: int = 1            # stacked Q<-C cross-attention blocks
    interaction_gated_residual: bool = False  # g=sigmoid(Wg[Q||Q~]); Q'=LN(Q+g*Q~)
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
    attention_key_source: str = 'auto'  # auto | metadata | metadata_value | context_hidden
    metadata_attn_use_value: bool = False
    metadata_attn_concat_query: bool = False
    metadata_attn_direct_score: bool = False
    metadata_attn_score_transform: str = 'softmax'  # softmax | masked_zscore
    # E2 分解阶梯开关：False 时去掉 L×L 序列维零初始化线性层，权重直接用归一化后的分数。
    metadata_attn_use_seq_mixing: bool = True
    # 仅在 use_seq_mixing=False 时生效：权重乘以 tanh(α)（α 零初始化），
    # 保留零初始化冷启动性质，用于把「序列维混合」与「训练稳定性」分离。
    metadata_attn_zero_init_gate: bool = False
    query_decoder_head_mode: str = 'linear'  # linear | mlp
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

    # 依次尝试：本仓库自带（parents[2]/src）→ 原布局（parents[3]/src）。仓库根目录的 src/ 是旧版本，不能优先。
    candidate_roots = [
        Path(__file__).resolve().parents[2],
        Path(__file__).resolve().parents[3],
    ]
    src_dir = None
    timemixer_path = None
    for root in candidate_roots:
        candidate = root / 'src' / 'model' / 'timemixer.py'
        if candidate.exists():
            src_dir = root / 'src'
            timemixer_path = candidate
            break
    if timemixer_path is None:
        raise FileNotFoundError(
            f"TimeMixer backbone not found in: {[str(r / 'src' / 'model' / 'timemixer.py') for r in candidate_roots]}"
        )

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
    timestamps = timestamps.to(dtype=torch.float64)
    if key_padding_mask is not None:
        valid = ~key_padding_mask.bool()
        masked_ts = timestamps.masked_fill(~valid, float("-inf"))
        anchor_time = masked_ts.max(dim=1).values
        return torch.where(torch.isfinite(anchor_time), anchor_time, torch.zeros_like(anchor_time))
    return timestamps.max(dim=1).values


def _age_seconds(anchor_time: torch.Tensor, timestamps: torch.Tensor) -> torch.Tensor:
    anchor = anchor_time.to(device=timestamps.device, dtype=torch.float64).view(-1, 1)
    ts = timestamps.to(dtype=torch.float64)
    return (anchor - ts).clamp_min(0.0).to(dtype=torch.float32)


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


def _resolve_query_tower_mode(
    mode: str,
    query_mlp_layers: int,
    query_backbone: str = 'mlp',
) -> str:
    resolved = str(mode or 'auto').lower()
    backbone = str(query_backbone or 'mlp').lower()
    if resolved == 'auto':
        if backbone == 'timemixer':
            resolved = 'timemixer'
        else:
            resolved = 'identity' if query_mlp_layers <= 0 else 'mlp'
    if resolved not in {'mlp', 'identity', 'timemixer'}:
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
    if resolved not in {'interaction_head', 'timemixer_direct', 'context_head', 'query_decoder'}:
        raise ValueError(f'Unsupported prediction_mode: {mode}')
    return resolved


def _resolve_query_output_tower(tower: str) -> str:
    resolved = str(tower or 'context').lower()
    if resolved not in {'context', 'query_additive'}:
        raise ValueError(f'Unsupported query_output_tower: {tower}')
    return resolved


def _resolve_attention_key_source(source: str, metadata_attn_use_value: bool) -> str:
    resolved = str(source or 'auto').strip().lower()
    aliases = {
        'auto': 'auto',
        'metadata': 'metadata',
        'metadata_value': 'metadata_value',
        'metadata+value': 'metadata_value',
        'context_hidden': 'context_hidden',
        'hidden': 'context_hidden',
    }
    if resolved not in aliases:
        raise ValueError(
            "attention_key_source must be one of "
            "auto/metadata/metadata_value/context_hidden"
        )
    resolved = aliases[resolved]
    if resolved == 'auto':
        return 'metadata_value' if metadata_attn_use_value else 'metadata'
    return resolved


def _resolve_attention_score_transform(transform: str) -> str:
    resolved = str(transform or 'softmax').strip().lower()
    aliases = {
        'softmax': 'softmax',
        'masked_zscore': 'masked_zscore',
        'zscore': 'masked_zscore',
        'normalize': 'masked_zscore',
        'normalization': 'masked_zscore',
    }
    if resolved not in aliases:
        raise ValueError(
            "metadata_attn_score_transform must be softmax or masked_zscore"
        )
    return aliases[resolved]


def _masked_score_zscore(
    scores: torch.Tensor,
    context_mask: Optional[torch.Tensor],
    affine_norm: nn.LayerNorm,
) -> torch.Tensor:
    """Normalize valid attention scores over context positions."""
    if context_mask is None:
        valid = torch.ones(
            scores.size(0),
            scores.size(-1),
            dtype=torch.bool,
            device=scores.device,
        )
    else:
        valid = ~context_mask.bool()

    valid_float = valid.to(dtype=scores.dtype).unsqueeze(1)
    count = valid_float.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (scores * valid_float).sum(dim=-1, keepdim=True) / count
    centered = (scores - mean) * valid_float
    variance = centered.square().sum(dim=-1, keepdim=True) / count
    normalized = centered * torch.rsqrt(variance + affine_norm.eps)

    if affine_norm.elementwise_affine:
        normalized = normalized * affine_norm.weight + affine_norm.bias
    return normalized.masked_fill(~valid.unsqueeze(1), 0.0)


def _resolve_context_head_input(mode: str) -> str:
    resolved = str(mode or 'context_hidden').lower()
    if resolved not in {'context_hidden', 'context_vec'}:
        raise ValueError(f'Unsupported context_head_input: {mode}')
    return resolved


def _decoder_context_len(cfg: DualTowerConfig) -> int:
    if str(cfg.context_backbone).lower() == 'tfmixer_full':
        return int(cfg.num_sensors)
    return int(cfg.context_max_len)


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
    def __init__(
        self,
        num_sensors: int,
        d_model: int,
        enabled: bool = True,
        mode: str = 'learned',
        semantic_embedding_path: str = '',
        sensor_names: Optional[list[str]] = None,
    ):
        super().__init__()
        self.num_embeddings = int(num_sensors)
        self.enabled = bool(enabled)
        self.mode = str(mode or 'learned').strip().lower()
        if self.mode not in {'learned', 'semantic'}:
            raise ValueError(
                f"device_embedding_mode must be learned or semantic, got {mode!r}"
            )

        self.embedding = None
        self.semantic_projection = None
        self.semantic_norm = None
        if self.mode == 'learned':
            self.embedding = nn.Embedding(self.num_embeddings, d_model)
            return

        if not semantic_embedding_path:
            raise ValueError(
                "semantic_device_embedding_path is required when "
                "device_embedding_mode='semantic'"
            )
        if sensor_names is None:
            raise ValueError(
                "semantic_device_names are required to align semantic vectors "
                "with the dataset sensor vocabulary"
            )
        sensor_names = [str(name) for name in sensor_names]
        if len(sensor_names) != self.num_embeddings:
            raise ValueError(
                f"Expected {self.num_embeddings} semantic_device_names, "
                f"got {len(sensor_names)}"
            )

        archive_path = Path(semantic_embedding_path).expanduser().resolve()
        if not archive_path.exists():
            raise FileNotFoundError(f"Semantic device embedding file not found: {archive_path}")
        with np.load(archive_path, allow_pickle=False) as archive:
            if 'sensor_names' not in archive or 'embeddings' not in archive:
                raise ValueError(
                    f"{archive_path} must contain sensor_names and embeddings"
                )
            archive_names = [str(name) for name in archive['sensor_names'].tolist()]
            archive_vectors = np.asarray(archive['embeddings'], dtype=np.float32)
        if archive_vectors.ndim != 2 or archive_vectors.shape[0] != len(archive_names):
            raise ValueError(
                f"Invalid semantic embedding shape {archive_vectors.shape} for "
                f"{len(archive_names)} sensor names"
            )
        if not np.isfinite(archive_vectors).all():
            raise ValueError(f"Semantic embeddings contain non-finite values: {archive_path}")
        if len(archive_names) != len(set(archive_names)):
            raise ValueError(f"Semantic embedding file contains duplicate sensor names: {archive_path}")

        archive_index = {name: idx for idx, name in enumerate(archive_names)}
        missing = [name for name in sensor_names if name not in archive_index]
        if missing:
            raise ValueError(
                f"Semantic embedding file is missing dataset sensors: {missing}"
            )
        aligned_vectors = archive_vectors[[archive_index[name] for name in sensor_names]]
        self.register_buffer(
            'semantic_embeddings',
            torch.from_numpy(aligned_vectors.copy()),
            persistent=True,
        )
        self.semantic_projection = nn.Linear(archive_vectors.shape[1], d_model, bias=False)
        self.semantic_norm = nn.LayerNorm(d_model)

    @property
    def is_semantic(self) -> bool:
        return self.mode == 'semantic'

    def forward(self, sensor_idx: torch.Tensor) -> torch.Tensor:
        """sensor_idx: [B, N]"""
        if self.mode == 'learned':
            if self.embedding is None:
                raise RuntimeError("Learned device embedding table is not initialized")
            embedded = self.embedding(sensor_idx)
        else:
            if self.semantic_projection is None or self.semantic_norm is None:
                raise RuntimeError("Semantic device embedding projection is not initialized")
            raw = F.embedding(sensor_idx, self.semantic_embeddings)
            embedded = self.semantic_norm(self.semantic_projection(raw))
        if not self.enabled:
            return torch.zeros_like(embedded)
        return embedded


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

    def _downsample(self, x: torch.Tensor, valid: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """stride-2 下采样。valid 为 [B, L, 1] float（1=有效）时做 mask-aware 平均。"""
        if valid is None:
            pooled = F.avg_pool1d(x.permute(0, 2, 1), kernel_size=2, stride=2).permute(0, 2, 1)
            return pooled, None
        x_sum = F.avg_pool1d((x * valid).permute(0, 2, 1), kernel_size=2, stride=2) * 2
        v_sum = F.avg_pool1d(valid.permute(0, 2, 1), kernel_size=2, stride=2) * 2
        pooled = x_sum / v_sum.clamp(min=1.0)
        pooled = pooled.masked_fill(v_sum.expand_as(pooled) == 0, 0.0)
        return pooled.permute(0, 2, 1), (v_sum > 0).float().permute(0, 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: [B, L, D]
        key_padding_mask: [B, L] True=padding
        """
        B, L, D = x.shape
        valid = None
        if key_padding_mask is not None:
            valid = (~key_padding_mask.bool()).unsqueeze(-1).to(dtype=x.dtype)
            x = x * valid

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
        valid_curr = valid
        for i in range(3):  # 3个尺度
            if i > 0:
                x_curr, valid_curr = self._downsample(x_curr, valid_curr)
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
            out = season_out + trend_out
        else:
            # 季节性和趋势混合
            mixed = season_gate * season_mixed + trend_gate * trend_mixed
            out = x + mixed
        if valid is not None:
            out = out * valid
        return out


class TimeMixerContextBackbone(nn.Module):
    """直接使用 TimeMixer 完整模型作为 context 编码 backbone。"""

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
        denorm_mode = str(cfg.timemixer_denorm_mode or 'legacy').strip().lower()
        if denorm_mode not in {'legacy', 'inverse_affine'}:
            raise ValueError(
                "timemixer_denorm_mode must be 'legacy' or 'inverse_affine'"
            )
        for normalize_layer in self.timemixer.normalize_layers:
            normalize_layer.denorm_mode = denorm_mode
            normalize_layer.enabled = bool(cfg.timemixer_internal_normalization)
            if not normalize_layer.enabled:
                normalize_layer.requires_grad_(False)
        self.timemixer.use_device_embedding = bool(cfg.use_device_embedding)
        self.use_shared_device_embedding = bool(
            device_embedding.is_semantic or cfg.timemixer_share_device_embedding
        )
        if self.use_shared_device_embedding:
            # External token embeddings replace TimeMixer's private ID table.
            self.timemixer.device_embedding.requires_grad_(False)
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
        encoder_block_hook=None,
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
        if self.use_shared_device_embedding and self.cfg.use_device_embedding:
            shared_device_emb = self.device_embedding(sensor_ids)
            timemixer_input['device_emb'] = shared_device_emb
            # TimeMixer.forward 认的键是 sensor_embeddings；只传 device_emb
            # 时会回退到内部 ID 表，语义向量进不了 context 塔（G1 会静默失效）。
            timemixer_input['sensor_embeddings'] = shared_device_emb
        if self.cfg.timemixer_decoder_scales is not None:
            timemixer_input['decoder_scale_indices'] = self.cfg.timemixer_decoder_scales
        if self.cfg.timemixer_decoder_projection_order is not None:
            timemixer_input['decoder_projection_order'] = self.cfg.timemixer_decoder_projection_order
        if encoder_block_hook is not None:
            timemixer_input['encoder_block_hook'] = encoder_block_hook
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
    """Use a TFMixer-style encoder as a device-token context backbone."""

    def __init__(
        self,
        cfg: DualTowerConfig,
        device_embedding: SharedDeviceEmbedding,
    ):
        super().__init__()
        self.cfg = cfg
        self.device_embedding = device_embedding
        self.num_sensors = int(cfg.num_sensors)
        self.time_scale_sec = float(cfg.tfmixer_time_scale_sec or 0.0)
        self.add_device_embedding = bool(cfg.tfmixer_add_device_embedding)
        self.encoder = EventTFMixerEncoder(
            TFMixerBackboneConfig(
                d_model=cfg.d_model,
                num_sensors=self.num_sensors,
                dropout=cfg.dropout,
                num_freqs=int(cfg.tfmixer_num_freqs),
                n_patch=int(cfg.tfmixer_npatch),
                te_dim=int(cfg.tfmixer_te_dim),
                n_layer=int(cfg.tfmixer_nlayer),
                tf_layer=int(cfg.tfmixer_tf_layer),
                k_tokens=int(cfg.tfmixer_k),
            )
        )

    def _relative_time_mark(
        self,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        timestamps64 = timestamps.to(dtype=torch.float64)
        if anchor_time is None:
            anchor_time = _infer_anchor_time(timestamps64, key_padding_mask)
        anchor = anchor_time.to(device=timestamps.device, dtype=torch.float64).view(-1, 1)
        rel = timestamps64 - anchor
        if self.time_scale_sec > 0:
            rel = rel / self.time_scale_sec
        else:
            if key_padding_mask is not None:
                valid = ~key_padding_mask.bool()
                rel_abs = rel.abs().masked_fill(~valid, 0.0)
            else:
                rel_abs = rel.abs()
            rel = rel / rel_abs.amax(dim=1, keepdim=True).clamp(min=1.0)
        if key_padding_mask is not None:
            rel = rel.masked_fill(key_padding_mask.bool(), 0.0)
        return rel.to(dtype=torch.float32).unsqueeze(-1)

    def _build_sparse_inputs(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, seq_len = sensor_idx.shape
        device = sensor_idx.device
        dtype = values.dtype
        if key_padding_mask is None:
            valid = torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
        else:
            valid = ~key_padding_mask.bool()

        safe_sensor = sensor_idx.long().clamp(min=0, max=self.num_sensors - 1)
        x = values.new_zeros(batch_size, seq_len, self.num_sensors)
        x_mask = values.new_zeros(batch_size, seq_len, self.num_sensors)
        scatter_index = safe_sensor.unsqueeze(-1)
        x.scatter_(2, scatter_index, values.float())
        x_mask.scatter_(2, scatter_index, valid.to(dtype).unsqueeze(-1))
        x = x * x_mask
        x_mark = self._relative_time_mark(timestamps, anchor_time, key_padding_mask)

        device_valid = x_mask.sum(dim=1) > 0
        count = x_mask.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        device_value = (x * x_mask).sum(dim=1).unsqueeze(-1) / count
        return x, x_mark, x_mask, device_valid, device_value

    def forward(
        self,
        sensor_idx: torch.Tensor,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        x, x_mark, x_mask, device_valid, device_value = self._build_sparse_inputs(
            sensor_idx=sensor_idx,
            values=values,
            timestamps=timestamps,
            anchor_time=anchor_time,
            key_padding_mask=key_padding_mask,
        )
        context_hidden = self.encoder(x=x, x_mark=x_mark, x_mask=x_mask)
        batch_size = sensor_idx.size(0)
        context_sensor = torch.arange(
            self.num_sensors,
            device=sensor_idx.device,
            dtype=torch.long,
        ).unsqueeze(0).expand(batch_size, -1)
        context_mask = ~device_valid
        if self.add_device_embedding:
            context_hidden = context_hidden + self.device_embedding(context_sensor)
        context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)

        valid = (~context_mask).to(context_hidden.dtype).unsqueeze(-1)
        context_vec = context_hidden.sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return {
            'context_hidden': context_hidden,
            'context_vec': context_vec,
            'context_mask': context_mask,
            'context_token_sensor': context_sensor,
            'context_token_time': None,
            'context_token_value': device_value,
        }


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
            self.timemixer_backbone = TimeMixerContextBackbone(
                cfg,
                device_embedding,
                time_encoder,
            )
            if cfg.context_pretrained_ckpt:
                _load_context_state_dict(self, cfg.context_pretrained_ckpt)
            if cfg.freeze_context:
                _freeze_module(self)
            return
        if self.context_backbone == 'tfmixer_full':
            self.tfmixer_backbone = TFMixerContextBackbone(cfg, device_embedding)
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
        key_padding_mask: Optional[torch.Tensor] = None,
        encoder_block_hook=None,
    ) -> dict:
        """
        Args:
            sensor_idx: [B, L] 设备索引
            values: [B, L, 1] 传感器值
            timestamps: [B, L] 时间戳 (秒)
            key_padding_mask: [B, L] 填充掩码
            encoder_block_hook: 可选，PDM block 间的塔间交互回调（仅 timemixer_full）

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
                encoder_block_hook=encoder_block_hook,
            )
        if encoder_block_hook is not None:
            raise RuntimeError(
                'encoder_block_hook 仅支持 context_backbone=timemixer_full，'
                f'当前为 {self.context_backbone}。'
            )
        if self.context_backbone == 'tfmixer_full':
            return self.tfmixer_backbone(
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

    def denormalize_prediction(self, prediction: torch.Tensor) -> torch.Tensor:
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("TimeMixer denorm is only available with context_backbone='timemixer_full'.")
        return self.timemixer_backbone.denormalize_prediction(prediction)

    def scale0_projection(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("TimeMixer scale-0 projection is only available with context_backbone='timemixer_full'.")
        return self.timemixer_backbone.scale0_projection(hidden)

    def scale0_temporal_weight(self) -> torch.Tensor:
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("TimeMixer scale-0 temporal weights are only available with context_backbone='timemixer_full'.")
        return self.timemixer_backbone.scale0_temporal_weight()

    def scale0_temporal_bias(self) -> Optional[torch.Tensor]:
        if self.context_backbone != 'timemixer_full':
            raise RuntimeError("TimeMixer scale-0 temporal bias is only available with context_backbone='timemixer_full'.")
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
            getattr(cfg, 'query_backbone', 'mlp'),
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
        elif self.query_tower_mode == 'timemixer':
            # E1: 用 TimeMixer 风格的 PDM 块替换残差 MLP；输入仍是 E(d)+φ(t)。
            num_blocks = max(1, cfg.query_mlp_layers)
            self.query_blocks = nn.ModuleList([
                PastDecomposableMixingBlock(
                    d_model=cfg.d_model,
                    moving_avg=cfg.moving_avg,
                    channel_independence=cfg.channel_independence,
                )
                for _ in range(num_blocks)
            ])
            self.output_norm = nn.LayerNorm(cfg.d_model)
        else:
            self.query_blocks = nn.ModuleList()
            self.output_norm = None

        # Δt (query horizon) bucket embedding: log-spaced buckets over (0, query_delta_max_sec]
        if bool(cfg.query_use_delta_embedding):
            num_buckets = max(2, int(cfg.query_delta_num_buckets))
            max_sec = max(1.0, float(cfg.query_delta_max_sec))
            boundaries = torch.expm1(
                torch.linspace(0.0, math.log1p(max_sec), num_buckets)
            )[1:-1]
            self.register_buffer('delta_bucket_boundaries', boundaries)
            self.delta_embedding = nn.Embedding(num_buckets, cfg.d_model)
            nn.init.normal_(self.delta_embedding.weight, mean=0.0, std=0.02)
        else:
            self.delta_bucket_boundaries = None
            self.delta_embedding = None

        # E3: 每个 query block 之后插一层中层检索注入（读 context 最终层 H）
        if bool(getattr(cfg, 'query_midlayer_injection', False)):
            if self.query_tower_mode not in {'mlp', 'timemixer'}:
                raise ValueError(
                    'query_midlayer_injection 需要 query_tower_mode 为 mlp 或 timemixer，'
                    f'当前为 {self.query_tower_mode!r}'
                )
            self.midlayer_injections = nn.ModuleList([
                MidLayerRetrievalInjection(
                    d_model=cfg.d_model,
                    context_len=cfg.context_max_len,
                    delta_scale=cfg.query_decoder_delta_scale,
                )
                for _ in range(len(self.query_blocks))
            ])
        else:
            self.midlayer_injections = None

        # Self-attention among query tokens (document sec. 4.3)
        num_sa_layers = max(0, int(cfg.query_self_attention_layers))
        self.self_attention_blocks = nn.ModuleList([
            QuerySelfAttentionBlock(
                d_model=cfg.d_model,
                num_heads=cfg.attention_heads,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )
            for _ in range(num_sa_layers)
        ])

    def embed_queries(
        self,
        sensor_idx: torch.Tensor,
        query_times: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
        role_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """设备 + 时间（+ 可选 Δt / role）嵌入，不含任何 PDM/MLP block。

        F1 交错前向在 context 塔开跑之前就要拿到 query 初值，故把这段从
        forward 里拆出来。数值路径与原先 forward 前半段完全相同。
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
        if self.delta_embedding is not None and anchor_time is not None:
            anchor64 = anchor_time.to(device=query_times.device, dtype=torch.float64)
            if anchor64.dim() == 0:
                anchor64 = anchor64.unsqueeze(0)
            delta_sec = (query_times.to(torch.float64) - anchor64.view(-1, 1)).clamp(min=0.0)
            buckets = torch.bucketize(
                delta_sec.to(torch.float32).contiguous(),
                self.delta_bucket_boundaries,
            )
            buckets = buckets.clamp(max=self.delta_embedding.num_embeddings - 1)
            query_vec = query_vec + self.delta_embedding(buckets)
        if role_emb is not None:
            query_vec = query_vec + role_emb
        return query_vec

    def apply_block(
        self,
        idx: int,
        query_vec: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """跑第 idx 个 query block，不含中层注入。F1 交错前向前进一步用。"""
        block = self.query_blocks[idx]
        if self.query_tower_mode == 'mlp':
            return block(query_vec)
        if self.query_tower_mode == 'timemixer':
            return block(query_vec, key_padding_mask=query_padding_mask)
        raise RuntimeError(
            f'apply_block 仅支持 mlp/timemixer query 塔，当前为 {self.query_tower_mode!r}'
        )

    def finalize_queries(
        self,
        query_vec: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.output_norm is not None:
            query_vec = self.output_norm(query_vec)
        for sa_block in self.self_attention_blocks:
            query_vec = sa_block(query_vec, query_padding_mask=query_padding_mask)
        if query_padding_mask is not None:
            query_vec = query_vec.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return query_vec

    def forward(
        self,
        sensor_idx: torch.Tensor,
        query_times: torch.Tensor,
        anchor_time: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
        role_emb: Optional[torch.Tensor] = None,
        context_hidden: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            sensor_idx: [B, N] 目标设备索引
            query_times: [B, N] 目标时间戳 (秒)
            context_hidden: [B, L, D] 仅 E3 中层注入需要；其余模式忽略

        Returns:
            query_vec: [B, N, D] 查询向量
        """
        query_vec = self.embed_queries(
            sensor_idx,
            query_times,
            anchor_time=anchor_time,
            query_padding_mask=query_padding_mask,
            role_emb=role_emb,
        )
        if self.midlayer_injections is not None and context_hidden is None:
            raise RuntimeError(
                'query_midlayer_injection 已启用，但 QueryTower 未收到 context_hidden。'
            )
        if self.query_tower_mode in {'mlp', 'timemixer'}:
            for idx in range(len(self.query_blocks)):
                query_vec = self.apply_block(idx, query_vec, query_padding_mask)
                if self.midlayer_injections is not None:
                    query_vec = self.midlayer_injections[idx](
                        query_vec, context_hidden, context_mask, query_padding_mask
                    )
        return self.finalize_queries(query_vec, query_padding_mask)


class MidLayerRetrievalInjection(nn.Module):
    """E3：在 Query 塔层间注入检索信号，使用 MAHV 原语而非标准 softmax cross-attention。

    §7.2 的归因显示 MAHV 相对标准 CA 的优势来自三个机制：masked z-score 可负权
    (+0.048)、序列维再混合 (+0.027)、零初始化冷启动 (+0.017)。若中层注入直接用
    softmax MHA，等于把 M2 的原语搬到中间层，「交互位置」与「检索原语」两个因素
    混在一起，跑出的空结果无法归因。此处保留三机制，使 E3 相对 E1 的唯一变量
    是**交互位置**。

    Key/Value 均取自 context_hidden：§7.2 已证元信息 Key 与内容 Key 差 0.0008
    （噪声内），用内容可让本模块自包含，无需把 context 元信息透传进 Query 塔。

    零初始化：仅由 seq_mixing 的零权重提供，**不再叠加零初始化标量门**。二者同时
    为零会使梯度互相归零——$\\partial L/\\partial A \\propto \\tanh(g)=0$ 且
    $\\partial L/\\partial g \\propto P(W H)=0$——模块将永久静默。当前形式下
    输出对 $A$ 是线性的，step-0 等价于纯 Query 塔且梯度非零。
    """

    def __init__(
        self,
        d_model: int,
        context_len: int,
        delta_scale: float,
    ):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.score_norm = nn.LayerNorm(context_len)
        # 只有 seq_mixing 零初始化。out_proj 必须保持常规初始化，否则
        # ∂L/∂A ∝ out_proj = 0 与 ∂L/∂out_proj ∝ W·H = 0 同时成立，模块永久静默。
        self.seq_mixing = nn.Linear(context_len, context_len, bias=False)
        nn.init.zeros_(self.seq_mixing.weight)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.delta_scale = float(delta_scale)

    def forward(
        self,
        query_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self.q_proj(query_hidden)
        k = self.k_proj(context_hidden)
        scores = torch.einsum('bnd,bld->bnl', q, k) / (q.size(-1) ** 0.5)
        z = _masked_score_zscore(scores, context_mask, self.score_norm)
        weight = self.delta_scale * self.seq_mixing(z)
        retrieved = torch.einsum('bnl,bld->bnd', weight, context_hidden)
        out = query_hidden + self.out_proj(retrieved)
        if query_padding_mask is not None:
            out = out.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return out


class BidirectionalMidLayerInjection(nn.Module):
    """F1：共享打分矩阵的中层双向注入。

    一套 W_Q / W_K 打出 S [B, N, L]：
      c→q:  weight_q = λ A_q zscore_over_L(S)，掩码用 context_mask
      q→c:  weight_c = λ A_c zscore_over_N(S^T)，掩码用 query_mask

    A_q、A_c 零初始化，两个 out_proj 保持常规初始化——E3a 已证若 out_proj
    也置零，∂L/∂A 与 ∂L/∂out_proj 互相归零，模块永久静默。
    只交换 TimeMixer scale-0；粗尺度不参与。
    """

    def __init__(
        self,
        d_model: int,
        context_len: int,
        query_len: int,
        delta_scale: float,
    ):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.score_norm_q = nn.LayerNorm(context_len)
        self.score_norm_c = nn.LayerNorm(query_len)
        self.seq_mixing_q = nn.Linear(context_len, context_len, bias=False)
        self.seq_mixing_c = nn.Linear(query_len, query_len, bias=False)
        nn.init.zeros_(self.seq_mixing_q.weight)
        nn.init.zeros_(self.seq_mixing_c.weight)
        self.out_proj_q = nn.Linear(d_model, d_model, bias=False)
        self.out_proj_c = nn.Linear(d_model, d_model, bias=False)
        self.delta_scale = float(delta_scale)

    def forward(
        self,
        query_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(query_hidden)
        k = self.k_proj(context_hidden)
        scores = torch.einsum('bnd,bld->bnl', q, k) / (q.size(-1) ** 0.5)

        z_q = _masked_score_zscore(scores, context_mask, self.score_norm_q)
        weight_q = self.delta_scale * self.seq_mixing_q(z_q)
        retrieved_q = torch.einsum('bnl,bld->bnd', weight_q, context_hidden)
        query_out = query_hidden + self.out_proj_q(retrieved_q)

        scores_t = scores.transpose(1, 2)
        z_c = _masked_score_zscore(scores_t, query_padding_mask, self.score_norm_c)
        weight_c = self.delta_scale * self.seq_mixing_c(z_c)
        retrieved_c = torch.einsum('bln,bnd->bld', weight_c, query_hidden)
        context_out = context_hidden + self.out_proj_c(retrieved_c)

        if query_padding_mask is not None:
            query_out = query_out.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        if context_mask is not None:
            context_out = context_out.masked_fill(context_mask.unsqueeze(-1), 0.0)
        return query_out, context_out


class CrossAttentionInteraction(nn.Module):
    """Cross-attention 交互：query attend 到 context hidden。"""
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        hidden_dim: int,
        dropout: float,
        gated_residual: bool = False,
    ):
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
        self.gated_residual = bool(gated_residual)
        if self.gated_residual:
            # Document sec. 4.4: g = sigmoid(Wg [Q || Q~] + bg); Q' = LN(Q + g * Q~)
            self.gate_proj = nn.Linear(2 * d_model, d_model)
            nn.init.zeros_(self.gate_proj.bias)
        else:
            self.gate_proj = None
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
        if self.gate_proj is not None:
            gate = torch.sigmoid(
                self.gate_proj(torch.cat([query_tokens, attn_out], dim=-1))
            )
            hidden = query_tokens + self.dropout(gate * attn_out)
        else:
            hidden = query_tokens + self.dropout(attn_out)
        hidden = self.ffn_block(hidden)
        hidden = self.output_norm(hidden)
        if query_padding_mask is not None:
            hidden = hidden.masked_fill(query_padding_mask.unsqueeze(-1), 0.0)
        return hidden


class QuerySelfAttentionBlock(nn.Module):
    """Query token 间的 self-attention（文档 4.3：建模 horizon/设备间一致性）。"""

    def __init__(self, d_model: int, num_heads: int, hidden_dim: int, dropout: float):
        super().__init__()
        resolved_heads = _resolve_attention_heads(d_model, num_heads)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=resolved_heads,
            dropout=dropout,
            batch_first=True,
        )
        nn.init.normal_(self.attn.out_proj.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.attn.out_proj.bias)
        self.dropout = nn.Dropout(dropout)
        self.ffn_block = ResidualFeedForwardBlock(d_model, hidden_dim, dropout)

    def forward(
        self,
        query_tokens: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        normed = self.norm(query_tokens)
        key_mask = None
        if query_padding_mask is not None:
            key_mask = query_padding_mask.bool()
            # MultiheadAttention cannot consume a row whose every key is masked.
            no_valid = key_mask.all(dim=1)
            if no_valid.any():
                key_mask = key_mask.clone()
                key_mask[no_valid, 0] = False
        attn_out, _ = self.attn(
            query=normed,
            key=normed,
            value=normed,
            key_padding_mask=key_mask,
            need_weights=False,
        )
        hidden = query_tokens + self.dropout(attn_out)
        hidden = self.ffn_block(hidden)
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
            d_model=cfg.d_model,
            enabled=cfg.use_device_embedding,
            mode=cfg.device_embedding_mode,
            semantic_embedding_path=cfg.semantic_device_embedding_path,
            sensor_names=cfg.semantic_device_names,
        )

        # 共享时间编码器：context/query 统一使用同一套时间语义。
        self.time_encoder = TimeFeatureEncoder(
            TimeFeatureConfig(
                d_model=cfg.d_model,
                rff_dim=cfg.rff_dim,
                rff_scale=cfg.rff_scale,
                trainable_rff=cfg.time_rff_trainable,
                scale_mode=cfg.time_feature_scale_mode,
                mlp_hidden_dim=max(cfg.d_model, cfg.query_mlp_hidden),
                enabled=cfg.use_time_embedding,
            )
        )

        # 两个 Tower
        self.context_tower = ContextTower(cfg, self.device_embedding, self.time_encoder)
        self.query_tower = QueryTower(cfg, self.device_embedding, self.time_encoder)
        self.prediction_mode = _resolve_prediction_mode(cfg.prediction_mode)
        self.query_output_tower = _resolve_query_output_tower(cfg.query_output_tower)
        self.query_midlayer_bidirectional = bool(cfg.query_midlayer_bidirectional)
        if self.query_midlayer_bidirectional:
            if not bool(cfg.query_midlayer_injection):
                raise ValueError(
                    'query_midlayer_bidirectional 需要 query_midlayer_injection=True'
                )
            if self.query_tower.query_tower_mode not in {'mlp', 'timemixer'}:
                raise ValueError(
                    'query_midlayer_bidirectional 需要 query_tower_mode 为 mlp 或 timemixer，'
                    f'当前为 {self.query_tower.query_tower_mode!r}'
                )
            n_query = len(self.query_tower.query_blocks)
            n_ctx = int(cfg.context_layers)
            if n_query != n_ctx:
                raise ValueError(
                    'query_midlayer_bidirectional 要求两塔层数相等，'
                    f'query={n_query} context={n_ctx}'
                )
            if bool(cfg.freeze_context):
                raise ValueError(
                    'query_midlayer_bidirectional 不能与 freeze_context 同时开启：'
                    '交错前向的 hook 在 context 塔内部，no_grad 会切断 query 侧梯度。'
                )
            self.bidirectional_injections = nn.ModuleList([
                BidirectionalMidLayerInjection(
                    d_model=cfg.d_model,
                    context_len=cfg.context_max_len,
                    query_len=cfg.pred_len,
                    delta_scale=cfg.query_decoder_delta_scale,
                )
                for _ in range(n_query)
            ])
        else:
            self.bidirectional_injections = None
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
                gated_residual=cfg.interaction_gated_residual,
            )
            # Scheme B (document sec. 5): extra stacked Q<-C blocks all reading
            # the same encoded context memory. Empty when interaction_layers==1,
            # which keeps old checkpoints loadable.
            self.extra_interaction_layers = nn.ModuleList([
                CrossAttentionInteraction(
                    d_model=cfg.d_model,
                    num_heads=cfg.attention_heads,
                    hidden_dim=cfg.query_mlp_hidden,
                    dropout=cfg.dropout,
                    gated_residual=cfg.interaction_gated_residual,
                )
                for _ in range(max(1, int(cfg.interaction_layers)) - 1)
            ])
        else:
            self.interaction_layer = ContextBroadcastInteraction(
                d_model=cfg.d_model,
                hidden_dim=cfg.query_mlp_hidden,
                dropout=cfg.dropout,
            )
            self.extra_interaction_layers = nn.ModuleList()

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
        self.attention_key_source = _resolve_attention_key_source(
            cfg.attention_key_source,
            cfg.metadata_attn_use_value,
        )
        self.metadata_attn_use_value = self.attention_key_source == 'metadata_value'
        self.metadata_attn_concat_query = bool(cfg.metadata_attn_concat_query)
        self.metadata_attn_direct_score = bool(cfg.metadata_attn_direct_score)
        self.metadata_attn_score_transform = _resolve_attention_score_transform(
            cfg.metadata_attn_score_transform
        )
        if (
            self.metadata_attn_score_transform != 'softmax'
            and not self.metadata_attn_direct_score
        ):
            raise ValueError(
                "masked_zscore score transform currently requires "
                "metadata_attn_direct_score=True"
            )
        self.metadata_attn_use_seq_mixing = bool(
            getattr(cfg, 'metadata_attn_use_seq_mixing', True)
        )
        if not self.metadata_attn_use_seq_mixing and not self.metadata_attn_direct_score:
            raise ValueError(
                "metadata_attn_use_seq_mixing=False requires "
                "metadata_attn_direct_score=True"
            )
        self.metadata_attn_zero_init_gate = bool(
            getattr(cfg, 'metadata_attn_zero_init_gate', False)
        )
        if self.metadata_attn_zero_init_gate and self.metadata_attn_use_seq_mixing:
            raise ValueError(
                "metadata_attn_zero_init_gate=True requires "
                "metadata_attn_use_seq_mixing=False"
            )
        self.metadata_value_proj = None
        self.metadata_q_proj = None
        self.metadata_k_proj = None
        self.metadata_v_proj = None
        self.metadata_hyper_norm = None
        self.metadata_hyper_linear = None
        self.metadata_seq_gate = None
        self.query_decoder_output_head = None
        self.query_tower_output_head = None
        decoder_context_len = _decoder_context_len(cfg)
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
                torch.zeros(cfg.pred_len, decoder_context_len)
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
                self.query_decoder_delta_weight = nn.Linear(cfg.d_model, decoder_context_len)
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
            self.query_decoder_delta_weight = nn.Linear(cfg.d_model, decoder_context_len)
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
            self.query_decoder_delta_weight = nn.Linear(cfg.d_model, decoder_context_len)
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
                self.metadata_hyper_norm = nn.LayerNorm(decoder_context_len)
                if self.metadata_attn_use_seq_mixing:
                    self.metadata_hyper_linear = nn.Linear(decoder_context_len, decoder_context_len)
                    nn.init.zeros_(self.metadata_hyper_linear.weight)
                    nn.init.zeros_(self.metadata_hyper_linear.bias)
                else:
                    self.metadata_hyper_linear = None
                    if self.metadata_attn_zero_init_gate:
                        self.metadata_seq_gate = nn.Parameter(torch.zeros(1))
            else:
                hyper_in_dim = cfg.d_model * (2 if self.metadata_attn_concat_query else 1)
                self.metadata_hyper_norm = nn.LayerNorm(hyper_in_dim)
                self.metadata_hyper_linear = nn.Linear(hyper_in_dim, decoder_context_len)
                nn.init.zeros_(self.metadata_hyper_linear.weight)
                nn.init.zeros_(self.metadata_hyper_linear.bias)
        else:
            self.query_decoder_bias = None
            self.query_decoder_scale_bias = None
            self.query_decoder_delta_weight = nn.Linear(cfg.d_model, decoder_context_len)
            nn.init.zeros_(self.query_decoder_delta_weight.weight)
            nn.init.zeros_(self.query_decoder_delta_weight.bias)
            self.free_temporal_delta_weight = None
            self.content_aware_temporal_scorer = None
            self.ca_query_norm = None
            self.ca_context_norm = None
            self.ca_temporal_attn = None

        if (
            self.prediction_mode == 'query_decoder'
            and str(cfg.context_backbone).lower() == 'tfmixer_full'
        ):
            head_mode = str(cfg.query_decoder_head_mode or 'linear').lower()
            if head_mode == 'linear':
                self.query_decoder_output_head = nn.Linear(cfg.d_model, 1)
            elif head_mode == 'mlp':
                self.query_decoder_output_head = nn.Sequential(
                    nn.LayerNorm(cfg.d_model),
                    nn.Linear(cfg.d_model, cfg.query_mlp_hidden),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.query_mlp_hidden, 1),
                )
            else:
                raise ValueError(f"Unsupported query_decoder_head_mode: {cfg.query_decoder_head_mode}")

        if self.query_output_tower == 'query_additive':
            head_mode = str(cfg.query_decoder_head_mode or 'linear').lower()
            if head_mode == 'linear':
                head = nn.Linear(cfg.d_model, 1)
            elif head_mode == 'mlp':
                head = nn.Sequential(
                    nn.LayerNorm(cfg.d_model),
                    nn.Linear(cfg.d_model, cfg.query_mlp_hidden),
                    nn.GELU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.query_mlp_hidden, 1),
                )
            else:
                raise ValueError(f"Unsupported query_decoder_head_mode: {cfg.query_decoder_head_mode}")
            # 末层零初始化：step-0 这一路恒为 0，预测与 query_output_tower='context'
            # 逐位相同，使 F1o 与 E3a 的唯一差异是「query 表征能否加性进入输出」。
            # 只有末层置零，前面的层保持正常初始化，避免 E3a 踩过的零初始化梯度死锁。
            last_linear = head if isinstance(head, nn.Linear) else head[-1]
            nn.init.zeros_(last_linear.weight)
            nn.init.zeros_(last_linear.bias)
            self.query_tower_output_head = head

        self.change_head = None
        if cfg.last_strategy not in {"none", "classification_gate", "last_residual"}:
            raise ValueError("Unknown last_strategy")
        if cfg.last_strategy != "none":
            if (not cfg.sample_device_normalization or cfg.timemixer_internal_normalization
                    or self.prediction_mode != "query_decoder"
                    or self.query_decoder_mode != "metadata_attention_hypernetwork"
                    or cfg.context_backbone != "timemixer_full"):
                raise ValueError("Last ablations require B's sample-device E3a configuration")
        if cfg.last_strategy == "classification_gate":
            # Append after ALL base modules and preserve the shared RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.change_head = nn.Linear(cfg.d_model, 1)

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
            age = _age_seconds(anchor_time, context_time)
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
            age_sec = _age_seconds(anchor_time, context_time)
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
            age = _age_seconds(anchor_time, context_time)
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

    def _metadata_attention_key_repr(
        self,
        context_hidden: Optional[torch.Tensor],
        context_sensor: Optional[torch.Tensor],
        context_time: Optional[torch.Tensor],
        context_value: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.attention_key_source == 'context_hidden':
            if context_hidden is None:
                raise RuntimeError(
                    "attention_key_source='context_hidden' requires context_hidden."
                )
            key_repr = context_hidden
            if context_mask is not None:
                key_repr = key_repr.masked_fill(context_mask.bool().unsqueeze(-1), 0.0)
            return key_repr

        return self._metadata_context_repr(
            context_sensor=context_sensor,
            context_time=context_time,
            context_value=context_value,
            context_mask=context_mask,
            anchor_time=anchor_time,
        )

    def _metadata_attention_temporal_weight(
        self,
        query_vec: torch.Tensor,
        context_sensor: Optional[torch.Tensor],
        context_time: Optional[torch.Tensor],
        context_value: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        anchor_time: Optional[torch.Tensor],
        context_hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self.metadata_q_proj is None
            or self.metadata_k_proj is None
            or self.metadata_v_proj is None
            or self.metadata_hyper_norm is None
            or (self.metadata_hyper_linear is None and self.metadata_attn_use_seq_mixing)
        ):
            raise RuntimeError("metadata_attention_hypernetwork 模式缺少必要模块。")

        key_repr = self._metadata_attention_key_repr(
            context_hidden=context_hidden,
            context_sensor=context_sensor,
            context_time=context_time,
            context_value=context_value,
            context_mask=context_mask,
            anchor_time=anchor_time,
        )
        q = self.metadata_q_proj(query_vec)
        k = self.metadata_k_proj(key_repr)
        scores = torch.einsum('bnd,bld->bnl', q, k) / (q.size(-1) ** 0.5)
        if context_mask is not None and self.metadata_attn_score_transform == 'softmax':
            mask = context_mask.bool()
            no_valid = (~mask).sum(dim=-1) == 0
            if no_valid.any() and mask.size(1) > 0:
                mask = mask.clone()
                mask[no_valid, 0] = False
            scores = scores.masked_fill(mask.unsqueeze(1), torch.finfo(scores.dtype).min)

        if self.metadata_attn_direct_score:
            if self.metadata_attn_score_transform == 'masked_zscore':
                hyper_input = _masked_score_zscore(
                    scores,
                    context_mask,
                    self.metadata_hyper_norm,
                )
                if not self.metadata_attn_use_seq_mixing:
                    # E2-L1：去掉 L×L 序列维线性，权重 = λ·LN(zscore)。
                    weight = self.query_decoder_delta_scale * hyper_input
                    if self.metadata_attn_zero_init_gate:
                        weight = torch.tanh(self.metadata_seq_gate) * weight
                    return weight
            else:
                attn = torch.softmax(scores, dim=-1)
                if not self.metadata_attn_use_seq_mixing:
                    # E2-L2/L3：权重直接用 softmax 凸组合（不过 LayerNorm，保持凸性）。
                    return self.query_decoder_delta_scale * attn
                hyper_input = self.metadata_hyper_norm(attn)
            return self.query_decoder_delta_scale * self.metadata_hyper_linear(hyper_input)

        attn = torch.softmax(scores, dim=-1)
        v = self.metadata_v_proj(key_repr)
        h_q = torch.einsum('bnl,bld->bnd', attn, v)
        if self.metadata_attn_concat_query:
            hyper_input = torch.cat([query_vec, h_q], dim=-1)
        else:
            hyper_input = h_q
        hyper_input = self.metadata_hyper_norm(hyper_input)
        return self.query_decoder_delta_scale * self.metadata_hyper_linear(hyper_input)

    def _backbone_agnostic_query_decoder(
        self,
        context_hidden: torch.Tensor,
        query_vec: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        context_sensor: Optional[torch.Tensor] = None,
        context_time: Optional[torch.Tensor] = None,
        context_value: Optional[torch.Tensor] = None,
        anchor_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode query predictions from generic context tokens."""
        if self.query_decoder_output_head is None:
            raise RuntimeError("Backbone-agnostic query decoder is missing its output head.")
        if context_mask is not None:
            context_hidden = context_hidden.masked_fill(context_mask.unsqueeze(-1), 0.0)

        if self.query_decoder_mode == 'bias':
            return self.query_decoder_bias(query_vec)

        if self.query_decoder_mode == 'cross_attention_temporal':
            decoded_hidden = self._cross_attention_temporal_hidden(
                context_hidden=context_hidden,
                query_vec=query_vec,
                context_mask=context_mask,
            )
            return self.query_decoder_output_head(decoded_hidden)

        if self.query_decoder_mode == 'content_aware_temporal_weights':
            if self.content_aware_temporal_scorer is None:
                raise RuntimeError("content_aware_temporal_weights mode is missing scorer.")
            q = query_vec.unsqueeze(2).expand(-1, -1, context_hidden.size(1), -1)
            c = context_hidden.unsqueeze(1).expand(-1, query_vec.size(1), -1, -1)
            pair_features = torch.cat([q, c, q * c, q - c], dim=-1)
            scores = self.content_aware_temporal_scorer(pair_features).squeeze(-1)
            if context_mask is not None:
                scores = scores.masked_fill(context_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
            temporal_weight = torch.softmax(scores, dim=-1)
        elif self.query_decoder_mode == 'metadata_attention_hypernetwork':
            temporal_weight = self._metadata_attention_temporal_weight(
                query_vec=query_vec,
                context_hidden=context_hidden,
                context_sensor=context_sensor,
                context_time=context_time,
                context_value=context_value,
                context_mask=context_mask,
                anchor_time=anchor_time,
            )
        elif self.query_decoder_mode == 'free_temporal_weights':
            if self.free_temporal_delta_weight is None:
                raise RuntimeError("free_temporal_weights mode is missing free weights.")
            if query_vec.size(1) != self.free_temporal_delta_weight.size(0):
                raise ValueError(
                    f"query length {query_vec.size(1)} does not match free weight rows "
                    f"{self.free_temporal_delta_weight.size(0)}"
                )
            temporal_weight = self.free_temporal_delta_weight.unsqueeze(0)
        else:
            if self.query_decoder_delta_weight is None:
                raise RuntimeError(
                    f"{self.query_decoder_mode} is not supported for generic context tokens."
                )
            temporal_weight = self.query_decoder_delta_scale * self.query_decoder_delta_weight(query_vec)

        if temporal_weight.size(-1) != context_hidden.size(1):
            raise ValueError(
                f"temporal weight length {temporal_weight.size(-1)} does not match "
                f"context token length {context_hidden.size(1)}"
            )
        if context_mask is not None:
            temporal_weight = temporal_weight.masked_fill(context_mask.unsqueeze(1), 0.0)
        decoded_hidden = torch.einsum('bld,bnl->bnd', context_hidden, temporal_weight)
        return self.query_decoder_output_head(decoded_hidden)

    def _query_conditioned_decoder(
        self,
        context_hidden: torch.Tensor,
        query_vec: torch.Tensor,
        base_prediction: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor] = None,
        context_sensor: Optional[torch.Tensor] = None,
        context_aux_mask: Optional[torch.Tensor] = None,
        context_time: Optional[torch.Tensor] = None,
        context_value: Optional[torch.Tensor] = None,
        anchor_time: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
        hidden_only: bool = False,
    ) -> torch.Tensor:
        """Bridge decoder experiments D1-D3 around the TimeMixer scale-0 decoder."""
        if self.cfg.context_backbone != 'timemixer_full':
            return self._backbone_agnostic_query_decoder(
                context_hidden=context_hidden,
                query_vec=query_vec,
                context_mask=context_mask,
                context_sensor=context_sensor,
                context_time=context_time,
                context_value=context_value,
                anchor_time=anchor_time,
            )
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
                context_hidden=context_hidden,
                context_sensor=context_sensor,
                context_time=context_time,
                context_value=context_value,
                context_mask=context_mask,
                anchor_time=anchor_time,
            )
            decoded_hidden = torch.einsum('bld,bnl->bnd', context_hidden, temporal_weight)
            if hidden_only:
                return decoded_hidden
            prediction = self.context_tower.scale0_projection(decoded_hidden)
            if self.query_tower_output_head is not None:
                # F1o：query 表征加性进入输出，与检索读出同处归一化空间后一起 denorm。
                prediction = prediction + self.query_tower_output_head(query_vec)
            prediction = self.context_tower.denormalize_prediction(prediction)
            return (prediction, decoded_hidden) if return_hidden else prediction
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
        if not self.cfg.sample_device_normalization:
            return self._forward_core(batch)
        if self.cfg.timemixer_internal_normalization:
            raise ValueError("Sample-device ablation requires internal normalization disabled")
        if (self.prediction_mode != "query_decoder"
                or self.query_decoder_mode != "metadata_attention_hypernetwork"
                or self.cfg.context_backbone != "timemixer_full"):
            raise ValueError("Sample-device ablation is validated for E3a MAHV only")
        from .sample_device_normalization import normalize_context, restore_queries
        normalized_batch, stats = normalize_context(batch, self.cfg.num_sensors)
        outputs = self._forward_core(normalized_batch)
        if self.cfg.last_strategy == "none":
            outputs["prediction"] = restore_queries(outputs["prediction"], batch, stats)
        else:
            from .last_prediction import apply_last_strategy
            outputs = apply_last_strategy(outputs, batch, stats, self.cfg.num_sensors,
                                          self.cfg.last_strategy, self.cfg.change_gate_probability)
        # The unused fixed-slot head has no guaranteed query-device alignment.
        if "timemixer_predicted_steps" in outputs:
            outputs["sample_normalized_timemixer_predicted_steps"] = outputs.pop(
                "timemixer_predicted_steps")
        return outputs

    def encode_flow_condition(self, batch: dict):
        """B's pre-readout history and Context-only normalization statistics.

        Labels never enter the encoder. This entry point deliberately supports
        only the B architecture, so another decoder cannot silently return a
        prediction tensor in place of hidden features.
        """
        if (not self.cfg.sample_device_normalization
                or self.cfg.timemixer_internal_normalization
                or self.cfg.last_strategy != 'none'
                or self.prediction_mode != 'query_decoder'
                or self.query_decoder_mode != 'metadata_attention_hypernetwork'
                or self.cfg.context_backbone != 'timemixer_full'
                or self.query_tower_output_head is not None):
            raise ValueError('Flow condition requires the un-gated B architecture')
        from .sample_device_normalization import normalize_context
        # Use a whitelist: inference cannot accidentally depend on target labels.
        keys = ('context_sensor', 'context_value', 'context_time', 'context_mask',
                'context_aux_mask', 'query_sensor', 'query_time', 'query_mask', 'anchor_time')
        clean = {k: batch[k] for k in keys if k in batch}
        for prefix in ('context', 'query'):
            mask = clean[prefix + '_mask'].bool()
            for suffix in ('sensor', 'time'):
                key = prefix + '_' + suffix
                clean[key] = clean[key].masked_fill(mask, 0)
        normalized, stats = normalize_context(clean, self.cfg.num_sensors)
        out = self._forward_core(normalized, return_query_hidden=True)
        h = out['query_hidden'].masked_fill(clean['query_mask'].unsqueeze(-1), 0)
        return h, stats

    def _forward_core(self, batch: dict, return_query_hidden: bool = False) -> dict:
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
        query_mask = batch.get('query_mask')
        encoder_block_hook = None
        query_state = None
        if self.bidirectional_injections is not None:
            if 'query_sensor' not in batch:
                raise KeyError("batch 缺少 query_sensor，当前模型要求显式提供每个 query 对应的设备 ID。")
            query_state = {
                'vec': self.query_tower.embed_queries(
                    batch['query_sensor'],
                    batch['query_time'],
                    anchor_time=anchor_time,
                    query_padding_mask=query_mask,
                    role_emb=self.query_role_emb,
                )
            }
            context_mask_for_hook = batch.get('context_mask')

            def encoder_block_hook(layer_idx, context_hidden, _state=query_state):
                q = self.query_tower.apply_block(layer_idx, _state['vec'], query_mask)
                q, c = self.bidirectional_injections[layer_idx](
                    q, context_hidden, context_mask_for_hook, query_mask
                )
                _state['vec'] = q
                return c

        context_forward_kwargs = {}
        if encoder_block_hook is not None:
            context_forward_kwargs['encoder_block_hook'] = encoder_block_hook

        if self.cfg.freeze_context:
            with torch.no_grad():
                context_outputs = self.context_tower(
                    batch['context_sensor'],
                    batch['context_value'],
                    batch['context_time'],
                    anchor_time=anchor_time,
                    key_padding_mask=batch.get('context_mask'),
                    **context_forward_kwargs,
                )
        else:
            context_outputs = self.context_tower(
                batch['context_sensor'],
                batch['context_value'],
                batch['context_time'],
                anchor_time=anchor_time,
                key_padding_mask=batch.get('context_mask'),
                **context_forward_kwargs,
            )
        context_hidden = context_outputs['context_hidden']
        context_vec = context_outputs['context_vec']
        context_mask = context_outputs.get('context_mask')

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

        if (
            self.prediction_mode == 'query_decoder'
            and self.query_decoder_mode == 'free_temporal_weights'
            and self.cfg.context_backbone == 'timemixer_full'
        ):
            base_prediction = context_outputs.get('timemixer_predicted_steps')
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
        if query_state is not None:
            query_vec = self.query_tower.finalize_queries(query_state['vec'], query_mask)
        else:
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
                context_hidden=context_hidden,
                context_mask=context_mask,
            )  # [B, N, D]

        if self.prediction_mode == 'query_decoder':
            base_prediction = context_outputs.get('timemixer_predicted_steps')
            if base_prediction is None and self.cfg.context_backbone == 'timemixer_full':
                raise RuntimeError("query_decoder 需要 TimeMixer scale-0 baseline prediction。")
            prediction = self._query_conditioned_decoder(
                context_hidden=context_hidden,
                query_vec=query_vec,
                base_prediction=base_prediction,
                context_mask=context_mask,
                context_sensor=context_outputs.get('context_token_sensor', batch.get('context_sensor')),
                context_aux_mask=batch.get('context_aux_mask'),
                context_time=context_outputs.get('context_token_time', batch.get('context_time')),
                context_value=context_outputs.get('context_token_value', batch.get('context_value')),
                anchor_time=anchor_time,
                return_hidden=self.change_head is not None,
                hidden_only=return_query_hidden,
            )
            if return_query_hidden:
                return {'query_hidden': prediction}
            extra = {}
            if self.change_head is not None:
                prediction, decoded_hidden = prediction
                extra["change_logits"] = self.change_head(decoded_hidden)
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': query_vec,
                'interaction': None,
                **extra,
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
            for extra_layer in self.extra_interaction_layers:
                interaction = extra_layer(
                    interaction,
                    context_hidden,
                    context_mask=context_mask,
                    query_padding_mask=query_mask,
                )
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
