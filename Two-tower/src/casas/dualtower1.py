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
    context_backbone: str = 'legacy'  # legacy | timemixer_full(src/model/timemixer.py)
    timemixer_pred_len: int = 0  # 0 表示沿用 context_max_len，仅在 timemixer_full 下生效
    use_role_embedding: bool = True
    query_tower_mode: str = 'auto'  # auto | mlp | identity
    query_backbone: str = 'mlp'  # mlp | timemixer
    query_input_mode: str = 'explicit_future'  # explicit_future | horizon_sensor | horizon_only
    interaction_mode: str = 'cross_attention'  # cross_attention | context_broadcast
    prediction_mode: str = 'interaction_head'  # interaction_head | timemixer_direct | context_head | tm_decoder_head
    context_head_input: str = 'context_hidden'  # context_hidden | context_vec
    head_mode: str = 'linear'  # linear | mlp
    # TM-style decoder 参数 (R8/R9/R10)
    tm_decoder_input: str = 'context_hidden'  # context_hidden | multiscale
    use_multiscale: bool = False  # 是否使用多尺度输入
    use_query_conditioning: bool = False  # R10: query作为conditioning
    tm_decoder_denorm: bool = False
    context_pretrained_ckpt: str = ''
    freeze_context: bool = False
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
    if resolved not in {'explicit_future', 'horizon_sensor', 'horizon_only'}:
        raise ValueError(f'Unsupported query_input_mode: {mode}')
    return resolved


def _resolve_interaction_mode(mode: str) -> str:
    resolved = str(mode or 'cross_attention').lower()
    if resolved not in {'cross_attention', 'context_broadcast', 'dot_product'}:
        raise ValueError(f'Unsupported interaction_mode: {mode}')
    return resolved


def _resolve_head_mode(mode: str) -> str:
    resolved = str(mode or 'linear').lower()
    if resolved not in {'linear', 'mlp'}:
        raise ValueError(f'Unsupported head_mode: {mode}')
    return resolved


def _resolve_prediction_mode(mode: str) -> str:
    resolved = str(mode or 'interaction_head').lower()
    if resolved not in {'interaction_head', 'timemixer_direct', 'context_head', 'tm_decoder_head'}:
        raise ValueError(f'Unsupported prediction_mode: {mode}')
    return resolved


def _resolve_context_head_input(mode: str) -> str:
    resolved = str(mode or 'context_hidden').lower()
    if resolved not in {'context_hidden', 'context_vec'}:
        raise ValueError(f'Unsupported context_head_input: {mode}')
    return resolved


def _resolve_tm_decoder_input(mode: str) -> str:
    resolved = str(mode or 'context_hidden').lower()
    if resolved not in {'context_hidden', 'multiscale'}:
        raise ValueError(f'Unsupported tm_decoder_input: {mode}')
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

        outputs = self.timemixer({
            'data': x_enc,
            'sensor_ids': sensor_ids,
            'sensor_mask': key_padding_mask,
            'time_emb': time_emb,
            'time_mask': key_padding_mask,
        })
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
        if self.query_input_mode in {'horizon_sensor', 'horizon_only'}:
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

        if self.query_input_mode == 'explicit_future':
            # 共享时间编码
            time_emb = self.time_encoder(
                query_times,
                anchor_time=anchor_time,
                key_padding_mask=query_padding_mask,
            )  # [B, N, D]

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


class TMStyleDecoderHead(nn.Module):
    """TimeMixer 风格的序列解码器头 - 在时间维度做投影。

    核心差异:
    - ContextHiddenPredictionHead: 先 token_proj [B,L,D]->[B,L,1], 再 temporal_proj [B,L]->[B,pred_len]
    - TMStyleDecoderHead: 直接在特征维度做时间投影 [B,D,L]->[B,D,pred_len], 保持时序结构
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        pred_len: int,
        down_sampling_layers: int = 3,
        down_sampling_window: int = 2,
        use_multiscale: bool = False,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.pred_len = pred_len
        self.use_multiscale = use_multiscale

        # 预测层: 每个尺度一个 Linear，将时间维度从 seq_len // (window^i) 投影到 pred_len
        if use_multiscale:
            self.predict_layers = nn.ModuleList([
                nn.Linear(
                    seq_len // (down_sampling_window ** i),
                    pred_len,
                )
                for i in range(down_sampling_layers + 1)
            ])
        else:
            # 单尺度: 只使用最细粒度
            self.predict_layers = nn.ModuleList([
                nn.Linear(seq_len, pred_len),
            ])

        # 投影层: 将特征维度映射到输出维度
        self.projection = nn.Linear(d_model, 1)

    def forward(
        self,
        context_hidden: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            context_hidden: [B, L, D] 上下文隐藏状态
            context_mask: [B, L] 可选的掩码

        Returns:
            prediction: [B, pred_len, 1]
        """
        B, L, D = context_hidden.shape

        # 处理 mask
        if context_mask is not None:
            mask = context_mask.unsqueeze(-1)  # [B, L, 1]
            context_hidden = context_hidden.masked_fill(mask, 0.0)

        if self.use_multiscale:
            # 多尺度路径 (R9): 生成多尺度输入并分别投影
            multi_scale_inputs = self._generate_multiscale_inputs(context_hidden)
            dec_out_list = []
            for i, x_scale in enumerate(multi_scale_inputs):
                # 维度变换: [B, L_i, D] -> [B, D, L_i] -> [B, D, pred_len] -> [B, pred_len, D]
                dec_out = self.predict_layers[i](x_scale.permute(0, 2, 1)).permute(0, 2, 1)
                dec_out = self.projection(dec_out)  # [B, pred_len, 1]
                dec_out_list.append(dec_out)
            # 多尺度融合: 求和
            prediction = torch.stack(dec_out_list, dim=-1).sum(-1)  # [B, pred_len, 1]
        else:
            # 单尺度路径 (R8)
            dec_out = self.predict_layers[0](context_hidden.permute(0, 2, 1)).permute(0, 2, 1)
            prediction = self.projection(dec_out)  # [B, pred_len, 1]

        return prediction

    def _generate_multiscale_inputs(self, x: torch.Tensor) -> list:
        """从单尺度输入生成多尺度下采样序列"""
        multi_scale = [x]  # 最细粒度 [B, L, D]
        B, L, D = x.shape
        current = x

        for i in range(len(self.predict_layers) - 1):
            target_len = L // (2 ** (i + 1))
            if target_len < 1:
                break
            # 平均池化下采样 [B, L, D] -> [B, D, L] -> avgpool -> [B, D, L//2] -> [B, L//2, D]
            current = F.avg_pool1d(
                current.permute(0, 2, 1),
                kernel_size=2,
                stride=2
            ).permute(0, 2, 1)
            multi_scale.append(current)

        return multi_scale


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
            self.tm_decoder_head = None
        elif self.prediction_mode == 'tm_decoder_head':
            # R8/R9: TimeMixer风格的解码器头
            self.tm_decoder_input = _resolve_tm_decoder_input(getattr(cfg, 'tm_decoder_input', 'context_hidden'))
            self.tm_decoder_head = TMStyleDecoderHead(
                seq_len=cfg.context_max_len,
                d_model=cfg.d_model,
                pred_len=cfg.pred_len,
                down_sampling_layers=getattr(cfg, 'down_sampling_layers', 3),
                down_sampling_window=getattr(cfg, 'down_sampling_window', 2),
                use_multiscale=(self.tm_decoder_input == 'multiscale'),
            )
            self.context_hidden_head = None
            self.context_vector_head = None
        else:
            self.context_hidden_head = None
            self.context_vector_head = None
            self.tm_decoder_head = None

        if self.head_mode == 'linear':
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

        if self.prediction_mode == 'timemixer_direct':
            prediction = context_outputs.get('timemixer_predicted_steps')
            if prediction is None:
                raise RuntimeError("当前 context_backbone 未提供 timemixer_predicted_steps。")
            if query_mask is not None:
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
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': None,
                'interaction': None,
            }

        if self.prediction_mode == 'tm_decoder_head':
            # R8/R9: TimeMixer风格解码器 (时间维度投影)
            if self.tm_decoder_head is None:
                raise RuntimeError("tm_decoder_head 模式缺少对应的 decoder head。")
            prediction = self.tm_decoder_head(context_hidden, context_mask)
            # R10: 如果启用query conditioning，在此处将query信息融入
            if getattr(self.cfg, 'use_query_conditioning', False) and 'query_sensor' in batch:
                # 简单实现: query_vec作为辅助信息 (后续可扩展为更复杂的conditioning)
                query_vec = self.query_tower(
                    batch['query_sensor'],
                    batch['query_time'],
                    anchor_time=anchor_time,
                    query_padding_mask=query_mask,
                    role_emb=self.query_role_emb if self.use_role_embedding else None,
                )
                # 这里可以添加更复杂的conditioning逻辑，目前先保持简单
                # prediction = prediction + query_conditioning
            if query_mask is not None:
                prediction = prediction.masked_fill(query_mask.unsqueeze(-1), 0.0)
            return {
                'prediction': prediction,
                'context_vec': context_vec,
                'context_hidden': context_hidden,
                'query_vec': None,
                'interaction': None,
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
        prediction = self.pred_head(interaction)  # [B, N, 1]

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
