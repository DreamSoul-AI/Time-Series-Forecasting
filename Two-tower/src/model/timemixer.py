import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import init_param
from config import cfg as GLOBAL_CFG

# ============================================================================
# TimeMixer核心组件 - 从TimeMixer11.py移植
# ============================================================================

class DFT_series_decomp(nn.Module):
    """
    Series decomposition block using DFT
    """
    def __init__(self, top_k=5):
        super(DFT_series_decomp, self).__init__()
        self.top_k = top_k

    def forward(self, x):
        xf = torch.fft.rfft(x)
        freq = abs(xf)
        freq[0] = 0
        top_k_freq, top_list = torch.topk(freq, self.top_k)
        xf[freq <= top_k_freq.min()] = 0
        x_season = torch.fft.irfft(xf)
        x_trend = x - x_season
        return x_season, x_trend

class series_decomp(nn.Module):
    """
    Series decomposition block using moving average
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=kernel_size//2)

    def forward(self, x):
        # x: [B, T, C]
        x = x.permute(0, 2, 1)  # [B, C, T]
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        x = x.permute(0, 2, 1)  # [B, T, C]
        moving_mean = moving_mean.permute(0, 2, 1)  # [B, T, C]
        res = res.permute(0, 2, 1)  # [B, T, C]
        return res, moving_mean

class MultiScaleSeasonMixing(nn.Module):
    """
    Bottom-up mixing season pattern
    """
    def __init__(self, seq_len, down_sampling_window, down_sampling_layers):
        super(MultiScaleSeasonMixing, self).__init__()
        self.down_sampling_layers = torch.nn.ModuleList([
            nn.Sequential(
                torch.nn.Linear(
                    seq_len // (down_sampling_window ** i),
                    seq_len // (down_sampling_window ** (i + 1)),
                ),
                nn.GELU(),
                torch.nn.Linear(
                    seq_len // (down_sampling_window ** (i + 1)),
                    seq_len // (down_sampling_window ** (i + 1)),
                ),
            )
            for i in range(down_sampling_layers)
        ])

    def forward(self, season_list):
        # mixing high->low
        out_high = season_list[0]
        out_low = season_list[1]
        out_season_list = [out_high.permute(0, 2, 1)]

        for i in range(len(season_list) - 1):
            out_low_res = self.down_sampling_layers[i](out_high)
            out_low = out_low + out_low_res
            out_high = out_low
            if i + 2 <= len(season_list) - 1:
                out_low = season_list[i + 2]
            out_season_list.append(out_high.permute(0, 2, 1))

        return out_season_list

class MultiScaleTrendMixing(nn.Module):
    """
    Top-down mixing trend pattern
    """
    def __init__(self, seq_len, down_sampling_window, down_sampling_layers):
        super(MultiScaleTrendMixing, self).__init__()
        self.up_sampling_layers = torch.nn.ModuleList([
            nn.Sequential(
                torch.nn.Linear(
                    seq_len // (down_sampling_window ** (i + 1)),
                    seq_len // (down_sampling_window ** i),
                ),
                nn.GELU(),
                torch.nn.Linear(
                    seq_len // (down_sampling_window ** i),
                    seq_len // (down_sampling_window ** i),
                ),
            )
            for i in reversed(range(down_sampling_layers))
        ])

    def forward(self, trend_list):
        # mixing low->high
        trend_list_reverse = trend_list.copy()
        trend_list_reverse.reverse()
        out_low = trend_list_reverse[0]
        out_high = trend_list_reverse[1]
        out_trend_list = [out_low.permute(0, 2, 1)]

        for i in range(len(trend_list_reverse) - 1):
            out_high_res = self.up_sampling_layers[i](out_low)
            out_high = out_high + out_high_res
            out_low = out_high
            if i + 2 <= len(trend_list_reverse) - 1:
                out_high = trend_list_reverse[i + 2]
            out_trend_list.append(out_low.permute(0, 2, 1))

        out_trend_list.reverse()
        return out_trend_list

class DataEmbedding_wo_pos(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark=None):
        x = self.value_embedding(x)
        return self.dropout(x)

class Normalize(nn.Module):
    def __init__(self, num_features, affine=True, non_norm=False, denorm_mode='legacy'):
        super(Normalize, self).__init__()
        self.num_features = num_features
        self.affine = affine
        self.non_norm = non_norm
        self.enabled = True
        # legacy: 反归一化后仍施加 affine（保留旧行为，默认）；
        # inverse_affine: 先逆 affine 再反标准化；接近零的 weight 使用带符号下限。
        self.denorm_mode = str(denorm_mode or 'legacy').lower()
        if self.denorm_mode not in {'legacy', 'inverse_affine'}:
            raise ValueError(f"Unsupported denorm_mode: {denorm_mode}")
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode='norm', valid_mask=None):
        # Disable BOTH standardization and affine/inverse operations.
        if not self.enabled:
            return x
        # valid_mask: [B, T, 1] float, 1=有效, 0=padding。提供时统计量只在有效位置上计算,
        # 避免右侧 padding 零值稀释 mean/std（E0.1 修复）。
        if mode == 'norm':
            if valid_mask is not None:
                valid_count = valid_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                self.mean = ((x * valid_mask).sum(dim=1, keepdim=True) / valid_count).detach()
                var = ((x - self.mean) ** 2 * valid_mask).sum(dim=1, keepdim=True) / valid_count
                self.std = torch.sqrt(var + 1e-5).detach()
            else:
                self.mean = torch.mean(x, dim=1, keepdim=True).detach()
                self.std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x = (x - self.mean) / self.std
            if self.affine and not self.non_norm:
                x = x * self.weight + self.bias
            return x

        if mode == 'denorm':
            if self.denorm_mode == 'inverse_affine':
                if self.affine and not self.non_norm:
                    # Undo affine before restoring window units. For |weight|
                    # below 1e-5 use a sign-preserving floor (zero maps positive).
                    # A zero affine weight loses information; the floor ensures
                    # finite division, not an exact inverse at that singularity.
                    sign = torch.where(self.weight >= 0, 1.0, -1.0)
                    denominator = sign * self.weight.abs().clamp_min(1e-5)
                    x = (x - self.bias) / denominator
                return x * self.std + self.mean
            x = x * self.std + self.mean
            if self.affine and not self.non_norm:
                x = x * self.weight + self.bias
            return x

        if self.affine and not self.non_norm:
            x = x * self.weight + self.bias
        return x

class PastDecomposableMixing(nn.Module):
    def __init__(self, seq_len, pred_len, d_model, d_ff, down_sampling_window, down_sampling_layers, 
                 dropout=0.1, decomp_method='moving_avg', moving_avg=25, top_k=5, channel_independence=False):
        super(PastDecomposableMixing, self).__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.down_sampling_window = down_sampling_window
        self.channel_independence = channel_independence

        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        if decomp_method == 'moving_avg':
            self.decompsition = series_decomp(moving_avg)
        elif decomp_method == "dft_decomp":
            self.decompsition = DFT_series_decomp(top_k)
        else:
            raise ValueError('decompsition method error')

        if not channel_independence:
            self.cross_layer = nn.Sequential(
                nn.Linear(in_features=d_model, out_features=d_ff),
                nn.GELU(),
                nn.Linear(in_features=d_ff, out_features=d_model),
            )

        # Mixing season
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(seq_len, down_sampling_window, down_sampling_layers)

        # Mixing trend
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(seq_len, down_sampling_window, down_sampling_layers)
 
        self.out_cross_layer = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=d_ff),
            nn.GELU(),
            nn.Linear(in_features=d_ff, out_features=d_model),
        )

    def forward(self, x_list):
        length_list = []
        for x in x_list:
            _, T, _ = x.size()
            length_list.append(T)

        # Decompose to obtain the season and trend
        season_list = []
        trend_list = []
        for x in x_list:
            season, trend = self.decompsition(x)
            if not self.channel_independence:
                season = self.cross_layer(season)
                trend = self.cross_layer(trend)
            season_list.append(season.permute(0, 2, 1))
            trend_list.append(trend.permute(0, 2, 1))

        # bottom-up season mixing
        out_season_list = self.mixing_multi_scale_season(season_list)
        # top-down trend mixing
        out_trend_list = self.mixing_multi_scale_trend(trend_list)

        out_list = []
        for ori, out_season, out_trend, length in zip(x_list, out_season_list, out_trend_list, length_list):
            out = out_season + out_trend
            if self.channel_independence:
                out = ori + self.out_cross_layer(out)
            out_list.append(out[:, :length, :])
        return out_list

class TimeMixer(nn.Module):
    """
    Complete TimeMixer model adapted for Smart Home time series prediction
    """
    def __init__(
        self,
        data_shape,
        hidden_size,
        target_size,
        seq_len,
        pred_len,
        *,
        use_internal_device_embedding: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = data_shape[-1]  # 输入特征维度
        self.value_channel_idx = self.enc_in - 1
        self.c_out = target_size  # 输出维度
        self._debug_printed = False
        self.debug_mode = bool(GLOBAL_CFG.get('model_debug', False))
        self.use_internal_device_embedding = bool(use_internal_device_embedding)
        # 消融开关（可被外部如 DualTowerModel 覆盖）：False 时完全不注入设备 embedding。
        self.use_device_embedding = True
        
        # TimeMixer核心参数
        self.d_model = hidden_size
        self.d_ff = hidden_size * 4
        self.e_layers = 2
        self.down_sampling_window = 2
        self.down_sampling_layers = 3
        self.channel_independence = True  # 对智能家居数据使用通道独立性
        self.moving_avg = 25
        self.decomp_method = 'moving_avg'
        self.dropout = 0.1
        
        # 数据嵌入层
        if self.channel_independence:
            self.enc_embedding = DataEmbedding_wo_pos(1, self.d_model, self.dropout)
        else:
            self.enc_embedding = DataEmbedding_wo_pos(self.enc_in, self.d_model, self.dropout)
        
        # Legacy callers may retain the private lookup. Pilot models inject
        # provider-produced token embeddings and leave this lookup absent.
        self.device_embedding = (
            nn.Embedding(num_embeddings=128, embedding_dim=self.d_model)
            if self.use_internal_device_embedding
            else None
        )
        
        # 预处理分解
        self.preprocess = series_decomp(self.moving_avg)
        
        # PDM blocks
        self.pdm_blocks = nn.ModuleList([
            PastDecomposableMixing(
                seq_len=seq_len,
                pred_len=pred_len,
                d_model=self.d_model,
                d_ff=self.d_ff,
                down_sampling_window=self.down_sampling_window,
                down_sampling_layers=self.down_sampling_layers,
                dropout=self.dropout,
                decomp_method=self.decomp_method,
                moving_avg=self.moving_avg,
                channel_independence=self.channel_independence
            )
            for _ in range(self.e_layers)
        ])
        
        # 归一化层
        self.normalize_layers = torch.nn.ModuleList([
            Normalize(self.enc_in, affine=True, non_norm=False)
            for i in range(self.down_sampling_layers + 1)
        ])
        
        # 预测层
        self.predict_layers = torch.nn.ModuleList([
            torch.nn.Linear(
                seq_len // (self.down_sampling_window ** i),
                pred_len,
            )
            for i in range(self.down_sampling_layers + 1)
        ])
        
        # 投影层 - 添加分类分支
        if self.channel_independence:
            self.projection_layer = nn.Linear(self.d_model, 1, bias=True)
            self.cls_projection_layer = nn.Linear(self.d_model, 1, bias=True)  # 分类分支
        else:
            self.projection_layer = nn.Linear(self.d_model, self.c_out, bias=True)
            self.cls_projection_layer = nn.Linear(self.d_model, self.c_out, bias=True)  # 分类分支

    def _apply_encoder_block_hook(
        self,
        hook,
        layer_idx: int,
        enc_out: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """在 PDM block 之间把 scale-0 表示交给外部 hook 加工后写回。

        供双塔中层双向交互使用：hook 收到 [B, L, D]，返回同形状张量。
        只有最细尺度参与交互，粗尺度保持原样。

        channel_independence 下 enc_out 是 [B*enc_in, L, D]，而
        _recover_fine_grained_hidden 用 mean(dim=1) 压掉 enc_in 维。该映射
        仅在 enc_in == 1 时可逆（此时等价于 reshape）；enc_in > 1 时写回会
        把均值广播回各通道、静默丢信息，故直接报错。
        """
        if self.channel_independence and self.enc_in != 1:
            raise RuntimeError(
                'encoder_block_hook 需要 enc_in == 1（channel_independence 下 '
                f'scale-0 写回才可逆），当前 enc_in={self.enc_in}。'
            )
        hidden = self._recover_fine_grained_hidden(enc_out, batch_size)
        hidden = hook(layer_idx, hidden)
        return hidden.reshape(enc_out.shape)

    def _recover_fine_grained_hidden(self, enc_out: torch.Tensor, batch_size: int) -> torch.Tensor:
        """将最细粒度编码结果恢复为 [B, L, D]。"""
        if self.channel_independence:
            seq_len = enc_out.size(1)
            hidden = enc_out.view(batch_size, self.enc_in, seq_len, self.d_model)
            hidden = hidden.mean(dim=1)
            return hidden
        return enc_out
    
    def __multi_scale_process_inputs(self, x_enc, valid_mask=None):
        """多尺度输入处理。

        valid_mask: [B, T, 1] float, 1=有效, 0=padding。提供时下采样只对有效位置
        求平均（与 _multi_scale_process_token_embeddings 的算法一致），避免粗尺度
        的值被 padding 零稀释（E0.1 修复）。返回 (x 各尺度列表, mask 各尺度列表)。
        """
        window = self.down_sampling_window

        # B,T,C -> B,C,T
        x_enc = x_enc.permute(0, 2, 1)
        x_enc_ori = x_enc

        x_enc_sampling_list = [x_enc.permute(0, 2, 1)]
        valid_mask_list = [valid_mask]
        valid_curr = valid_mask.permute(0, 2, 1) if valid_mask is not None else None  # [B,1,T]

        for i in range(self.down_sampling_layers):
            if valid_curr is None:
                x_enc_sampling = F.avg_pool1d(x_enc_ori, kernel_size=window, stride=window)
            else:
                x_sum = F.avg_pool1d(x_enc_ori * valid_curr, kernel_size=window, stride=window) * window
                valid_sum = F.avg_pool1d(valid_curr, kernel_size=window, stride=window) * window
                x_enc_sampling = x_sum / valid_sum.clamp(min=1.0)
                x_enc_sampling = x_enc_sampling.masked_fill(
                    (valid_sum == 0).expand(-1, x_enc_sampling.size(1), -1),
                    0.0,
                )
                valid_curr = (valid_sum > 0).float()
                valid_mask_list.append(valid_curr.permute(0, 2, 1))
            x_enc_sampling_list.append(x_enc_sampling.permute(0, 2, 1))
            x_enc_ori = x_enc_sampling

        if valid_mask is None:
            valid_mask_list = [None] * len(x_enc_sampling_list)
        return x_enc_sampling_list, valid_mask_list

    def _prepare_valid_mask(self, input, device):
        """从 input['sensor_mask'] (True=padding) 构建 [B, seq_len, 1] float 有效掩码。"""
        sensor_mask = input.get('sensor_mask', None)
        if sensor_mask is None:
            return None
        if not isinstance(sensor_mask, torch.Tensor):
            sensor_mask = torch.tensor(sensor_mask, dtype=torch.bool, device=device)
        else:
            sensor_mask = sensor_mask.to(device=device, dtype=torch.bool)
        if sensor_mask.dim() == 1:
            sensor_mask = sensor_mask.unsqueeze(0)
        sensor_mask = sensor_mask[:, :self.seq_len]
        if sensor_mask.size(1) < self.seq_len:
            pad_len = self.seq_len - sensor_mask.size(1)
            sensor_mask = F.pad(sensor_mask, (pad_len, 0), value=True)
        return (~sensor_mask).unsqueeze(-1).float()

    def _prepare_sensor_inputs(self, input, device):
        """准备 token 级 sensor ids 及其 padding mask。"""
        if self.device_embedding is None:
            raise RuntimeError("internal device embedding is disabled")
        sensor_ids = input.get('sensor_ids', None)
        if sensor_ids is None:
            return None, None

        if not isinstance(sensor_ids, torch.Tensor):
            sensor_ids = torch.tensor(sensor_ids, dtype=torch.long, device=device)
        else:
            sensor_ids = sensor_ids.to(device=device, dtype=torch.long)

        if sensor_ids.dim() == 1:
            sensor_ids = sensor_ids.unsqueeze(0)
        sensor_ids = sensor_ids[:, :self.seq_len]
        if sensor_ids.size(1) < self.seq_len:
            pad_len = self.seq_len - sensor_ids.size(1)
            sensor_ids = F.pad(sensor_ids, (pad_len, 0), value=0)
        sensor_ids = sensor_ids.clamp(min=0, max=self.device_embedding.num_embeddings - 1)

        sensor_mask = input.get('sensor_mask', None)
        if sensor_mask is not None:
            if not isinstance(sensor_mask, torch.Tensor):
                sensor_mask = torch.tensor(sensor_mask, dtype=torch.bool, device=device)
            else:
                sensor_mask = sensor_mask.to(device=device, dtype=torch.bool)
            if sensor_mask.dim() == 1:
                sensor_mask = sensor_mask.unsqueeze(0)
            sensor_mask = sensor_mask[:, :self.seq_len]
            if sensor_mask.size(1) < self.seq_len:
                pad_len = self.seq_len - sensor_mask.size(1)
                sensor_mask = F.pad(sensor_mask, (pad_len, 0), value=True)

        return sensor_ids, sensor_mask

    def _prepare_external_sensor_embeddings(self, input, device):
        """Validate and align provider-produced embeddings with the value sequence."""
        sensor_emb = input.get('sensor_embeddings', None)
        if sensor_emb is None:
            return None, None
        if not isinstance(sensor_emb, torch.Tensor):
            raise TypeError("external sensor_embeddings must be a tensor")
        if sensor_emb.dim() != 3:
            raise ValueError("external sensor_embeddings must have shape [B,T,d_model]")

        data = input.get('data')
        if not isinstance(data, torch.Tensor) or data.dim() != 3:
            raise ValueError("data must be a [B,T,C] tensor")
        expected_batch, expected_length = data.shape[:2]
        if sensor_emb.size(0) != expected_batch:
            raise ValueError(
                "external sensor_embeddings batch dimension must match data"
            )
        if sensor_emb.size(1) != expected_length:
            raise ValueError(
                "external sensor_embeddings sequence dimension must match data"
            )
        if sensor_emb.size(2) != self.d_model:
            raise ValueError(
                "external sensor_embeddings embedding dimension must match d_model"
            )

        sensor_emb = sensor_emb.to(device=device, dtype=torch.float32)
        sensor_mask = input.get('sensor_mask', None)
        if sensor_mask is None:
            sensor_mask = torch.zeros(
                expected_batch,
                expected_length,
                dtype=torch.bool,
                device=device,
            )
        else:
            if not isinstance(sensor_mask, torch.Tensor):
                sensor_mask = torch.tensor(sensor_mask, dtype=torch.bool, device=device)
            else:
                sensor_mask = sensor_mask.to(device=device, dtype=torch.bool)
            if tuple(sensor_mask.shape) != (expected_batch, expected_length):
                raise ValueError(
                    "sensor_mask shape must exactly match external sensor_embeddings [B,T]"
                )

        sensor_emb = sensor_emb[:, :self.seq_len, :]
        sensor_mask = sensor_mask[:, :self.seq_len]
        if sensor_emb.size(1) < self.seq_len:
            pad_len = self.seq_len - sensor_emb.size(1)
            sensor_emb = F.pad(sensor_emb, (0, 0, pad_len, 0), value=0.0)
            sensor_mask = F.pad(sensor_mask, (pad_len, 0), value=True)
        sensor_emb = sensor_emb.masked_fill(sensor_mask.unsqueeze(-1), 0.0)
        return sensor_emb, sensor_mask

    def _prepare_time_embeddings(self, input, device):
        """准备外部传入的 token 级时间嵌入。"""
        time_emb = input.get('time_emb', None)
        if time_emb is None:
            return None, None

        if not isinstance(time_emb, torch.Tensor):
            time_emb = torch.tensor(time_emb, dtype=torch.float32, device=device)
        else:
            time_emb = time_emb.to(device=device, dtype=torch.float32)

        if time_emb.dim() == 2:
            time_emb = time_emb.unsqueeze(0)
        time_emb = time_emb[:, :self.seq_len, :]
        if time_emb.size(1) < self.seq_len:
            pad_len = self.seq_len - time_emb.size(1)
            time_emb = F.pad(time_emb, (0, 0, pad_len, 0), value=0.0)

        time_mask = input.get('time_mask', input.get('sensor_mask', None))
        if time_mask is not None:
            if not isinstance(time_mask, torch.Tensor):
                time_mask = torch.tensor(time_mask, dtype=torch.bool, device=device)
            else:
                time_mask = time_mask.to(device=device, dtype=torch.bool)
            if time_mask.dim() == 1:
                time_mask = time_mask.unsqueeze(0)
            time_mask = time_mask[:, :self.seq_len]
            if time_mask.size(1) < self.seq_len:
                pad_len = self.seq_len - time_mask.size(1)
                time_mask = F.pad(time_mask, (pad_len, 0), value=True)

        return time_emb, time_mask

    def _multi_scale_process_token_embeddings(self, token_emb, token_mask=None):
        """对 token 级嵌入做与 TimeMixer 输入一致的多尺度对齐。"""
        if token_emb is None:
            return None

        valid_tokens = None
        if token_mask is not None:
            valid_tokens = (~token_mask).unsqueeze(-1).float()
            token_emb = token_emb * valid_tokens

        emb_scales = [token_emb]
        emb_curr = token_emb.permute(0, 2, 1)  # [B, D, T]
        valid_curr = valid_tokens.permute(0, 2, 1) if valid_tokens is not None else None
        window = self.down_sampling_window

        for _ in range(self.down_sampling_layers):
            if valid_curr is None:
                emb_curr = F.avg_pool1d(emb_curr, kernel_size=window, stride=window)
            else:
                emb_sum = F.avg_pool1d(emb_curr, kernel_size=window, stride=window) * window
                valid_sum = F.avg_pool1d(valid_curr, kernel_size=window, stride=window) * window
                emb_curr = emb_sum / valid_sum.clamp(min=1.0)
                emb_curr = emb_curr.masked_fill(
                    (valid_sum == 0).expand(-1, emb_curr.size(1), -1),
                    0.0,
                )
                valid_curr = (valid_sum > 0).float()
            emb_scales.append(emb_curr.permute(0, 2, 1))

        return emb_scales

    def _multi_scale_process_sensor_embeddings(self, input, device):
        """根据 sensor ids 构建与各个时间尺度对齐的 token 级设备嵌入。"""
        sensor_ids, sensor_mask = self._prepare_sensor_inputs(input, device)
        if sensor_ids is None:
            return None

        sensor_emb = self.device_embedding(sensor_ids)  # [B, T, D]
        return self._multi_scale_process_token_embeddings(sensor_emb, sensor_mask)

    def _multi_scale_process_external_sensor_embeddings(self, input, device):
        """Build multiscale token embeddings without consulting the private lookup."""
        sensor_emb, sensor_mask = self._prepare_external_sensor_embeddings(input, device)
        return self._multi_scale_process_token_embeddings(sensor_emb, sensor_mask)

    def _multi_scale_process_time_embeddings(self, input, device):
        """根据外部 time_emb 构建与各个时间尺度对齐的时间嵌入。"""
        time_emb, time_mask = self._prepare_time_embeddings(input, device)
        return self._multi_scale_process_token_embeddings(time_emb, time_mask)

    def _build_sample_device_embedding(self, input, batch_size, device):
        """旧版兼容逻辑：每个 sample 只用一个 device id。"""
        if self.device_embedding is None:
            raise RuntimeError("internal device embedding is disabled")
        device_ids = input.get('device_id', None)
        if device_ids is None:
            device_ids = torch.zeros(batch_size, dtype=torch.long, device=device)
        else:
            if not isinstance(device_ids, torch.Tensor):
                device_ids = torch.tensor(device_ids, dtype=torch.long, device=device)
            else:
                device_ids = device_ids.to(device).long().view(-1)
        return self.device_embedding(device_ids)
    
    def pre_enc(self, x_list):
        """预编码处理"""
        if self.channel_independence:
            return (x_list, None)
        else:
            out1_list = []
            out2_list = []
            for x in x_list:
                x_1, x_2 = self.preprocess(x)
                out1_list.append(x_1)
                out2_list.append(x_2)
            return (out1_list, out2_list)
    
    def _resolve_decoder_scale_indices(self, decoder_scale_indices, max_scales):
        """Return decoder scales to use; default preserves the original all-scale decoder."""
        if decoder_scale_indices is None:
            return list(range(max_scales))
        if isinstance(decoder_scale_indices, torch.Tensor):
            decoder_scale_indices = decoder_scale_indices.detach().cpu().view(-1).tolist()
        elif isinstance(decoder_scale_indices, int):
            decoder_scale_indices = [decoder_scale_indices]
        indices = []
        for idx in decoder_scale_indices:
            idx = int(idx)
            if idx < 0 or idx >= max_scales:
                raise ValueError(f"decoder scale index {idx} out of range for {max_scales} scales")
            indices.append(idx)
        if not indices:
            raise ValueError("decoder_scale_indices cannot be empty")
        return indices

    def _resolve_decoder_projection_order(self, decoder_projection_order):
        if decoder_projection_order is None:
            return "time_first"
        order = str(decoder_projection_order).lower()
        if order in {"time_first", "time_then_feature"}:
            return "time_first"
        if order in {"feature_first", "feature_then_time"}:
            return "feature_first"
        raise ValueError(f"Unsupported decoder_projection_order: {decoder_projection_order}")

    def future_multi_mixing(
        self,
        B,
        enc_out_list,
        x_list,
        decoder_scale_indices=None,
        decoder_projection_order=None,
    ):
        """未来多重混合预测"""
        dec_out_list = []
        cls_out_list = []  # 分类输出列表
        projection_order = self._resolve_decoder_projection_order(decoder_projection_order)
        
        if self.channel_independence:
            x_list = x_list[0]
            scale_indices = self._resolve_decoder_scale_indices(
                decoder_scale_indices,
                min(len(x_list), len(enc_out_list)),
            )
            for i in scale_indices:
                enc_out = enc_out_list[i]
                # 回归预测
                if projection_order == "feature_first":
                    dec_out = self.projection_layer(enc_out)
                    dec_out = self.predict_layers[i](dec_out.permute(0, 2, 1)).permute(0, 2, 1)
                else:
                    dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(0, 2, 1)
                    dec_out = self.projection_layer(dec_out)
                
                # 分类预测
                cls_out = self.cls_projection_layer(enc_out)
                cls_out = torch.sigmoid(cls_out)  # 输出概率
                
                # 修复reshape问题：正确处理通道维度
                if dec_out.dim() == 3:
                    # 对于分类输出，需要先通过预测层
                    cls_out_pred = self.predict_layers[i](cls_out.permute(0, 2, 1)).permute(0, 2, 1)
                    
                    # 如果是3D张量，需要重新reshape到正确的批次大小
                    dec_out_flat = dec_out.reshape(-1, self.pred_len)  # [B*N, pred_len]
                    cls_out_flat = cls_out_pred.reshape(-1, self.pred_len)  # [B*N, pred_len]
                    
                    # 重新组织为 [B, N, pred_len]
                    dec_out = dec_out_flat.view(B, self.enc_in, self.pred_len)
                    cls_out = cls_out_flat.view(B, self.enc_in, self.pred_len)
                    
                    # 然后转换为 [B, pred_len, N]
                    dec_out = dec_out.permute(0, 2, 1).contiguous()
                    cls_out = cls_out.permute(0, 2, 1).contiguous()
                else:
                    # 如果已经是正确形状，直接使用
                    dec_out = dec_out.reshape(B, self.pred_len, self.c_out)
                    cls_out = cls_out.reshape(B, self.pred_len, self.c_out)
                
                dec_out_list.append(dec_out)
                cls_out_list.append(cls_out)
        else:
            scale_indices = self._resolve_decoder_scale_indices(
                decoder_scale_indices,
                min(len(x_list[0]), len(enc_out_list)),
            )
            for i in scale_indices:
                enc_out = enc_out_list[i]
                # 回归预测
                if projection_order == "feature_first":
                    dec_out = self.projection_layer(enc_out)
                    dec_out = self.predict_layers[i](dec_out.permute(0, 2, 1)).permute(0, 2, 1)
                else:
                    dec_out = self.predict_layers[i](enc_out.permute(0, 2, 1)).permute(0, 2, 1)
                    dec_out = self.projection_layer(dec_out)
                
                # 分类预测
                cls_out = self.cls_projection_layer(enc_out)
                cls_out = torch.sigmoid(cls_out)
                
                dec_out_list.append(dec_out)
                cls_out_list.append(cls_out)
        
        return dec_out_list, cls_out_list

    def forward(self, input):
        x_enc = input['data'].float()
        B, T, C = x_enc.shape
        
        # 调试信息 - 只在第一次运行时打印
        if self.debug_mode and not self._debug_printed:
            print(f"🔍 TimeMixer详细调试:")
            print(f"输入形状: {x_enc.shape}")
            print(f"seq_len: {self.seq_len}, pred_len: {self.pred_len}")
            
            # 检查完整输入序列
            full_seq = x_enc[0, :, self.value_channel_idx]  # 第一个样本的数值列
            print(f"完整序列长度: {len(full_seq)}")
            print(f"完整序列统计: min={full_seq.min():.4f}, max={full_seq.max():.4f}, std={full_seq.std():.4f}")
            
            # 检查非零分布
            nonzero_mask = (full_seq != 0)
            nonzero_count = nonzero_mask.sum().item()
            print(f"非零值数量: {nonzero_count}/{len(full_seq)} ({nonzero_count/len(full_seq)*100:.1f}%)")
            
            if nonzero_count > 0:
                nonzero_indices = nonzero_mask.nonzero(as_tuple=True)[0]
                print(f"非零值位置范围: {nonzero_indices.min()}-{nonzero_indices.max()}")
                print(f"前10个非零位置: {nonzero_indices[:10].tolist()}")
                print(f"后10个非零位置: {nonzero_indices[-10:].tolist()}")
                
                # 检查目标区域是否有非零值
                if len(full_seq) >= self.seq_len + self.pred_len:
                    target_region = full_seq[self.seq_len:self.seq_len+self.pred_len]
                    target_nonzero = (target_region != 0).sum().item()
                    print(f"目标区域[{self.seq_len}:{self.seq_len+self.pred_len}]非零值: {target_nonzero}/{self.pred_len}")
                    print(f"目标区域统计: min={target_region.min():.4f}, max={target_region.max():.4f}, std={target_region.std():.4f}")
                else:
                    print(f"⚠️ 序列长度不足，无法提取完整目标区域")
            else:
                print("⚠️ 整个序列都是零!")
            
            self._debug_printed = True
        
        # 确保输入长度足够
        if T < self.seq_len:
            print(f"⚠️ 输入序列长度不足: {T} < {self.seq_len}")
            # 填充到所需长度
            pad_length = self.seq_len - T
            x_enc = F.pad(x_enc, (0, 0, pad_length, 0), mode='constant', value=0)
            T = self.seq_len
        
        # 只使用前seq_len个时间步作为输入
        x_enc = x_enc[:, :self.seq_len, :]
        
        # 🔍 关键调试：目标创建逻辑
        original_T = input['data'].shape[1]
        if self.debug_mode:
            print(f"🎯 目标创建调试: 原始序列长度={original_T}, seq_len={self.seq_len}, pred_len={self.pred_len}")
        
        if original_T >= self.seq_len + self.pred_len:
            # 如果有足够的数据，使用真实的未来数据作为目标
            target_steps = input['data'][
                :,
                self.seq_len:self.seq_len+self.pred_len,
                self.value_channel_idx:self.value_channel_idx + 1,
            ]
            if self.debug_mode:
                print(f"✅ 使用真实未来数据作为目标: 位置[{self.seq_len}:{self.seq_len+self.pred_len}]")
        else:
            # 否则使用输入序列的最后pred_len步作为目标（自回归方式）
            target_steps = x_enc[:, -self.pred_len:, self.value_channel_idx:self.value_channel_idx + 1]
            if self.debug_mode:
                print(f"⚠️ 使用自回归目标: 位置[{self.seq_len-self.pred_len}:{self.seq_len}]")
        
        # 检查目标统计
        target_stats = {
            'min': target_steps.min().item(),
            'max': target_steps.max().item(),
            'std': target_steps.std().item(),
            'nonzero_ratio': (target_steps != 0).float().mean().item()
        }
        if self.debug_mode:
            print(f"🎯 目标统计: min={target_stats['min']:.4f}, max={target_stats['max']:.4f}, std={target_stats['std']:.4f}, 非零比例={target_stats['nonzero_ratio']:.2%}")
        
        # 多尺度处理（E0.1: 值序列下采样与归一化统计量均跳过 padding）
        valid_mask = self._prepare_valid_mask(input, x_enc.device)
        x_enc_sampling_list, valid_mask_list = self.__multi_scale_process_inputs(x_enc, valid_mask)
        use_device_embedding = bool(getattr(self, 'use_device_embedding', True))
        if not use_device_embedding:
            # 消融开关：完全不注入设备 embedding（context 输出与 sensor id 无关）。
            token_device_emb_list = None
        elif input.get('sensor_embeddings', None) is not None:
            token_device_emb_list = self._multi_scale_process_external_sensor_embeddings(
                input,
                x_enc.device,
            )
        elif self.use_internal_device_embedding:
            token_device_emb_list = self._multi_scale_process_sensor_embeddings(
                input,
                x_enc.device,
            )
        else:
            raise RuntimeError(
                "TimeMixer requires external sensor_embeddings when "
                "internal device embedding is disabled"
            )
        token_time_emb_list = self._multi_scale_process_time_embeddings(input, x_enc.device)
        sample_device_embed = None
        if use_device_embedding and token_device_emb_list is None:
            sample_device_embed = self._build_sample_device_embedding(input, B, x_enc.device)
        
        # 处理多尺度输入 + 设备嵌入融合（加法，按时间步广播）
        x_list = []
        for i, x in enumerate(x_enc_sampling_list):
            B_i, T_i, N_i = x.size()
            scale_valid = valid_mask_list[i]
            x = self.normalize_layers[i](x, 'norm', valid_mask=scale_valid)
            if scale_valid is not None:
                # 归一化(含 affine bias)后 padding 位置不再是 0，会经时间维 Linear
                # 泄漏进有效位置，这里强制清零。
                x = x * scale_valid
            if self.channel_independence:
                x = x.permute(0, 2, 1).contiguous().reshape(B_i * N_i, T_i, 1)
            x_list.append(x)
        
        # 嵌入
        enc_out_list = []
        x_list = self.pre_enc(x_list)
        for i, x in enumerate(x_list[0]):
            enc_out = self.enc_embedding(x, None)
            if token_device_emb_list is not None:
                scale_device_emb = token_device_emb_list[i]
                if self.channel_independence:
                    scale_device_emb = scale_device_emb.repeat_interleave(
                        x_enc_sampling_list[i].size(-1),
                        dim=0,
                    )
                enc_out = enc_out + scale_device_emb
            elif sample_device_embed is not None:
                # 兼容旧逻辑：只有 sample-level device id 时按时间维广播。
                if self.channel_independence:
                    BN = x.size(0)
                    N = self.enc_in
                    B_eff = max(1, BN // max(1, N))
                    dev_emb_rep = sample_device_embed[:B_eff, :].repeat_interleave(N, dim=0).unsqueeze(1)
                else:
                    dev_emb_rep = sample_device_embed.unsqueeze(1)
                enc_out = enc_out + dev_emb_rep
            if token_time_emb_list is not None:
                scale_time_emb = token_time_emb_list[i]
                if self.channel_independence:
                    scale_time_emb = scale_time_emb.repeat_interleave(
                        x_enc_sampling_list[i].size(-1),
                        dim=0,
                    )
                enc_out = enc_out + scale_time_emb
            enc_out_list.append(enc_out)
        
        # 过去可分解混合（编码器）
        encoder_block_hook = input.get('encoder_block_hook')
        for i in range(self.e_layers):
            enc_out_list = self.pdm_blocks[i](enc_out_list)
            if encoder_block_hook is not None:
                enc_out_list[0] = self._apply_encoder_block_hook(
                    encoder_block_hook, i, enc_out_list[0], B
                )

        # 取最细粒度的编码表示作为 context memory。
        context_hidden = self._recover_fine_grained_hidden(enc_out_list[0], B)
        
        # 未来多重混合（解码器）
        dec_out_list, cls_out_list = self.future_multi_mixing(
            B,
            enc_out_list,
            x_list,
            decoder_scale_indices=input.get('decoder_scale_indices'),
            decoder_projection_order=input.get('decoder_projection_order'),
        )
        
        # 合并输出
        dec_out = torch.stack(dec_out_list, dim=-1).sum(-1)
        cls_out = torch.stack(cls_out_list, dim=-1).sum(-1)
        
        # 只对回归输出进行denorm，分类输出保持原样
        dec_out = self.normalize_layers[0](dec_out, 'denorm')
        # cls_out不需要denorm，因为它是概率值，应该保持在[0,1]范围内
        
        # 确保输出维度匹配目标维度 [B, pred_len, 1]
        if dec_out.shape[-1] != 1:
            # 如果输出是多通道，只保留 value 通道
            dec_out = dec_out[:, :, self.value_channel_idx:self.value_channel_idx + 1]
            cls_out = cls_out[:, :, self.value_channel_idx:self.value_channel_idx + 1]
        
        # 确保分类输出在[0,1]范围内
        cls_out = torch.clamp(cls_out, 0.0, 1.0)
        
        # 创建分类目标：零值为0，非零值为1
        target_cls = torch.where(target_steps == 0, torch.zeros_like(target_steps), torch.ones_like(target_steps))
        
        # 计算双重损失
        loss_type = str(
            GLOBAL_CFG.get('loss_type', GLOBAL_CFG.get('timemixer', {}).get('loss_type', 'mse'))
        ).lower()
        if loss_type == 'mae':
            regression_loss = F.l1_loss(dec_out, target_steps)
        elif loss_type == 'mse':
            regression_loss = F.mse_loss(dec_out, target_steps)
        else:
            raise ValueError(f"Unsupported TimeMixer loss_type: {loss_type}")
        classification_loss = F.binary_cross_entropy(cls_out, target_cls)
        
        # 只使用回归损失（与 Dual-Tower 对齐）
        total_loss = regression_loss
        
        return {
            'loss': total_loss,
            'regression_loss': regression_loss,
            'classification_loss': classification_loss,
            'loss_type': loss_type,
            'context_hidden': context_hidden,
            'predicted_steps': dec_out,
            'predicted_cls': cls_out,
            'target': target_steps,
            'target_cls': target_cls,
            'device_mask': torch.zeros(B, dtype=torch.bool, device=x_enc.device)  # 调试用
        }

def timemixer(cfg_local):
    """工厂函数"""
    if 'timemixer' in cfg_local:
        tm_cfg = cfg_local['timemixer']
    else:
        tm_cfg = GLOBAL_CFG.get('timemixer', {'hidden_size': 128, 'seq_len': 384, 'pred_len': 96})

    data_shape = GLOBAL_CFG['data_shape'] if 'data_shape' in GLOBAL_CFG else cfg_local.get('data_shape')
    target_size = GLOBAL_CFG.get('target_size', 1)

    hidden_size = tm_cfg.get('hidden_size', 128)
    seq_len = tm_cfg.get('seq_len', 384)
    pred_len = tm_cfg.get('pred_len', 96)

    model = TimeMixer(data_shape, hidden_size, target_size, seq_len, pred_len)
    model.apply(init_param)
    return model
