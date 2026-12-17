"""Single-sequence denoiser: context and query events are one token sequence.

Formulas: experiments/joint_denoiser_20261216/CHANGE_PROPOSAL.md, section 3.
There is no context tower, no retrieval injection and no hypernetwork readout.
Every valid token attends to every valid token; only query tokens are noised,
updated and scored. No parameter depends on a sequence position or length, so
batches may be padded on either side and to any length.

Layout follows the public MiniMax-H3 transformer (diffusers): one packed
sequence, full attention, a flow time per token (context fixed at 1 = clean),
role-specific AdaLN, shared attention and feed-forward weights.

objective:
  flow        x_0 = eps,  network output ~ y - x_0,  Euler sampling
  regression  x_0 = 0 and t = 0 always, network output ~ y in a single pass
target_center:
  mean  y is measured from the device mean inside the context window
  last  y is measured from the device's last context reading (mean if it has none)
level_input:
  False  the network never sees the mean and sigma^+ that the window normalisation removes
  True   q_n += W_l [mu_n, log sigma^+_n], so it can tell whether a device is above its usual level
"""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from .dual_tower_model import SharedDeviceEmbedding, _infer_anchor_time
from .flow_matching import require_finite
from .last_prediction import query_last
from .query_denoiser import FlowDenoiser
from .sample_device_normalization import normalize_context

OBJECTIVES = ('flow', 'regression')
TARGET_CENTERS = ('mean', 'last')
DAY, WEEK = 86400.0, 604800.0
CONTEXT, QUERY = 0, 1  # roles


@dataclass(frozen=True)
class JointConfig:
    objective: str = 'flow'
    target_center: str = 'mean'
    level_input: bool = False
    d_model: int = 128
    layers: int = 4
    heads: int = 4
    ffn_mult: int = 4
    time_dim: int = 64
    std_floor: float = 0.1
    rope_min_period_sec: float = 60.0
    rope_max_period_sec: float = DAY
    sampling_steps: int = 10
    num_samples: int = 50
    sample_chunk_size: int = 10
    val_sampling_steps: int = 10
    val_num_samples: int = 10
    val_batch_stride: int = 1
    evaluation_seed: int = 20261021
    loss_space: str = 'fixed_train_z'
    aggregate: str = 'mean'
    intermediate_t: tuple = ()

    def __post_init__(self):
        for key, allowed in (('objective', OBJECTIVES), ('target_center', TARGET_CENTERS),
                             ('loss_space', ('sample_device', 'fixed_train_z')),
                             ('aggregate', ('mean', 'median'))):
            if getattr(self, key) not in allowed:
                raise ValueError(f'{key} must be one of {allowed}')
        if not isinstance(self.level_input, bool):
            raise ValueError('level_input must be true or false')
        for key in ('d_model', 'layers', 'heads', 'ffn_mult', 'time_dim', 'sampling_steps',
                    'num_samples', 'sample_chunk_size', 'val_sampling_steps', 'val_num_samples',
                    'val_batch_stride'):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.d_model % self.heads or (self.d_model // self.heads) % 2:
            raise ValueError('d_model / heads must be an even integer (rotary pairs)')
        if self.time_dim < 4 or self.time_dim % 2:
            raise ValueError('time_dim must be even and at least 4')
        if not self.std_floor > 0:
            raise ValueError('std_floor must be positive')
        if not 0 < self.rope_min_period_sec < self.rope_max_period_sec:
            raise ValueError('Rotary periods must satisfy 0 < min < max')
        if self.objective == 'regression' and {self.sampling_steps, self.num_samples,
                                               self.val_sampling_steps, self.val_num_samples} != {1}:
            raise ValueError('regression is a single deterministic pass: steps and samples must be 1')
        ts = tuple(float(t) for t in self.intermediate_t)
        if any(not (0 < t < 1) for t in ts):
            raise ValueError('intermediate_t entries must lie strictly inside (0,1)')
        object.__setattr__(self, 'intermediate_t', ts)

    # Read by FlowDenoiser and by the evaluation report.
    @property
    def param(self):
        return 'velocity' if self.objective == 'flow' else 'x1'

    @property
    def train_time_mode(self):
        return 'uniform' if self.objective == 'flow' else 'zero'

    @property
    def x0_mode(self):
        return 'gaussian' if self.objective == 'flow' else 'zero'


class JointCondition(NamedTuple):
    context_tokens: torch.Tensor  # [B,L,D] clean context tokens c_l
    query_tokens: torch.Tensor    # [B,N,D] query tokens q_n without the w_x x_t + b_x term
    rope_cos: torch.Tensor        # [B,L+N,D/(2H)]
    rope_sin: torch.Tensor        # [B,L+N,D/(2H)]
    visible: torch.Tensor         # [B,L+N] True = real event, False = padding
    valid: torch.Tensor           # [B,N]
    mean: torch.Tensor            # [B,N] centre of the target, fixed train-z units
    std: torch.Tensor             # [B,N] sigma^+, fixed train-z units
    has_history: torch.Tensor     # [B,N]


def rotate(x, cos, sin):
    """x [B,H,S,2R]; cos/sin [B,S,R]. Rotates channel pairs (r, R + r) by the token's angle."""
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class JointBlock(nn.Module):
    """AdaLN-zero transformer block; context and query differ only in their AdaLN projection."""

    def __init__(self, d, heads, ffn_mult):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))
        self.adaln = nn.ModuleList([nn.Linear(d, 6 * d) for _ in (CONTEXT, QUERY)])
        for layer in self.adaln:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def attention(self, s, cos, sin, attn_mask):
        b, n, d = s.shape
        q, k, v = self.qkv(s).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, attn_mask=attn_mask)
        return self.out(h.transpose(1, 2).reshape(b, n, d))

    def forward(self, s, psi_context, psi_query, length, cos, sin, attn_mask):
        """s [B,L+N,D] with the L context tokens first; psi_* broadcast to [B,1,D]."""
        parts = [self.adaln[CONTEXT](psi_context).chunk(6, dim=-1), self.adaln[QUERY](psi_query).chunk(6, dim=-1)]

        def per_role(x, fn):
            return torch.cat((fn(x[:, :length], parts[CONTEXT]), fn(x[:, length:], parts[QUERY])), dim=1)

        h = per_role(self.norm1(s), lambda x, p: x * (1 + p[0]) + p[1])
        s = s + per_role(self.attention(h, cos, sin, attn_mask), lambda x, p: p[2] * x)
        h = per_role(self.norm2(s), lambda x, p: x * (1 + p[3]) + p[4])
        return s + per_role(self.ffn(h), lambda x, p: p[5] * x)


class JointDenoiser(FlowDenoiser):
    def __init__(self, cfg: JointConfig, num_sensors, device_embedding_mode='semantic',
                 semantic_device_embedding_path='', semantic_device_names=None):
        super().__init__()
        self.cfg = cfg
        self.num_sensors = int(num_sensors)
        d = cfg.d_model
        self.device_embedding = SharedDeviceEmbedding(
            self.num_sensors, d, mode=device_embedding_mode,
            semantic_embedding_path=semantic_device_embedding_path, sensor_names=semantic_device_names)
        self.value_in = nn.Linear(1, d)   # w_v, b_v
        self.noise_in = nn.Linear(1, d)   # w_x, b_x
        self.phase_in = nn.Linear(4, d)   # P(tau)
        self.role = nn.Parameter(torch.randn(2, d) * 0.02)
        self.history_flag = nn.Embedding(2, d)
        nn.init.normal_(self.history_flag.weight, std=0.02)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_dim, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU())
        half = cfg.time_dim // 2
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(half) / half))
        pairs = d // cfg.heads // 2
        ratio = torch.linspace(0, 1, pairs, dtype=torch.float64)
        periods = cfg.rope_min_period_sec * (cfg.rope_max_period_sec / cfg.rope_min_period_sec) ** ratio
        self.register_buffer('omega', 2 * math.pi / periods)  # float64, radians per second
        self.blocks = nn.ModuleList([JointBlock(d, cfg.heads, cfg.ffn_mult) for _ in range(cfg.layers)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.final_adaln = nn.Linear(d, 2 * d)
        self.head = nn.Linear(d, 1)
        for layer in (self.final_adaln, self.head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        # Created last: with the same seed every other weight starts as it does without this input.
        self.level_in = nn.Linear(2, d, bias=False) if cfg.level_input else None  # W_l

    def preflight_groups(self):
        """Parameter prefix -> must its gradient be non-zero before the first update?"""
        # Everything before the zero-initialised head gets gradient only after it moves.
        zero_at_start = ('device_embedding.', 'value_in.', 'noise_in.', 'phase_in.', 'role',
                         'history_flag.', 'time_mlp.', 'blocks.', 'final_adaln.')
        if self.level_in is not None:
            zero_at_start += ('level_in.',)
        return {'head.': True, **{prefix: False for prefix in zero_at_start}}

    # ------------------------------------------------------------------ encode
    def encode(self, batch) -> JointCondition:
        """Labels are never read. Padding content is replaced before it is used."""
        context_pad, query_pad = batch['context_mask'].bool(), batch['query_mask'].bool()
        valid = ~query_pad
        clean = {'context_mask': context_pad, 'query_mask': query_pad,
                 'context_value': batch['context_value']}
        for prefix, pad in (('context', context_pad), ('query', query_pad)):
            clean[prefix + '_sensor'] = batch[prefix + '_sensor'].long().masked_fill(pad, 0)
            clean[prefix + '_time'] = batch[prefix + '_time'].double().masked_fill(pad, 0)
        anchor = batch.get('anchor_time')
        if anchor is None:
            anchor = _infer_anchor_time(clean['context_time'], context_pad)
        normalized, stats = normalize_context(clean, self.num_sensors, std_floor=self.cfg.std_floor)
        ids = clean['query_sensor']
        mean, std = stats.mean.gather(1, ids), stats.std.gather(1, ids)
        level = torch.stack((mean, std.log()), dim=-1)  # always the window mean, whatever the target centre
        last = query_last(clean, self.num_sensors)
        if self.cfg.target_center == 'last':
            mean = torch.where(last.has_history, last.value.squeeze(-1), mean)

        context = (self.value_in(normalized['context_value']) + self.device_embedding(clean['context_sensor'])
                   + self.phase(clean['context_time']) + self.role[CONTEXT])
        query = (self.device_embedding(ids) + self.phase(clean['query_time']) + self.role[QUERY]
                 + self.history_flag(last.has_history.long()))
        if self.level_in is not None:
            query = query + self.level_in(level)
        require_finite('context tokens', context)
        require_finite('query tokens', query)

        seconds = torch.cat((clean['context_time'], clean['query_time']), dim=1) - anchor.double().view(-1, 1)
        visible = torch.cat((~context_pad, valid), dim=1)
        angles = seconds.masked_fill(~visible, 0).unsqueeze(-1) * self.omega
        return JointCondition(
            context_tokens=context, query_tokens=query,
            rope_cos=angles.cos().to(context.dtype), rope_sin=angles.sin().to(context.dtype), visible=visible,
            valid=valid, mean=mean.masked_fill(query_pad, 0), std=std.masked_fill(query_pad, 1),
            has_history=last.has_history & valid)

    def phase(self, seconds):
        """Time of day and day of week. Seconds count from a Monday 00:00 local time (dataset.py)."""
        parts = []
        for period in (DAY, WEEK):
            angle = torch.remainder(seconds, period) * (2 * math.pi / period)
            parts += [angle.sin(), angle.cos()]
        return self.phase_in(torch.stack(parts, dim=-1).to(self.phase_in.weight.dtype))

    @staticmethod
    def without_context(condition: JointCondition) -> JointCondition:
        """Diagnostic: hide every context token. mean/std (and level_input) still come from the context."""
        visible = condition.visible.clone()
        visible[:, :condition.context_tokens.shape[1]] = False
        return condition._replace(visible=visible)

    # ----------------------------------------------------------------- network
    def flow_time(self, time):
        angles = time[:, None] * 1000 * self.frequencies[None, :]
        return self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))[:, None]  # [.,1,D]

    def denoise(self, x, time, condition: JointCondition):
        """x [M,N] flow state, time [M] in [0,1); condition already expanded to M rows."""
        valid = condition.valid
        if x.shape != valid.shape or time.shape != x.shape[:1]:
            raise ValueError('Expected x/valid [M,N] and flow time [M]')
        length = condition.context_tokens.shape[1]
        query = condition.query_tokens + self.noise_in(x.masked_fill(~valid, 0).unsqueeze(-1))
        s = torch.cat((condition.context_tokens, query), dim=1)  # [M,L+N,D]
        psi_context, psi_query = self.flow_time(time.new_ones(1)), self.flow_time(time)
        attn_mask = condition.visible[:, None, None, :]  # every token may look at every real event
        for block in self.blocks:
            s = block(s, psi_context, psi_query, length, condition.rope_cos, condition.rope_sin, attn_mask)
        scale, shift = self.final_adaln(psi_query).chunk(2, dim=-1)
        out = self.head(self.final_norm(s[:, length:]) * (1 + scale) + shift)
        return out.squeeze(-1).masked_fill(~valid, 0)

    def x0(self, condition: JointCondition, noise):
        start = noise if self.cfg.objective == 'flow' else torch.zeros_like(noise)
        return start.masked_fill(~condition.valid, 0)
