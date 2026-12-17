"""Query tower as the Flow Matching denoiser (10-25 meeting plan; options a/b/c).

No external FM head. The context tower encodes history once; the B query tower
(PDM blocks + MAHV mid-layer injection + metadata-attention hypernetwork readout)
receives the noisy state x_t instead of only the query embedding and returns
either the velocity (y - x_0) or the endpoint y.

All flow states live in B's per-sample per-device coordinates (same as
flow_matching.py). The loss is optionally rescaled into fixed train-z units.

x0_mode:
  noise_query  (meeting option a)  x_0 = eps, query embedding added at the input
  noise_mid    (meeting option b)  x_0 = eps, query embedding injected after each block
  last         (survey 6.2 #1)     x_0 = last_c + sigma0 * eps, query embedding at the input
param:
  velocity  network output ~ y - x_0, Euler x <- x + v/K
  x1        network output ~ y,       x <- x + (x1_hat - x)/(K - k)
"""
from dataclasses import dataclass
import math
from typing import NamedTuple, Optional

import torch
from torch import nn

from .dual_tower_model import _infer_anchor_time
from .flow_matching import require_finite
from .last_prediction import query_last
from .sample_device_normalization import normalize_context

X0_MODES = ('noise_query', 'noise_mid', 'last')
PARAMS = ('velocity', 'x1')
TRAIN_TIME_MODES = ('uniform', 'zero')


@dataclass(frozen=True)
class DenoiserConfig:
    x0_mode: str = 'last'
    param: str = 'x1'
    sigma0: float = 0.5
    direct_readout: bool = True
    history_flag_embedding: bool = True
    train_time_mode: str = 'uniform'
    time_dim: int = 64
    sampling_steps: int = 50
    num_samples: int = 20
    sample_chunk_size: int = 4
    val_sampling_steps: int = 5
    val_num_samples: int = 4
    val_batch_stride: int = 1
    evaluation_seed: int = 20261021
    loss_space: str = 'fixed_train_z'
    aggregate: str = 'mean'
    intermediate_t: tuple = (0.8, 0.9)

    def __post_init__(self):
        if self.x0_mode not in X0_MODES:
            raise ValueError(f'x0_mode must be one of {X0_MODES}')
        if self.param not in PARAMS:
            raise ValueError(f'param must be one of {PARAMS}')
        if self.train_time_mode not in TRAIN_TIME_MODES:
            raise ValueError(f'train_time_mode must be one of {TRAIN_TIME_MODES}')
        if self.loss_space not in ('sample_device', 'fixed_train_z'):
            raise ValueError('loss_space must be sample_device or fixed_train_z')
        if self.aggregate not in ('mean', 'median'):
            raise ValueError('aggregate must be mean or median')
        if not isinstance(self.sigma0, (int, float)) or isinstance(self.sigma0, bool) or self.sigma0 < 0:
            raise ValueError('sigma0 must be a non-negative number')
        if self.x0_mode != 'last' and self.sigma0 != 0.5:
            raise ValueError('sigma0 only applies to x0_mode=last; leave it at the default otherwise')
        for key in ('time_dim', 'sampling_steps', 'num_samples', 'sample_chunk_size',
                    'val_sampling_steps', 'val_num_samples', 'val_batch_stride'):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.time_dim < 4 or self.time_dim % 2:
            raise ValueError('time_dim must be even and at least 4')
        ts = tuple(float(t) for t in self.intermediate_t)
        if any(not (0 < t < 1) for t in ts):
            raise ValueError('intermediate_t entries must lie strictly inside (0,1)')
        object.__setattr__(self, 'intermediate_t', ts)


class DenoiserCondition(NamedTuple):
    context_hidden: torch.Tensor          # [B,L,D]
    context_mask: Optional[torch.Tensor]  # [B,L] True = padding
    context_sensor: torch.Tensor          # [B,L]
    context_time: torch.Tensor            # [B,L]
    context_value: torch.Tensor           # [B,L,1] sample-device normalized
    context_aux_mask: Optional[torch.Tensor]
    anchor_time: torch.Tensor             # [B]
    base_prediction: Optional[torch.Tensor]
    query_emb: torch.Tensor               # [B,N,D] device + time (+delta, role) embedding
    valid: torch.Tensor                   # [B,N]
    mean: torch.Tensor                    # [B,N] fixed train-z units
    std: torch.Tensor                     # [B,N]
    last: torch.Tensor                    # [B,N] last same-device reading, sample-device coords (0 if none)
    has_history: torch.Tensor             # [B,N]


def _expand(value, count):
    if value is None or count == 1:
        return value
    b = value.shape[0]
    return value[:, None].expand(b, count, *value.shape[1:]).reshape(b * count, *value.shape[1:])


def expand_condition(condition, count: int):
    return type(condition)(*[_expand(v, count) for v in condition])


class FlowDenoiser(nn.Module):
    """Loss and sampler shared by every denoiser. Subclasses provide cfg, encode, x0 and denoise.

    A condition is a NamedTuple of batch-first tensors that has at least
    valid [B,N], mean [B,N], std [B,N] (fixed train-z units).
    """

    @staticmethod
    def normalize_target(batch, condition):
        valid = condition.valid
        if not torch.equal(batch['mask_reg'].bool(), valid):
            raise ValueError('Joint Flow training requires labels for every non-padding Query')
        y = batch['target_reg'].squeeze(-1).masked_fill(~valid, 0)
        require_finite('valid future labels', y)
        y = ((y - condition.mean) / condition.std).masked_fill(~valid, 0)
        require_finite('sample-normalized labels', y)
        return y

    def loss(self, batch, condition=None, generator=None, noise=None, time=None):
        condition = self.encode(batch) if condition is None else condition
        valid = condition.valid
        if not valid.any():
            return None, {'valid_queries': 0, 'max_abs_target': 0.0}
        y = self.normalize_target(batch, condition)
        if noise is None:
            noise = torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
        if time is None:
            if self.cfg.train_time_mode == 'zero':
                time = torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
            else:
                time = torch.rand(y.shape[0], device=y.device, dtype=y.dtype, generator=generator)
        if noise.shape != y.shape or time.shape != y.shape[:1]:
            raise ValueError('Noise/time shape mismatch')
        if not ((time >= 0) & (time < 1)).all():
            raise ValueError('Training flow time must lie in [0,1)')
        x0 = self.x0(condition, noise.masked_fill(~valid, 0))
        x = ((1 - time[:, None]) * x0 + time[:, None] * y).masked_fill(~valid, 0)
        out = self.denoise(x, time, condition)
        target = (y - x0) if self.cfg.param == 'velocity' else y
        error = out[valid] - target[valid]
        if self.cfg.loss_space == 'fixed_train_z':
            error = error * condition.std[valid].detach()
        loss = error.square().mean()
        require_finite('denoiser loss', loss)
        return loss, {'valid_queries': int(valid.sum()),
                      'max_abs_target': float(y[valid].detach().abs().max())}

    @torch.no_grad()
    def sample(self, batch, condition=None, generator=None, num_samples=None,
               steps=None, initial_noise=None):
        if self.training:
            raise RuntimeError('Call eval() before sampling; stochastic backbone dropout must be off')
        condition = self.encode(batch) if condition is None else condition
        valid = condition.valid
        b, n = valid.shape
        samples = self.cfg.num_samples if num_samples is None else num_samples
        steps = self.cfg.sampling_steps if steps is None else steps
        if samples < 1 or steps < 1:
            raise ValueError('Positive sample count and integration steps required')
        if initial_noise is None:
            initial_noise = torch.randn((b, samples, n), device=valid.device,
                                        dtype=condition.std.dtype, generator=generator)
        if initial_noise.shape != (b, samples, n):
            raise ValueError('Initial noise must have shape [B,S,N]')
        snap_steps = {t: int(round(t * steps)) for t in self.cfg.intermediate_t}
        snap_steps = {t: k for t, k in snap_steps.items() if 0 < k < steps}
        snapshots = {t: [] for t in snap_steps}
        chunks = []
        for start in range(0, samples, self.cfg.sample_chunk_size):
            count = min(self.cfg.sample_chunk_size, samples - start)
            c = expand_condition(condition, count)
            x = self.x0(c, initial_noise[:, start:start + count].reshape(b * count, n))
            for k in range(steps):
                t = x.new_full((b * count,), k / steps)
                out = self.denoise(x, t, c)
                if self.cfg.param == 'velocity':
                    x = x + out / steps
                else:
                    x = x + (out - x) / (steps - k)
                x = x.masked_fill(~c.valid, 0)
                for tt, ks in snap_steps.items():
                    if k + 1 == ks:
                        snapshots[tt].append(x.reshape(b, count, n))
            chunks.append(x.reshape(b, count, n))
        normalized = torch.cat(chunks, dim=1)
        require_finite('sampled future', normalized)

        def restore(z):
            r = z * condition.std[:, None, :] + condition.mean[:, None, :]
            return r.masked_fill(~valid[:, None, :], 0)

        restored = restore(normalized)
        require_finite('restored future', restored)
        pred_mean = restored.mean(dim=1)
        pred_median = restored.median(dim=1).values if samples % 2 else restored.quantile(0.5, dim=1)
        prediction = pred_mean if self.cfg.aggregate == 'mean' else pred_median
        intermediate = {f'{t:.2f}': restore(torch.cat(v, dim=1)).mean(dim=1).unsqueeze(-1)
                        for t, v in snapshots.items()}
        return {'samples': restored, 'prediction': prediction.unsqueeze(-1),
                'prediction_mean': pred_mean.unsqueeze(-1), 'prediction_median': pred_median.unsqueeze(-1),
                'intermediate': intermediate, 'sample_normalized_samples': normalized}

    def forward(self, batch):
        if self.training:
            loss, details = self.loss(batch)
            return {'loss': loss, **details}
        return self.sample(batch)


class QueryTowerDenoiser(FlowDenoiser):
    def __init__(self, backbone, cfg: DenoiserConfig):
        super().__init__()
        bcfg = backbone.cfg
        if (not bcfg.sample_device_normalization or bcfg.timemixer_internal_normalization
                or bcfg.last_strategy != 'none' or backbone.prediction_mode != 'query_decoder'
                or backbone.query_decoder_mode != 'metadata_attention_hypernetwork'
                or bcfg.context_backbone != 'timemixer_full'
                or backbone.query_tower_output_head is not None
                or backbone.change_head is not None
                or backbone.bidirectional_injections is not None
                or backbone.query_tower.query_tower_mode not in ('mlp', 'timemixer')):
            raise ValueError('Query-tower denoiser requires the un-gated B architecture')
        self.backbone = backbone
        self.cfg = cfg
        self.num_sensors = bcfg.num_sensors
        d = bcfg.d_model
        self.value_proj = nn.Linear(1, d)
        nn.init.normal_(self.value_proj.weight, std=0.01)
        nn.init.zeros_(self.value_proj.bias)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_dim, d), nn.SiLU(), nn.Linear(d, d))
        frequencies = torch.exp(-math.log(10000) * torch.arange(cfg.time_dim // 2) / (cfg.time_dim // 2))
        self.register_buffer('frequencies', frequencies)
        n_blocks = len(backbone.query_tower.query_blocks)
        if cfg.x0_mode == 'noise_mid':
            # Zero-initialised additive gates: step 0 equals the pure noise path.
            self.mid_gates = nn.Parameter(torch.zeros(n_blocks))
        else:
            self.mid_gates = None
        if cfg.history_flag_embedding:
            self.history_flag = nn.Embedding(2, d)
            nn.init.normal_(self.history_flag.weight, std=0.02)
        else:
            self.history_flag = None
        if cfg.direct_readout:
            # The hypernetwork readout is a weighted sum of context tokens, which
            # cannot express an x_t-dependent term on its own. The direct head
            # lets the output depend on the query state; zero-initialised so the
            # readout starts exactly as B's.
            self.direct_head = nn.Linear(d, 1)
            nn.init.zeros_(self.direct_head.weight)
            nn.init.zeros_(self.direct_head.bias)
        else:
            self.direct_head = None

    # ------------------------------------------------------------------ encode
    def encode(self, batch) -> DenoiserCondition:
        backbone = self.backbone
        keys = ('context_sensor', 'context_value', 'context_time', 'context_mask',
                'context_aux_mask', 'query_sensor', 'query_time', 'query_mask', 'anchor_time')
        clean = {k: batch[k] for k in keys if k in batch}
        for prefix in ('context', 'query'):
            mask = clean[prefix + '_mask'].bool()
            for suffix in ('sensor', 'time'):
                key = prefix + '_' + suffix
                clean[key] = clean[key].masked_fill(mask, 0)
        normalized, stats = normalize_context(clean, backbone.cfg.num_sensors)
        anchor = normalized.get('anchor_time')
        if anchor is None:
            anchor = _infer_anchor_time(normalized['context_time'], normalized.get('context_mask'))
        ctx = backbone.context_tower(
            normalized['context_sensor'], normalized['context_value'], normalized['context_time'],
            anchor_time=anchor, key_padding_mask=normalized.get('context_mask'))
        context_hidden = ctx['context_hidden']
        require_finite('context hidden', context_hidden)
        query_mask = normalized['query_mask'].bool()
        valid = ~query_mask
        query_emb = backbone.query_tower.embed_queries(
            normalized['query_sensor'], normalized['query_time'], anchor_time=anchor,
            query_padding_mask=query_mask, role_emb=backbone.query_role_emb)
        query_emb = query_emb.masked_fill(query_mask.unsqueeze(-1), 0)
        require_finite('query embedding', query_emb)
        ids = normalized['query_sensor'].long().masked_fill(query_mask, 0)
        mean = stats.mean.gather(1, ids).masked_fill(query_mask, 0)
        std = stats.std.gather(1, ids).masked_fill(query_mask, 1)
        # query_last on the normalized batch returns the last reading already in
        # sample-device coordinates; absent history -> 0 (= device mean).
        last = query_last(normalized, backbone.cfg.num_sensors)
        last_c = last.value.squeeze(-1).masked_fill(query_mask, 0)
        has = last.has_history & valid
        return DenoiserCondition(
            context_hidden=context_hidden, context_mask=ctx.get('context_mask'),
            context_sensor=ctx.get('context_token_sensor', normalized['context_sensor']),
            context_time=ctx.get('context_token_time', normalized['context_time']),
            context_value=ctx.get('context_token_value', normalized['context_value']),
            context_aux_mask=normalized.get('context_aux_mask'), anchor_time=anchor,
            base_prediction=ctx.get('timemixer_predicted_steps'),
            query_emb=query_emb, valid=valid, mean=mean, std=std, last=last_c, has_history=has)

    def preflight_groups(self):
        """Parameter prefix -> must its gradient be non-zero before the first update?"""
        # B zero-initialises metadata_hyper_linear and we zero-initialise the direct
        # head, so the query tower only receives gradient after their first update.
        groups = {'value_proj.': False, 'time_mlp.': False, 'backbone.context_tower.': False,
                  'backbone.query_tower.': False, 'backbone.metadata_': True}
        if self.direct_head is not None:
            groups['direct_head.'] = True
        return groups

    @staticmethod
    def without_context(condition: DenoiserCondition) -> DenoiserCondition:
        """Diagnostic: the context tower output is replaced by zeros."""
        return condition._replace(context_hidden=torch.zeros_like(condition.context_hidden))

    # ----------------------------------------------------------------- network
    def time_embedding(self, time):
        angles = time[:, None] * 1000 * self.frequencies[None, :]
        return self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))

    def denoise(self, x, time, condition: DenoiserCondition):
        """x [M,N] flow state, time [M] in [0,1); condition already expanded to M rows."""
        valid = condition.valid
        if x.shape != valid.shape or time.shape != x.shape[:1]:
            raise ValueError('Expected x/valid [M,N] and flow time [M]')
        pad = ~valid
        qt = self.backbone.query_tower
        t_emb = self.time_embedding(time)[:, None, :]
        q = self.value_proj(x.masked_fill(pad, 0).unsqueeze(-1)) + t_emb
        if self.cfg.x0_mode != 'noise_mid':
            q = q + condition.query_emb
        if self.history_flag is not None:
            q = q + self.history_flag(condition.has_history.long())
        q = q.masked_fill(pad.unsqueeze(-1), 0)
        for i in range(len(qt.query_blocks)):
            q = qt.apply_block(i, q + t_emb, pad)
            if self.mid_gates is not None:
                q = q + self.mid_gates[i] * condition.query_emb
            if qt.midlayer_injections is not None:
                q = qt.midlayer_injections[i](q, condition.context_hidden, condition.context_mask, pad)
        q = qt.finalize_queries(q, pad)
        out = self.backbone._query_conditioned_decoder(
            context_hidden=condition.context_hidden, query_vec=q,
            base_prediction=condition.base_prediction, context_mask=condition.context_mask,
            context_sensor=condition.context_sensor, context_aux_mask=condition.context_aux_mask,
            context_time=condition.context_time, context_value=condition.context_value,
            anchor_time=condition.anchor_time)
        if self.direct_head is not None:
            out = out + self.direct_head(q)
        return out.squeeze(-1).masked_fill(pad, 0)

    # -------------------------------------------------------------------- flow
    def x0(self, condition: DenoiserCondition, noise):
        if self.cfg.x0_mode == 'last':
            start = condition.last + self.cfg.sigma0 * noise
        else:
            start = noise
        return start.masked_fill(~condition.valid, 0)
