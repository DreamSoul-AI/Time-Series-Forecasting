"""Conditional velocity Flow Matching on B's padded Query vector.

Paper convention: x_t=(1-t)*noise+t*target, target velocity=target-noise.
This is NOT the released Sundial endpoint-prediction/fixed-noise sampler.
All targets and flow states live in B's per-sample per-device coordinates.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn


@dataclass(frozen=True)
class FlowConfig:
    width: int = 768
    depth: int = 3
    condition_per_query: int = 16
    time_dim: int = 64
    sampling_steps: int = 50
    num_samples: int = 20
    sample_chunk_size: int = 20
    evaluation_seed: int = 20261021
    loss_space: str = "sample_device"

    def __post_init__(self):
        if self.loss_space not in ("sample_device", "fixed_train_z"):
            raise ValueError("loss_space must be sample_device or fixed_train_z")
        for key in ('width', 'depth', 'condition_per_query', 'time_dim',
                    'sampling_steps', 'num_samples', 'sample_chunk_size'):
            value = getattr(self, key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if self.time_dim < 4 or self.time_dim % 2:
            raise ValueError('time_dim must be even and at least 4')


def require_finite(name, value):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f'Nonfinite {name}; refusing a silent NaN/Inf run')


class AdaLNBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.normal_(self.modulation[-1].weight, std=0.01)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition):
        shift, scale, gate = self.modulation(condition).chunk(3, dim=-1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class QueryFlowHead(nn.Module):
    """Fixed-slot joint MLP; not independent scalar flows or mean-pooled h.

    A shared per-query projection reduces condition width; flattening retains
    slot alignment. Global projections mix the future coordinates jointly.
    Explicit masks distinguish true zero values from inactive padding.
    """
    def __init__(self, query_len, hidden_dim, cfg: FlowConfig):
        super().__init__()
        if cfg.width < query_len:
            raise ValueError('Joint flow width must cover query_len: a narrower fixed output '
                             'projection would restrict velocities to a low-rank subspace')
        self.query_len = query_len
        self.cfg = cfg
        self.local_condition = nn.Linear(hidden_dim, cfg.condition_per_query)
        self.condition_projection = nn.Linear(query_len * cfg.condition_per_query, cfg.width)
        self.mask_projection = nn.Linear(query_len, cfg.width, bias=False)
        self.value_projection = nn.Linear(query_len, cfg.width)
        self.time_mlp = nn.Sequential(nn.Linear(cfg.time_dim, cfg.width), nn.SiLU(),
                                      nn.Linear(cfg.width, cfg.width))
        frequencies = torch.exp(-math.log(10000) * torch.arange(cfg.time_dim // 2)
                                / (cfg.time_dim // 2))
        self.register_buffer('frequencies', frequencies)
        self.blocks = nn.ModuleList([AdaLNBlock(cfg.width) for _ in range(cfg.depth)])
        self.final_norm = nn.LayerNorm(cfg.width, elementwise_affine=False)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.output = nn.Linear(cfg.width, query_len)
        # Small nonzero initialization lets gradients reach the history encoder
        # on the first step (unlike a completely zero output/modulation stack).
        nn.init.normal_(self.final_modulation[-1].weight, std=0.01)
        nn.init.zeros_(self.final_modulation[-1].bias)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def prepare_condition(self, h, valid):
        if h.ndim != 3 or h.shape[:2] != valid.shape or h.shape[1] != self.query_len:
            raise ValueError('Expected aligned h [B,N,D] and valid [B,N] at configured N')
        h = h.masked_fill(~valid.unsqueeze(-1), 0)
        local = self.local_condition(h).masked_fill(~valid.unsqueeze(-1), 0)
        return self.condition_projection(local.flatten(1)) + self.mask_projection(valid.to(h.dtype))

    def velocity(self, x, time, condition, valid):
        if x.shape != valid.shape or x.shape[1] != self.query_len or time.shape != x.shape[:1]:
            raise ValueError('Expected x/valid [B,N] and flow time [B]')
        x = x.masked_fill(~valid, 0)
        angles = time[:, None] * 1000 * self.frequencies[None, :]
        time_embedding = self.time_mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))
        c = condition + time_embedding
        z = self.value_projection(x)
        for block in self.blocks:
            z = block(z, c)
        shift, scale = self.final_modulation(c).chunk(2, dim=-1)
        out = self.output(self.final_norm(z) * (1 + scale) + shift)
        return out.masked_fill(~valid, 0)


class FlowCondition(NamedTuple):
    hidden: torch.Tensor
    valid: torch.Tensor
    mean: torch.Tensor
    std: torch.Tensor


class FlowForecaster(nn.Module):
    def __init__(self, backbone, cfg: FlowConfig):
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg
        self.head = QueryFlowHead(backbone.cfg.pred_len, backbone.cfg.d_model, cfg)

    def encode(self, batch):
        h, stats = self.backbone.encode_flow_condition(batch)
        valid = ~batch['query_mask'].bool()
        ids = batch['query_sensor'].long().masked_fill(~valid, 0)
        mean = stats.mean.gather(1, ids).masked_fill(~valid, 0)
        std = stats.std.gather(1, ids).masked_fill(~valid, 1)
        require_finite('history condition', h)
        return FlowCondition(h, valid, mean, std)

    @staticmethod
    def normalize_target(batch, condition):
        valid = condition.valid
        # A joint supervised flow needs a target for every active coordinate.
        # Masking only the loss while interpolating unknown targets would leak
        # placeholders into the other coordinates. B's event_query supplies all.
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
            time = torch.rand(y.shape[0], device=y.device, dtype=y.dtype, generator=generator)
        if noise.shape != y.shape or time.shape != y.shape[:1]:
            raise ValueError('Noise/time shape mismatch')
        if not ((time >= 0) & (time < 1)).all():
            raise ValueError('Training flow time must lie in [0,1)')
        noise = noise.masked_fill(~valid, 0)
        x = ((1 - time[:, None]) * noise + time[:, None] * y).masked_fill(~valid, 0)
        c = self.head.prepare_condition(condition.hidden, valid)
        velocity = self.head.velocity(x, time, c, valid)
        # Boolean indexing, rather than 0*NaN, keeps inactive values out of loss.
        error = velocity[valid] - (y - noise)[valid]
        if self.cfg.loss_space == 'fixed_train_z':
            # z(t) = mean + std*x(t), so dz/dt = std*dx/dt.
            # Mean does not translate velocities. Keep the original valid-token
            # denominator: this is MSE in fixed train-z, not weight-normalized MSE.
            error = error * condition.std[valid].detach()
        loss = error.square().mean()
        require_finite('FM loss', loss)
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
            initial_noise = torch.randn((b, samples, n), device=condition.hidden.device,
                                        dtype=condition.hidden.dtype, generator=generator)
        if initial_noise.shape != (b, samples, n):
            raise ValueError('Initial noise must have shape [B,S,N]')
        # Compute expensive history and condition projections only once.
        base_c = self.head.prepare_condition(condition.hidden, valid)
        chunks = []
        for start in range(0, samples, self.cfg.sample_chunk_size):
            count = min(self.cfg.sample_chunk_size, samples - start)
            active = valid[:, None, :].expand(b, count, n).reshape(b * count, n)
            c = base_c[:, None, :].expand(b, count, -1).reshape(b * count, -1)
            x = initial_noise[:, start:start + count].reshape(b * count, n).masked_fill(~active, 0)
            for k in range(steps):
                t = x.new_full((b * count,), k / steps)
                v = self.head.velocity(x, t, c, active)
                x = (x + v / steps).masked_fill(~active, 0)
            chunks.append(x.reshape(b, count, n))
        normalized = torch.cat(chunks, dim=1)
        require_finite('sampled future', normalized)
        # Restore exactly once to fixed training-period device z units.
        restored = normalized * condition.std[:, None, :] + condition.mean[:, None, :]
        restored = restored.masked_fill(~valid[:, None, :], 0)
        require_finite('restored future', restored)
        return {'samples': restored, 'prediction': restored.mean(dim=1).unsqueeze(-1),
                'sample_normalized_samples': normalized}

    def forward(self, batch):
        if self.training:
            loss, details = self.loss(batch)
            return {'loss': loss, **details}
        return self.sample(batch)
