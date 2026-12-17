"""Step 1 of the small-scale validation: can the single-sequence denoiser learn a known distribution?

Four synthetic devices. Given the last reading l of its device, a future reading y follows
  device 0  N(0.9 l, 0.2^2)              almost Last
  device 1  N(0.5, 0.6^2)                ignores the context
  device 2  N(0.5 l, 0.3^2)              half of Last
  device 3  l w.p. 0.7, l + 1.5 w.p. 0.3 two modes
so the model has to find the last reading of the right device among the context tokens.

--truth window    the law above holds in window coordinates: l and y are measured from the device's
                  mean in units of its sigma^+ inside the context window. Tests the implementation.
--truth absolute  the law holds in train-z units. The formula normalises every window and never tells
                  the model the removed mean and sigma^+, so a pull towards a fixed level cannot be
                  learned. This was the first version of the check (2026-12-16) and it fails.
--level-input     diagnostic only: adds a linear map of (mean, log sigma^+) to the query tokens.
                  Not part of the confirmed formula, lives only in this script.

Pass criteria, fixed before the first run (held-out windows, every device separately):
  mean  RMSE of the sample mean is less than 5% above the RMSE of the true conditional mean
  std   average sample std is within 5% of the true conditional std (flow arms only)

CPU only:  python experiments/joint_denoiser_20261216/synthetic_check.py --output <file.json>
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from casas.joint_denoiser import JointConfig, JointDenoiser  # noqa: E402
from casas.last_prediction import query_last  # noqa: E402
from casas.sample_device_normalization import normalize_context  # noqa: E402
from train_denoiser import Warmup, WeightAverage  # noqa: E402

SLOPE = torch.tensor([0.9, 0.0, 0.5, 1.0])
SHIFT = torch.tensor([0.0, 0.5, 0.0, 0.45])
STD = torch.tensor([0.2, 0.6, 0.3, 1.5 * (0.7 * 0.3) ** 0.5])
DEVICES, CONTEXT, QUERY = 4, 24, 6


class LevelInputDenoiser(JointDenoiser):
    """Diagnostic: the query token also knows the mean and sigma^+ that were normalised away."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.level_in = torch.nn.Linear(2, self.cfg.d_model)

    def encode(self, batch):
        c = super().encode(batch)
        _, stats = normalize_context(batch, self.num_sensors, std_floor=self.cfg.std_floor)
        mean, std = (v.gather(1, batch['query_sensor']) for v in (stats.mean, stats.std))
        level = torch.stack((mean, std.log()), dim=-1)
        return c._replace(query_tokens=c.query_tokens + self.level_in(level))


def make_batch(size, rng, truth):
    """Returns a batch in the data module's format plus the true conditional mean and std."""
    def rand(*shape):
        return torch.rand(*shape, generator=rng)

    anchor = 86400.0 * 7 * rand(size).double()
    context_time = anchor[:, None] - (21600 * rand(size, CONTEXT).double()).sort(dim=1, descending=True).values
    query_time = anchor[:, None] + (1800 * rand(size, QUERY).double()).sort(dim=1).values
    context_sensor = torch.randint(DEVICES, (size, CONTEXT), generator=rng)
    level = torch.randn(size, DEVICES, generator=rng)
    value = level.gather(1, context_sensor) + 0.5 * torch.randn(size, CONTEXT, generator=rng)
    lengths = torch.randint(12, CONTEXT + 1, (size, 1), generator=rng)
    context_mask = torch.arange(CONTEXT)[None] < CONTEXT - lengths  # left padding
    query_sensor = torch.randint(DEVICES, (size, QUERY), generator=rng)
    batch = dict(anchor_time=anchor, context_sensor=context_sensor, context_value=value[..., None],
                 context_time=context_time, context_mask=context_mask, query_sensor=query_sensor,
                 query_time=query_time, query_mask=torch.zeros(size, QUERY, dtype=torch.bool))
    last = query_last(batch, DEVICES)
    batch['query_mask'] = ~last.has_history  # keep only queries whose truth is defined
    l, center, scale = last.value.squeeze(-1), 0.0, torch.ones(size, QUERY)
    if truth == 'window':
        _, stats = normalize_context(batch, DEVICES, std_floor=JointConfig().std_floor)
        center, scale = stats.mean.gather(1, query_sensor), stats.std.gather(1, query_sensor)
        l = (l - center) / scale
    mean, std = SLOPE[query_sensor] * l + SHIFT[query_sensor], STD[query_sensor]
    gaussian = mean + std * torch.randn(size, QUERY, generator=rng)
    two_modes = l + 1.5 * (rand(size, QUERY) < 0.3)
    target = torch.where(query_sensor == 3, two_modes, gaussian)
    batch['target_reg'] = (center + scale * target)[..., None]
    mean, std = center + scale * mean, scale * std
    batch['mask_reg'] = ~batch['query_mask']
    return batch, mean, std


def exact_euler_std(true_std, steps):
    """Std ratio after uniform Euler steps along the exact velocity field of a Gaussian target."""
    m = 1.0
    for k in range(steps):
        t = k / steps
        m *= 1 + (t * true_std ** 2 - (1 - t)) / ((1 - t) ** 2 + (t * true_std) ** 2) / steps
    return abs(m) / true_std


def run(arm, steps, seed, truth, level_input, windows, samples, sampling_steps):
    flow = arm != 'joint_det'
    budget = {} if flow else dict(sampling_steps=1, num_samples=1, val_sampling_steps=1, val_num_samples=1)
    cfg = JointConfig(objective='flow' if flow else 'regression',
                      target_center='last' if arm == 'joint_noise_dlast' else 'mean',
                      d_model=64, layers=3, heads=4, **budget)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = (LevelInputDenoiser if level_input else JointDenoiser)(cfg, DEVICES, device_embedding_mode='learned')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    warmup, average = Warmup(optimizer, 200), WeightAverage(model, 0.999)
    started, window = time.monotonic(), []
    for step in range(1, steps + 1):
        batch, _, _ = make_batch(128, rng, truth)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model.loss(batch, generator=rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        warmup.step()
        optimizer.step()
        average.update(model)
        window.append(float(loss.detach()))
        if step % 500 == 0:
            print(f'{arm} step {step} loss {sum(window) / len(window):.4f} '
                  f'{time.monotonic() - started:.0f}s', flush=True)
            window = []
    batch, mean, std = make_batch(windows, torch.Generator().manual_seed(10_000 + seed), truth)
    model.eval()
    results = []
    for k in sampling_steps if flow else [1]:
        with average.applied(model):
            out = model.sample(batch, num_samples=samples if flow else 1, steps=k,
                               generator=torch.Generator().manual_seed(seed))
        devices = score(arm, batch, mean, std, out, flow, k)
        results.append(dict(
            arm=arm, truth=truth, level_input=level_input, steps=steps, seed=seed, sampling_steps=k,
            samples=samples if flow else 1, windows=windows, seconds=time.monotonic() - started,
            parameters=sum(p.numel() for p in model.parameters()), devices=devices,
            passed=all(r['mean_pass'] and r.get('std_pass', True) for r in devices)))
    return results


def score(arm, batch, mean, std, out, flow, k):
    valid = batch['mask_reg']
    draws = out['samples'].transpose(1, 2)
    y, pred = batch['target_reg'].squeeze(-1), out['prediction'].squeeze(-1)
    last = query_last(batch, DEVICES).value.squeeze(-1)
    devices = []
    for d in range(DEVICES):
        pick = valid & (batch['query_sensor'] == d)
        # E[(pred - y)^2] = std^2 + (pred - mean)^2, so no label noise enters the comparison.
        excess = ((std[pick] ** 2 + (pred - mean)[pick] ** 2).mean() / (std[pick] ** 2).mean()).sqrt() - 1
        row = dict(device=d, n=int(pick.sum()), rmse_excess=float(excess),
                   mean_error_rms=float((pred - mean)[pick].square().mean().sqrt()),
                   true_std=float(std[pick].mean()),
                   last_rmse=float((last - y)[pick].square().mean().sqrt()),
                   model_rmse=float((pred - y)[pick].square().mean().sqrt()))
        row['mean_pass'] = row['rmse_excess'] < 0.05
        if flow:
            row['std_ratio'] = float(draws[pick].std(dim=-1).mean() / std[pick].mean())
            row['std_pass'] = abs(row['std_ratio'] - 1) < 0.05
            if d != 3:  # Gaussian devices: what a perfect network would give with k Euler steps
                row['std_ratio_exact_field'] = exact_euler_std(float(STD[d]), k)
        devices.append(row)
        print(arm, f'K={k}', json.dumps(row), flush=True)
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', default=['joint_noise', 'joint_det', 'joint_noise_dlast'])
    parser.add_argument('--truth', choices=('window', 'absolute'), default='window')
    parser.add_argument('--level-input', action='store_true')
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--windows', type=int, default=1000, help='held-out windows')
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--sampling-steps', type=int, nargs='+', default=[20])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    results = [r for arm in args.arms for r in run(arm, args.steps, args.seed, args.truth, args.level_input,
                                                   args.windows, args.samples, args.sampling_steps)]
    print('PASSED', {(r['arm'], r['sampling_steps']): r['passed'] for r in results})
    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
