"""Step 2 of the small-scale validation, on real windows. Nothing here is a forecast result.

--data-stats  no training. Over the windows the small-data runs use: how many queries sit on the sigma^+
              floor, how large the normalised targets get, how long the sequences are.
otherwise     trains one arm on 64 fixed training windows (same windows for every arm, seed 0) with the
              optimiser settings of its config, and scores it on those same 64 windows.

Pass criteria, from CHANGE_PROPOSAL.md section 9, fixed before the first run:
  fit    nRMSE on the 64 windows is below half of Last's nRMSE on them
  slope  at t = 0 the output falls one for one with a query's own noise: slope in [-1.1, -0.9]
         (flow arms only; the regression arm has no noise)

python experiments/joint_denoiser_20261216/overfit_check.py --config configs/joint_noise.yml --output <file.json>
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import train  # noqa: E402
import train_denoiser as td  # noqa: E402
from casas.joint_denoiser import JointConfig  # noqa: E402
from casas.last_prediction import query_last  # noqa: E402
from casas.sample_device_normalization import normalize_context  # noqa: E402

LEVELS = (0.5, 0.9, 0.99, 0.999, 1.0)


def quantiles(x):
    x = x.double().sort().values
    return {f'{q:g}': float(x[min(int(q * len(x)), len(x) - 1)]) for q in LEVELS}


def data_stats(dm, floor):
    report = {}
    for split in ('train', 'val', 'test'):
        keep = {k: [] for k in ('floored', 'few', 'no_history', 'y_floor', 'y_old', 'y_last')}
        context, query, total = [], [], []
        for b in getattr(dm, split + '_dataloader')():
            v, ids, y = ~b['query_mask'].bool(), b['query_sensor'], b['target_reg'].squeeze(-1)
            _, new = normalize_context(b, len(dm.sensor_vocab), std_floor=floor)
            _, old = normalize_context(b, len(dm.sensor_vocab))
            last = query_last(b, len(dm.sensor_vocab))
            ids = ids.masked_fill(~v, 0)
            mean, std, few = new.mean.gather(1, ids), new.std.gather(1, ids), new.count.gather(1, ids) < 2
            center = torch.where(last.has_history, last.value.squeeze(-1), mean)
            for key, value in dict(floored=~few & (std <= floor), few=few, no_history=~last.has_history,
                                   y_floor=((y - mean) / std).abs(), y_last=((y - center) / std).abs(),
                                   y_old=((y - mean) / old.std.gather(1, ids)).abs()).items():
                keep[key].append(value[v])
            context.append((~b['context_mask'].bool()).sum(1))
            query.append(v.sum(1))
            total.append(torch.tensor([b['context_mask'].shape[1] + v.shape[1]]))  # padded length of the batch
        keep = {k: torch.cat(x) for k, x in keep.items()}
        report[split] = dict(
            windows=int(sum(len(x) for x in context)), queries=len(keep['few']),
            share_at_floor=float(keep['floored'].float().mean()),
            share_fewer_than_2_readings=float(keep['few'].float().mean()),
            share_without_history=float(keep['no_history'].float().mean()),
            abs_target_with_floor=quantiles(keep['y_floor']), abs_target_old_rule=quantiles(keep['y_old']),
            abs_target_centred_on_last=quantiles(keep['y_last']),
            context_events=quantiles(torch.cat(context)), query_events=quantiles(torch.cat(query)),
            padded_batch_length=quantiles(torch.cat(total)))
        print(split, json.dumps(report[split]), flush=True)
    return report


def noise_slope(model, batch, rng, draws=256):
    """Least-squares slope of the output on the query's own noise at t = 0, one value per query."""
    condition = model.encode(batch)
    v = condition.valid
    e, o = [], []
    with torch.no_grad():
        for _ in range(draws):
            noise = torch.randn(v.shape, device=v.device, generator=rng)
            e.append(noise[v])
            o.append(model.denoise(noise.masked_fill(~v, 0), noise.new_zeros(len(noise)), condition)[v])
    e, o = torch.stack(e).double(), torch.stack(o).double()
    e, o = e - e.mean(0), o - o.mean(0)
    per_query = (e * o).sum(0) / e.square().sum(0)
    return dict(pooled=float((e * o).sum() / e.square().sum()),
                p10=float(per_query.quantile(0.1)), p90=float(per_query.quantile(0.9)))


def overfit(cfg, dm, device, windows, steps, max_minutes, every):
    model = td.build_model(cfg, dm, device)
    chosen = torch.randperm(len(dm.train_dataset), generator=torch.Generator().manual_seed(0))[:windows].tolist()
    loader = dm.train_dataloader()
    cpu = loader.collate_fn([dm.train_dataset[i] for i in chosen])
    batch = td.move(cpu, device)
    optimizer = td.create_optimizer(model, cfg['optimizer'])
    warmup = td.Warmup(optimizer, cfg['train'].get('warmup_steps', 0))
    average = td.WeightAverage(model, cfg['train']['ema_decay'])
    flow = model.cfg.objective == 'flow'
    rng = torch.Generator(device=device).manual_seed(1)
    history, recent, started = [], [], time.monotonic()
    tick = started
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss, _ = model.loss(batch, generator=rng)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['train']['grad_clip'], error_if_nonfinite=True)
        warmup.step()
        optimizer.step()
        average.update(model)
        recent.append(loss.detach())
        if step % every and step != steps:
            continue
        mean_loss = float(torch.stack(recent).mean())  # waits for the GPU, so the timing is honest
        step_ms = 1000 * (time.monotonic() - tick) / len(recent)
        recent = []
        with average.applied(model):
            model.eval()
            r = td.evaluate(model, [cpu], dm, device, model.cfg.evaluation_seed,
                            num_samples=model.cfg.val_num_samples, steps=model.cfg.val_sampling_steps)
            slope = noise_slope(model, batch, torch.Generator(device=device).manual_seed(2)) if flow else None
        g = r['groups']['all']
        row = dict(step=step, loss=mean_loss, nrmse=g['nrmse'], last_nrmse=g['last_nrmse'],
                   ratio=g['nrmse'] / g['last_nrmse'], crps=r['empirical_crps_train_z'], slope=slope,
                   train_step_ms=step_ms, eval_seconds=r['seconds'], minutes=(time.monotonic() - started) / 60)
        row['fit_pass'] = row['ratio'] < 0.5
        row['slope_pass'] = -1.1 <= slope['pooled'] <= -0.9 if flow else None
        history.append(row)
        print(json.dumps(row), flush=True)
        if row['minutes'] > max_minutes:
            print('TIME_LIMIT', flush=True)
            break
        tick = time.monotonic()
    final = history[-1]
    houses = {k: v for k, v in r['groups'].items() if k.startswith('house:')}
    return dict(passed=final['fit_pass'] and final['slope_pass'] is not False, final=final, history=history,
                houses=houses, windows=windows, queries=g['n'],
                batch_shape=dict(context=cpu['context_mask'].shape[1], query=cpu['query_mask'].shape[1]),
                parameters=sum(p.numel() for p in model.parameters()),
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--data-stats', action='store_true')
    parser.add_argument('--windows', type=int, default=64)
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--every', type=int, default=1000, help='score every this many steps')
    parser.add_argument('--max-minutes', type=float, default=15)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error(f'{args.output} exists')
    cfg = train.load_config(args.config)
    td.validate_config(cfg)
    train.set_random_seed(cfg['control']['seed'])
    dm = td.create_data(cfg)
    if args.data_stats:
        result = data_stats(dm, JointConfig(**cfg['joint']).std_floor)
    else:
        device = train.resolve_training_device(cfg['train'])
        result = overfit(cfg, dm, device, args.windows, args.steps, args.max_minutes, args.every)
        print('PASSED' if result['passed'] else 'NOT PASSED', args.config, flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    td.save_json(Path(args.output), dict(config=args.config, joint=cfg['joint'], result=result))


if __name__ == '__main__':
    main()
