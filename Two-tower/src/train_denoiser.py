"""Trains one denoiser from scratch. No training without --train.

The config section selects the model:
  denoiser  B whose query tower is the Flow Matching denoiser (casas/query_denoiser.py)
  joint     one sequence of context and query events (casas/joint_denoiser.py)

Mirrors train_flow.py: same data module, B checks, optimizer, checkpoint selection
(validation fixed train-z sample-mean nRMSE), exports and metric units. Differences:
  * model = QueryTowerDenoiser (no external FM head), config section `denoiser`
  * validation sampling uses the cheaper val budget (val_num_samples x val_sampling_steps)
  * metrics additionally report median aggregation, intermediate-t samples and a
    context-zero diagnostic (context_hidden <- 0 at inference)
"""
import argparse
from contextlib import contextmanager, nullcontext
import csv
from dataclasses import asdict, replace
import datetime
import gzip
import json
import math
from pathlib import Path
import time

import torch

import train
from casas.flow_matching import require_finite
from casas.joint_denoiser import JointConfig, JointDenoiser
from casas.last_prediction import query_last
from casas.query_denoiser import DenoiserConfig, QueryTowerDenoiser


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def model_section(cfg):
    present = [key for key in ('denoiser', 'joint') if key in cfg]
    if len(present) != 1:
        raise ValueError('Config needs exactly one of the sections `denoiser` and `joint`')
    return present[0]


def validate_joint_config(cfg):
    """Same data protocol as B; the two-tower model keys of the base config are not used."""
    d, q, t = cfg['dataset'], cfg['query_config'], cfg['train']
    if not (d['normalize_values'] and d['value_normalization'] == 'per_device'):
        raise ValueError('Experiment requires fixed per-device training-period normalization')
    if d['dataset_mode'] != 'event_query' or q['query_mode'] != 'first':
        raise ValueError('Preserve B event_query first ordering')
    if cfg['checkpoint'].get('resume') or cfg.get('init_checkpoint'):
        raise ValueError('This experiment trains from scratch; no resume/warm-start')
    stats_files = d.get('normalization_stats_csv')
    if not stats_files or d['test_csv'] in stats_files or d['val_csv'] in stats_files:
        raise ValueError('Calibration must use explicit training-period files only')
    if t.get('warmup_steps') and str(cfg['scheduler'].get('name')).lower() != 'none':
        raise ValueError('warmup_steps needs scheduler none')
    JointConfig(**cfg['joint'])


def validate_config(cfg):
    if 'flow' in cfg:
        raise ValueError('Remove the external-head `flow` section; this experiment uses `denoiser`')
    stride = cfg.get('window_stride', {})
    if set(stride) - {'train', 'val'} or any(not isinstance(k, int) or k < 1 for k in stride.values()):
        raise ValueError('window_stride takes positive integers for train and val; test is never thinned')
    if model_section(cfg) == 'joint':
        return validate_joint_config(cfg)
    m, d, q = cfg['model'], cfg['dataset'], cfg['query_config']
    if not (m['sample_device_normalization'] and not m['timemixer_internal_normalization']
            and d['normalize_values'] and d['value_normalization'] == 'per_device'):
        raise ValueError('Experiment requires B normalization, not window/global substitutes')
    if m.get('last_strategy', 'none') != 'none':
        raise ValueError('No residual or classification gate in this experiment')
    if (m.get('freeze_context') or m.get('context_pretrained_ckpt')
            or cfg['checkpoint'].get('resume') or cfg.get('init_checkpoint')):
        raise ValueError('This experiment trains jointly from scratch; no resume/warm-start')
    if not (q['query_max_len'] == m['pred_len'] == m['timemixer_pred_len']
            and q['context_max_len'] == m['context_max_len']):
        raise ValueError('Dataset and model fixed padding lengths must agree')
    if q['query_mode'] != 'first' or not d['pad_context_to_max']:
        raise ValueError('Preserve B event_query first ordering and fixed context padding')
    if d['dataset_mode'] != 'event_query':
        raise ValueError('Only B event_query datasets are validated')
    if m['query_input_mode'] != 'explicit_future' or m['time_feature_scale_mode'] != 'valid_tokens':
        raise ValueError('Preserve explicit device/time queries and corrected time scaling')
    if not m.get('query_midlayer_injection', False) or m.get('query_decoder_mode') != 'metadata_attention_hypernetwork':
        raise ValueError('The denoiser reuses B query tower with MAHV mid-layer injection and hypernetwork readout')
    stats_files = d.get('normalization_stats_csv')
    if not stats_files or d['test_csv'] in stats_files or d['val_csv'] in stats_files:
        raise ValueError('Calibration must use explicit training-period files only')
    DenoiserConfig(**cfg['denoiser'])


def create_data(cfg):
    """Data module with every window_stride-th train/val window. The test split is never thinned."""
    dm = train.create_data_module(cfg)
    dm.setup()
    for split, stride in cfg.get('window_stride', {}).items():
        dataset = getattr(dm, split + '_dataset')
        dataset.anchor_indices = dataset.anchor_indices[::stride]
    return dm


def build_model(cfg, dm, device):
    names = [name for name, index in sorted(dm.sensor_vocab.items(), key=lambda item: item[1])]
    if model_section(cfg) == 'joint':
        # Keep only the keys this model reads, so the saved config is the effective one.
        keys = ('device_embedding_mode', 'semantic_device_embedding_path')
        cfg['model'] = {k: cfg['model'][k] for k in keys}
        cfg['model'].update(num_sensors=len(names), semantic_device_names=names)
        return JointDenoiser(JointConfig(**cfg['joint']), **cfg['model']).to(device)
    cfg['model'].update(num_sensors=len(names), semantic_device_names=names)
    backbone = train.create_model(cfg, device)
    return QueryTowerDenoiser(backbone, DenoiserConfig(**cfg['denoiser'])).to(device)


def create_optimizer(model, cfg):
    kinds = {'Adam': torch.optim.Adam, 'AdamW': torch.optim.AdamW}
    return kinds[cfg['name']](model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])


class Warmup:
    """Linear learning-rate warmup over the first optimizer steps."""
    def __init__(self, optimizer, steps):
        self.optimizer, self.steps, self.done = optimizer, steps, 0
        self.base = [group['lr'] for group in optimizer.param_groups]

    def step(self):
        if self.done < self.steps:
            self.done += 1
            for group, lr in zip(self.optimizer.param_groups, self.base):
                group['lr'] = lr * self.done / self.steps


class WeightAverage:
    """Exponential moving average of the weights, used for validation and checkpoints."""
    def __init__(self, model, decay):
        self.decay, self.steps = decay, 0
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))
        for name, p in model.named_parameters():
            self.shadow[name].lerp_(p, 1 - decay)

    @contextmanager
    def applied(self, model):
        live = {name: p.detach().clone() for name, p in model.named_parameters()}
        try:
            self._load(model, self.shadow)
            yield
        finally:
            self._load(model, live)

    @staticmethod
    @torch.no_grad()
    def _load(model, weights):
        for name, p in model.named_parameters():
            p.copy_(weights[name])


def train_epoch(model, loader, optimizer, device, epoch, grad_clip=1., log_interval=10,
                warmup=None, average=None):
    model.train()
    total = 0.
    count = steps = skipped = 0
    max_target = 0.
    started = time.monotonic()
    for index, cpu in enumerate(loader):
        batch = move(cpu, device)
        optimizer.zero_grad(set_to_none=True)
        if not batch['mask_reg'].any():
            skipped += 1
            continue
        loss, detail = model.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        if warmup is not None:
            warmup.step()
        optimizer.step()
        if average is not None:
            average.update(model)
        n = detail['valid_queries']
        total += float(loss.detach()) * n
        count += n
        steps += 1
        max_target = max(max_target, detail['max_abs_target'])
        if (index + 1) % log_interval == 0:
            print(f'Epoch {epoch} batch {index + 1}/{len(loader)} '
                  f'{model.cfg.param} MSE [{model.cfg.loss_space}]={float(loss.detach()):.6f}', flush=True)
    if count == 0:
        raise ValueError('Training epoch contains no supervised Query')
    return dict(loss_space=model.cfg.loss_space, param=model.cfg.param, train_mse=total / count,
                valid_queries=count, optimizer_steps=steps, skipped_empty_batches=skipped,
                max_abs_sample_normalized_target=max_target, seconds=time.monotonic() - started)


class ForecastMetrics:
    """Point metrics are ALWAYS in fixed train-z/raw units, never flow coordinates."""
    def __init__(self, dm):
        self.dm = dm
        self.names = {i: n for n, i in dm.sensor_vocab.items()}
        self.groups = {}
        self.extra_sse = {}  # pooled SSE for median / intermediate-t predictions
        self.loss_sum = self.loss_count = 0
        self.crps_sum = self.covered = self.width_sum = 0.

    def update(self, outputs, batch, last, loss, detail):
        valid = batch['mask_reg'].bool() & ~batch['query_mask'].bool()
        y = batch['target_reg'].squeeze(-1)[valid]
        p = outputs['prediction'].squeeze(-1)[valid]
        last_z = last.value.squeeze(-1)[valid]
        draws = outputs['samples'].transpose(1, 2)[valid]  # [valid Query, draws]
        require_finite('point forecast', p)
        require_finite('evaluation labels', y)
        ids = batch['query_sensor'][valid].cpu().numpy()
        y_raw = self.dm.inverse_transform_values(y.cpu().numpy(), ids)
        p_raw = self.dm.inverse_transform_values(p.cpu().numpy(), ids)
        last_raw = self.dm.inverse_transform_values(last_z.cpu().numpy(), ids)
        err = (p - y).double().square().cpu().numpy()
        last_err = (last_z - y).double().square().cpu().numpy()
        raw_err = (p_raw.astype('float64') - y_raw)**2
        last_raw_err = (last_raw.astype('float64') - y_raw)**2
        for i, device_id in enumerate(ids):
            name = self.names[int(device_id)]
            for group in ('all', 'house:' + name.split(':')[0], 'device:' + name):
                g = self.groups.setdefault(group, dict(n=0, sse=0., last_sse=0., raw_sse=0., last_raw_sse=0.))
                g['n'] += 1
                g['sse'] += float(err[i])
                g['last_sse'] += float(last_err[i])
                g['raw_sse'] += float(raw_err[i])
                g['last_raw_sse'] += float(last_raw_err[i])
        extras = {'mean': outputs['prediction_mean'], 'median': outputs['prediction_median']}
        extras.update({'t=' + k: v for k, v in outputs.get('intermediate', {}).items()})
        for key, tensor in extras.items():
            e = (tensor.squeeze(-1)[valid] - y).double().square().sum()
            self.extra_sse[key] = self.extra_sse.get(key, 0.) + float(e)
        if loss is not None:
            self.loss_sum += float(loss) * detail['valid_queries']
            self.loss_count += detail['valid_queries']
        sorted_draws = draws.sort(dim=-1).values
        s = draws.shape[-1]
        weights = 2 * torch.arange(1, s + 1, device=y.device) - s - 1
        crps = (draws - y[:, None]).abs().mean(-1) - (sorted_draws * weights).sum(-1) / s**2
        lo, hi = torch.quantile(draws, draws.new_tensor([.1, .9]), dim=-1)
        self.crps_sum += float(crps.double().sum())
        self.covered += int(((y >= lo) & (y <= hi)).sum())
        self.width_sum += float((hi - lo).double().sum())
        return valid, ids, y_raw, p_raw, last_raw

    def result(self):
        groups = {name: dict(n=g['n'], nrmse=math.sqrt(g['sse'] / g['n']),
                            last_nrmse=math.sqrt(g['last_sse'] / g['n']),
                            rmse_raw=math.sqrt(g['raw_sse'] / g['n']),
                            last_rmse_raw=math.sqrt(g['last_raw_sse'] / g['n']))
                  for name, g in self.groups.items()}
        if 'all' not in groups:
            raise ValueError('No supervised queries to evaluate')
        n = groups['all']['n']
        return dict(groups=groups, train_mse=self.loss_sum / max(self.loss_count, 1),
                    pooled_nrmse_by_aggregate={k: math.sqrt(v / n) for k, v in self.extra_sse.items()},
                    empirical_crps_train_z=self.crps_sum / n, coverage_80=self.covered / n,
                    interval_width_80_train_z=self.width_sum / n,
                    selection_metric='val_nrmse_train_z', selection_value=groups['all']['nrmse'])


@torch.inference_mode()
def evaluate(model, loader, dm, device, seed, export_path=None, num_samples=None, steps=None,
             context_zero=False, batch_stride=1):
    """batch_stride > 1 evaluates every stride-th batch (fixed subset; validation budget only)."""
    model.eval()
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    loss_rng = torch.Generator(device=device).manual_seed(seed + 1)
    metrics = ForecastMetrics(dm)
    offset = 0
    started = time.monotonic()
    file = gzip.open(export_path, 'wt', newline='') if export_path else None
    writer = csv.writer(file) if file else None
    if writer:
        writer.writerow(['sample_id', 'query_slot', 'device_name', 'query_time', 'horizon_sec',
                         'target_train_z', 'prediction_train_z', 'prediction_median_train_z', 'last_train_z',
                         'target_raw', 'prediction_raw', 'last_raw', 'has_history'])
    cuda_devices = [device.index or 0] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for index, cpu in enumerate(loader):
                if index % batch_stride:
                    offset += cpu['query_sensor'].shape[0]
                    continue
                batch = move(cpu, device)
                if not batch['mask_reg'].any():
                    offset += batch['query_sensor'].shape[0]
                    continue
                condition = model.encode(batch)
                if context_zero:
                    condition = model.without_context(condition)
                loss, detail = model.loss(batch, condition=condition, generator=loss_rng)
                outputs = model.sample(batch, condition=condition, generator=noise_rng,
                                       num_samples=num_samples, steps=steps)
                last = query_last(batch, model.num_sensors)
                valid, ids, y_raw, p_raw, last_raw = metrics.update(outputs, batch, last, loss, detail)
                if writer:
                    positions = valid.nonzero().cpu().tolist()
                    y = batch['target_reg'].squeeze(-1)[valid].cpu().tolist()
                    p = outputs['prediction'].squeeze(-1)[valid].cpu().tolist()
                    pm = outputs['prediction_median'].squeeze(-1)[valid].cpu().tolist()
                    l = last.value.squeeze(-1)[valid].cpu().tolist()
                    has = last.has_history[valid].cpu().tolist()
                    qt = batch['query_time'][valid].cpu().tolist()
                    horizon = (batch['query_time'] - batch['anchor_time'][:, None])[valid].cpu().tolist()
                    for j, (sample, slot) in enumerate(positions):
                        writer.writerow([offset + sample, slot, metrics.names[int(ids[j])], qt[j], horizon[j],
                                         y[j], p[j], pm[j], l[j], y_raw[j], p_raw[j], last_raw[j], has[j]])
                offset += batch['query_sensor'].shape[0]
    finally:
        if file:
            file.close()
    result = metrics.result()
    result.update(loss_space=model.cfg.loss_space, param=model.cfg.param, x0_mode=model.cfg.x0_mode,
                  seconds=time.monotonic() - started,
                  sampling_steps=model.cfg.sampling_steps if steps is None else steps,
                  num_samples=model.cfg.num_samples if num_samples is None else num_samples,
                  evaluation_seed=seed, context_zero=context_zero, batch_stride=batch_stride)
    return result


def preflight(model, dm, device):
    started = time.monotonic()
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    batch = move(next(iter(dm.train_dataloader())), device)
    model.train()
    model.zero_grad(set_to_none=True)
    loss, detail = model.loss(batch)
    loss.backward()
    grad_groups = {}
    for prefix, must_be_nonzero in model.preflight_groups().items():
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
        if not grads:
            raise RuntimeError(f'No gradient in {prefix}')
        for g in grads:
            require_finite(prefix + ' gradient', g)
        grad_groups[prefix] = sum(float(g.abs().sum()) for g in grads)
        if grad_groups[prefix] == 0 and must_be_nonzero:
            raise RuntimeError(f'Zero gradient in {prefix}')
    model.zero_grad(set_to_none=True)
    model.eval()
    timings = {}
    for name, (samples, steps) in {'val': (model.cfg.val_num_samples, model.cfg.val_sampling_steps),
                                   'test': (model.cfg.num_samples, model.cfg.sampling_steps)}.items():
        rng = torch.Generator(device=device).manual_seed(model.cfg.evaluation_seed)
        with torch.no_grad():
            condition = model.encode(batch)
            sampling_started = time.monotonic()
            out = model.sample(batch, condition=condition, generator=rng, num_samples=samples, steps=steps)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            timings[name] = dict(num_samples=samples, sampling_steps=steps,
                                 sampling_seconds=time.monotonic() - sampling_started)
    if out['prediction'].shape != batch['target_reg'].shape:
        raise RuntimeError('Prediction shape mismatch')
    return dict(status='preflight_passed_no_optimizer_step', loss=float(loss.detach()), **detail,
                denoiser=asdict(model.cfg), device=str(device),
                parameters=sum(p.numel() for p in model.parameters()),
                batch_shape=dict(windows=batch['query_mask'].shape[0], context=batch['context_mask'].shape[1],
                                 query=batch['query_mask'].shape[1]),
                gradient_l1=grad_groups, prediction_shape=list(out['prediction'].shape),
                sampling=timings, total_seconds=time.monotonic() - started,
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                split_windows={s: len(getattr(dm, s + '_dataset')) for s in ('train', 'val', 'test')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--train', action='store_true')
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--evaluate', metavar='CHECKPOINT')
    parser.add_argument('--output', help='New evaluation output directory; required with --evaluate')
    args = parser.parse_args()
    cfg = train.prepare_runtime_paths(train.load_config(args.config))
    validate_config(cfg)
    device = train.resolve_training_device(cfg['train'])
    train.set_random_seed(cfg['control']['seed'])
    torch.set_num_threads(2)
    dm = create_data(cfg)
    model = build_model(cfg, dm, device)
    val_budget = dict(num_samples=model.cfg.val_num_samples, steps=model.cfg.val_sampling_steps,
                      batch_stride=model.cfg.val_batch_stride)
    if not args.train and not args.evaluate:
        print(json.dumps(preflight(model, dm, device), indent=2), flush=True)
        if not dm.cfg.pad_context_to_max:
            # Worst case for time and memory: the same windows padded to the maximum length.
            dm.cfg = replace(dm.cfg, pad_context_to_max=True)
            print(json.dumps(preflight(model, dm, device), indent=2), flush=True)
        return
    if args.evaluate:
        if not args.output:
            parser.error('--evaluate requires a new --output directory')
        checkpoint = torch.load(args.evaluate, map_location=device, weights_only=False)
        saved_cfg = checkpoint['config']
        for key in ('model', 'dataset', 'query_config', model_section(cfg)):
            if cfg[key] != saved_cfg[key]:
                raise ValueError(f'Checkpoint/config mismatch in {key}')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        for i, split in enumerate(('val', 'test')):
            result = evaluate(model, getattr(dm, split + '_dataloader')(), dm, device,
                              model.cfg.evaluation_seed + i * 100, output / f'{split}_predictions.csv.gz')
            save_json(output / f'{split}_metrics.json', result)
        save_json(output / 'test_context_zero_metrics.json',
                  evaluate(model, dm.test_dataloader(), dm, device, model.cfg.evaluation_seed + 100, context_zero=True))
        return

    output = Path(cfg['checkpoint']['dir'])
    output.mkdir(parents=True, exist_ok=False)
    (output / 'checkpoints').mkdir()
    save_json(output / 'config.json', cfg)
    save_json(output / 'normalization.json', {'per_device_train_stats': dm.value_stats_by_sensor,
              'internal_normalization': False, 'sample_device_normalization': True,
              'training_loss_units': model.cfg.loss_space,
              'flow_state_units': 'per_sample_per_device', 'point_metric_units': 'fixed_train_z'})
    optimizer = create_optimizer(model, cfg['optimizer'])
    scheduler = train.create_scheduler(optimizer, cfg['scheduler'])
    warmup_steps, ema_decay = cfg['train'].get('warmup_steps', 0), cfg['train'].get('ema_decay', 0)
    warmup = Warmup(optimizer, warmup_steps) if warmup_steps else None
    average = WeightAverage(model, ema_decay) if ema_decay else None
    max_seconds = 3600 * cfg['train'].get('max_hours', math.inf)  # training + validation, not the final export
    loaders = {s: getattr(dm, s + '_dataloader')() for s in ('train', 'val', 'test')}
    history = []
    best = math.inf
    best_epoch = None
    bad = 0
    start = time.monotonic()
    save_json(output / 'progress.json', dict(status='training', epoch=0))
    try:
        for epoch in range(1, cfg['train']['epochs'] + 1):
            epoch_started = time.monotonic()
            tr = train_epoch(model, loaders['train'], optimizer, device, epoch,
                             cfg['train']['grad_clip'], cfg['train']['log_interval'], warmup, average)
            with nullcontext() if average is None else average.applied(model):
                va = evaluate(model, loaders['val'], dm, device, model.cfg.evaluation_seed, **val_budget)
                row = dict(epoch=epoch, lr=optimizer.param_groups[0]['lr'], train=tr, val=va)
                history.append(row)
                save_json(output / 'training_history.json', {'epochs': history})
                print('EPOCH_RESULT', json.dumps(row), flush=True)
                value = va['selection_value']
                if not math.isfinite(value):
                    raise FloatingPointError('Nonfinite checkpoint selection metric')
                if value < best:
                    best, best_epoch, bad = value, epoch, 0
                    tmp = output / 'checkpoints/best_model.tmp'
                    torch.save(dict(epoch=epoch, model_state_dict=model.state_dict(), config=cfg,
                                    selection_metric=va['selection_metric'], selection_value=value), tmp)
                    tmp.replace(output / 'checkpoints/best_model.pt')
                else:
                    bad += 1
            if scheduler is not None:
                scheduler.step()
            save_json(output / 'progress.json', dict(status='training', epoch=epoch,
                      best_epoch=best_epoch, epochs_since_best=bad, best_selection_value=best))
            if cfg['train']['early_stop'] and bad >= cfg['train']['patience']:
                break
            now = time.monotonic()
            if now - start + (now - epoch_started) > max_seconds:
                print(f'TIME_BUDGET_REACHED after epoch {epoch}', flush=True)
                break
        checkpoint = torch.load(output / 'checkpoints/best_model.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        del checkpoint
        save_json(output / 'progress.json', dict(status='exporting', best_epoch=best_epoch))
        exports = {}
        for i, split in enumerate(('val', 'test')):
            exports[split] = evaluate(model, loaders[split], dm, device, model.cfg.evaluation_seed + i * 100,
                                      output / f'best_model_{split}_predictions.csv.gz')
            save_json(output / f'best_model_{split}_metrics.json', exports[split])
        exports['test_context_zero'] = evaluate(model, loaders['test'], dm, device,
                                                model.cfg.evaluation_seed + 100, context_zero=True,
                                                num_samples=max(1, model.cfg.num_samples // 2))
        save_json(output / 'best_model_test_context_zero_metrics.json', exports['test_context_zero'])
        if model.cfg.sampling_steps > 3:
            exports['test_steps3'] = evaluate(model, loaders['test'], dm, device,
                                              model.cfg.evaluation_seed + 100, steps=3)
            save_json(output / 'best_model_test_steps3_metrics.json', exports['test_steps3'])
        summary = dict(status='completed', actual_epochs=len(history), best_epoch=best_epoch,
                       best_selection_value=best, total_seconds=time.monotonic() - start,
                       denoiser=asdict(model.cfg), exports=exports,
                       finished_at=datetime.datetime.now().astimezone().isoformat())
        save_json(output / 'training_summary.json', summary)
        save_json(output / 'progress.json', summary)
    except BaseException as exc:
        save_json(output / 'progress.json', dict(status='failed', error=repr(exc),
                  completed_epochs=len(history), best_epoch=best_epoch))
        raise


if __name__ == '__main__':
    main()
