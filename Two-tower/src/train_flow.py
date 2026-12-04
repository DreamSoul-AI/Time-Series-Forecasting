"""From-scratch B + paper-form Flow Matching. No training without --train."""
import argparse
import csv
from dataclasses import asdict
import datetime
import gzip
import json
import math
from pathlib import Path
import time

import torch

import train
from casas.flow_matching import FlowConfig, FlowForecaster, require_finite
from casas.last_prediction import query_last


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def move(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def validate_config(cfg):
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
    stats_files = d.get('normalization_stats_csv')
    if not stats_files or d['test_csv'] in stats_files or d['val_csv'] in stats_files:
        raise ValueError('Calibration must use explicit training-period files only')
    FlowConfig(**cfg['flow'])


def build_model(cfg, dm, device):
    cfg['model'].update(num_sensors=len(dm.sensor_vocab), semantic_device_names=[
        name for name, index in sorted(dm.sensor_vocab.items(), key=lambda item: item[1])])
    backbone = train.create_model(cfg, device)
    return FlowForecaster(backbone, FlowConfig(**cfg['flow'])).to(device)


def train_epoch(model, loader, optimizer, device, epoch, grad_clip=1., log_interval=10):
    model.train()
    total = 0.
    count = steps = skipped = 0
    max_target = 0.
    started = time.monotonic()
    for index, cpu in enumerate(loader):
        batch = move(cpu, device)
        optimizer.zero_grad(set_to_none=True)
        if not batch['mask_reg'].any():
            # No optimizer step: even Adam momentum/weight decay must not move.
            skipped += 1
            continue
        loss, detail = model.loss(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        optimizer.step()
        n = detail['valid_queries']
        total += float(loss.detach()) * n
        count += n
        steps += 1
        max_target = max(max_target, detail['max_abs_target'])
        if (index + 1) % log_interval == 0:
            print(f'Epoch {epoch} batch {index + 1}/{len(loader)} '
                  f'FM velocity MSE [{model.cfg.loss_space}]={float(loss.detach()):.6f}', flush=True)
    if count == 0:
        raise ValueError('Training epoch contains no supervised Query')
    return dict(flow_loss_space=model.cfg.loss_space, flow_velocity_mse=total / count, valid_queries=count, optimizer_steps=steps,
                skipped_empty_batches=skipped, max_abs_sample_normalized_target=max_target,
                seconds=time.monotonic() - started)


class ForecastMetrics:
    """Point metrics are ALWAYS in fixed train-z/raw units, never flow coordinates."""
    def __init__(self, dm):
        self.dm = dm
        self.names = {i: n for n, i in dm.sensor_vocab.items()}
        self.groups = {}
        self.flow_sum = self.flow_count = 0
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
        if loss is not None:
            self.flow_sum += float(loss) * detail['valid_queries']
            self.flow_count += detail['valid_queries']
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
        return dict(groups=groups, flow_velocity_mse=self.flow_sum / self.flow_count,
                    empirical_crps_train_z=self.crps_sum / n, coverage_80=self.covered / n,
                    interval_width_80_train_z=self.width_sum / n,
                    selection_metric='val_sample_mean_nrmse_train_z',
                    selection_value=groups['all']['nrmse'])


@torch.inference_mode()
def evaluate(model, loader, dm, device, seed, export_path=None):
    model.eval()
    # Separate streams keep FM diagnostic draws independent of sample-count settings.
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    loss_rng = torch.Generator(device=device).manual_seed(seed + 1)
    metrics = ForecastMetrics(dm)
    offset = 0
    started = time.monotonic()
    file = gzip.open(export_path, 'wt', newline='') if export_path else None
    writer = csv.writer(file) if file else None
    if writer:
        writer.writerow(['sample_id', 'query_slot', 'device_name', 'query_time', 'horizon_sec',
                         'target_train_z', 'prediction_mean_train_z', 'last_train_z',
                         'target_raw', 'prediction_mean_raw', 'last_raw', 'has_history'])
    cuda_devices = [device.index or 0] if device.type == 'cuda' else []
    try:
        # DataLoader iteration itself consumes torch RNG. Keep validation from
        # changing next epoch's shuffle/dropout/random flow training draws.
        with torch.random.fork_rng(devices=cuda_devices):
            for cpu in loader:
                batch = move(cpu, device)
                if not batch['mask_reg'].any():
                    offset += batch['query_sensor'].shape[0]
                    continue
                condition = model.encode(batch)
                loss, detail = model.loss(batch, condition=condition, generator=loss_rng)
                outputs = model.sample(batch, condition=condition, generator=noise_rng)
                last = query_last(batch, model.backbone.cfg.num_sensors)
                valid, ids, y_raw, p_raw, last_raw = metrics.update(outputs, batch, last, loss, detail)
                if writer:
                    positions = valid.nonzero().cpu().tolist()
                    y = batch['target_reg'].squeeze(-1)[valid].cpu().tolist()
                    p = outputs['prediction'].squeeze(-1)[valid].cpu().tolist()
                    l = last.value.squeeze(-1)[valid].cpu().tolist()
                    has = last.has_history[valid].cpu().tolist()
                    qt = batch['query_time'][valid].cpu().tolist()
                    horizon = (batch['query_time'] - batch['anchor_time'][:, None])[valid].cpu().tolist()
                    for j, (sample, slot) in enumerate(positions):
                        writer.writerow([offset + sample, slot, metrics.names[int(ids[j])], qt[j], horizon[j],
                                         y[j], p[j], l[j], y_raw[j], p_raw[j], last_raw[j], has[j]])
                offset += batch['query_sensor'].shape[0]
    finally:
        if file:
            file.close()
    result = metrics.result()
    result.update(flow_loss_space=model.cfg.loss_space, seconds=time.monotonic() - started, sampling_steps=model.cfg.sampling_steps,
                  num_samples=model.cfg.num_samples, evaluation_seed=seed)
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
    for prefix in ('head.', 'backbone.context_tower.', 'backbone.query_tower.', 'backbone.metadata_'):
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(prefix) and p.grad is not None]
        if not grads:
            raise RuntimeError(f'No gradient in {prefix}')
        for g in grads:
            require_finite(prefix + ' gradient', g)
        grad_groups[prefix] = sum(float(g.abs().sum()) for g in grads)
        # B zero-initializes metadata_hyper_linear, so h=0 initially: the
        # first step updates that layer before upstream towers get gradients.
        if grad_groups[prefix] == 0 and prefix in ('head.', 'backbone.metadata_'):
            raise RuntimeError(f'Zero gradient in {prefix}')
    model.zero_grad(set_to_none=True)
    model.eval()
    rng = torch.Generator(device=device).manual_seed(model.cfg.evaluation_seed)
    with torch.no_grad():
        condition = model.encode(batch)
        sampling_started = time.monotonic()
        out = model.sample(batch, condition=condition, generator=rng)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        sampling_seconds = time.monotonic() - sampling_started
    if out['prediction'].shape != batch['target_reg'].shape:
        raise RuntimeError('Prediction shape mismatch')
    return dict(flow_loss_space=model.cfg.loss_space, status='preflight_passed_no_optimizer_step', loss=float(loss.detach()), **detail,
                device=str(device), parameters=sum(p.numel() for p in model.parameters()),
                head_parameters=sum(p.numel() for p in model.head.parameters()),
                initialization_note='B zero-initializes history-readout weights; upstream gradients start after its first update',
                gradient_l1=grad_groups, prediction_shape=list(out['prediction'].shape),
                sampling_steps=model.cfg.sampling_steps, num_samples=model.cfg.num_samples,
                sampling_seconds=sampling_seconds, total_seconds=time.monotonic() - started,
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
    dm = train.create_data_module(cfg)
    dm.setup()
    model = build_model(cfg, dm, device)
    if not args.train and not args.evaluate:
        print(json.dumps(preflight(model, dm, device), indent=2), flush=True)
        return
    if args.evaluate:
        if not args.output:
            parser.error('--evaluate requires a new --output directory')
        checkpoint = torch.load(args.evaluate, map_location=device, weights_only=False)
        saved_cfg = checkpoint['config']
        # Never silently evaluate with different normalization, dataset or head.
        for key in ('model', 'dataset', 'query_config', 'flow'):
            if cfg[key] != saved_cfg[key]:
                raise ValueError(f'Checkpoint/config mismatch in {key}')
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        for i, split in enumerate(('val', 'test')):
            result = evaluate(model, getattr(dm, split + '_dataloader')(), dm, device,
                              model.cfg.evaluation_seed + i * 100,
                              output / f'{split}_predictions.csv.gz')
            save_json(output / f'{split}_metrics.json', result)
        return

    output = Path(cfg['checkpoint']['dir'])
    output.mkdir(parents=True, exist_ok=False)  # no overwrite or implicit resume
    (output / 'checkpoints').mkdir()
    save_json(output / 'config.json', cfg)
    save_json(output / 'normalization.json', {'per_device_train_stats': dm.value_stats_by_sensor,
              'internal_normalization': False, 'sample_device_normalization': True,
              'training_loss_units': model.cfg.loss_space,
              'flow_state_units': 'per_sample_per_device', 'point_metric_units': 'fixed_train_z'})
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['lr'],
                                 weight_decay=cfg['optimizer']['weight_decay'])
    scheduler = train.create_scheduler(optimizer, cfg['scheduler'])
    loaders = {s: getattr(dm, s + '_dataloader')() for s in ('train', 'val', 'test')}
    history = []
    best = math.inf
    best_epoch = None
    bad = 0
    start = time.monotonic()
    save_json(output / 'progress.json', dict(status='training', epoch=0))
    try:
        for epoch in range(1, cfg['train']['epochs'] + 1):
            tr = train_epoch(model, loaders['train'], optimizer, device, epoch,
                             cfg['train']['grad_clip'], cfg['train']['log_interval'])
            va = evaluate(model, loaders['val'], dm, device, model.cfg.evaluation_seed)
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
        checkpoint = torch.load(output / 'checkpoints/best_model.pt', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        del checkpoint
        save_json(output / 'progress.json', dict(status='exporting', best_epoch=best_epoch))
        exports = {}
        for i, split in enumerate(('val', 'test')):
            exports[split] = evaluate(model, loaders[split], dm, device,
                                     model.cfg.evaluation_seed + i * 100,
                                     output / f'best_model_{split}_predictions.csv.gz')
            save_json(output / f'best_model_{split}_metrics.json', exports[split])
        summary = dict(status='completed', actual_epochs=len(history), best_epoch=best_epoch,
                       best_selection_value=best, total_seconds=time.monotonic() - start,
                       flow=asdict(model.cfg), exports=exports,
                       finished_at=datetime.datetime.now().astimezone().isoformat())
        save_json(output / 'training_summary.json', summary)
        save_json(output / 'progress.json', summary)
    except BaseException as exc:
        save_json(output / 'progress.json', dict(status='failed', error=repr(exc),
                  completed_epochs=len(history), best_epoch=best_epoch))
        raise


if __name__ == '__main__':
    main()
