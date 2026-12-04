"""Inference-only diagnostics for a trained query-tower denoiser. Test split by default, --split val for validation; never trains.

Run from the project root:
  python -u diag_eval.py --config configs/R2_last_x1.yml \
      --checkpoint output/R2_last_x1/checkpoints/best_model.pt \
      --output output/R2_last_x1/diag --runs steps=1 steps=2 steps=5

Each run spec is comma-separated key=value with keys steps, samples, context_zero (0/1), export (0/1).
Unset keys fall back to the config's test budget. Uses the same evaluate() and the same test seed
(evaluation_seed + 100) as train_denoiser.py, so numbers are comparable with the official exports.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

import torch  # noqa: E402
import train  # noqa: E402
import train_denoiser as td  # noqa: E402


def parse_run(spec):
    run = dict(steps=None, samples=None, context_zero=0, export=0, stride=1)
    for item in spec.split(','):
        key, value = item.split('=')
        if key not in run:
            raise ValueError(f'unknown run key {key!r}')
        run[key] = int(value)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--split', choices=('test', 'val'), default='test')
    args = parser.parse_args()
    runs = [parse_run(spec) for spec in args.runs]

    cfg = train.prepare_runtime_paths(train.load_config(args.config))
    td.validate_config(cfg)
    device = train.resolve_training_device(cfg['train'])
    train.set_random_seed(cfg['control']['seed'])
    torch.set_num_threads(2)
    dm = train.create_data_module(cfg)
    dm.setup()
    model = td.build_model(cfg, dm, device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    for key in ('model', 'dataset', 'query_config', 'denoiser'):
        if cfg[key] != checkpoint['config'][key]:
            raise ValueError(f'Checkpoint/config mismatch in {key}')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    print('LOADED', json.dumps(dict(epoch=checkpoint['epoch'], selection_value=checkpoint['selection_value'],
                                    x0_mode=model.cfg.x0_mode, param=model.cfg.param)), flush=True)
    del checkpoint

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seed = model.cfg.evaluation_seed + (100 if args.split == 'test' else 0)
    for run in runs:
        steps = model.cfg.sampling_steps if run['steps'] is None else run['steps']
        samples = model.cfg.num_samples if run['samples'] is None else run['samples']
        tag = f'steps{steps}_samples{samples}' + ('_context_zero' if run['context_zero'] else '')
        if run['stride'] > 1:
            tag += f'_stride{run["stride"]}'
        metrics_path = output / f'{args.split}_{tag}_metrics.json'
        if metrics_path.exists():
            raise FileExistsError(metrics_path)
        export_path = output / f'{args.split}_{tag}_predictions.csv.gz' if run['export'] else None
        loader = dm.test_dataloader() if args.split == 'test' else dm.val_dataloader()
        result = td.evaluate(model, loader, dm, device, seed, export_path, batch_stride=run['stride'],
                             num_samples=samples, steps=steps, context_zero=bool(run['context_zero']))
        td.save_json(metrics_path, result)
        brief = dict(tag=tag, nrmse=result['groups']['all']['nrmse'],
                     last_nrmse=result['groups']['all']['last_nrmse'],
                     by_aggregate=result['pooled_nrmse_by_aggregate'],
                     crps=result['empirical_crps_train_z'], coverage_80=result['coverage_80'],
                     width_80=result['interval_width_80_train_z'], seconds=result['seconds'])
        print('DIAG_RESULT', json.dumps(brief), flush=True)
    print('DIAG_DONE', flush=True)


if __name__ == '__main__':
    main()
