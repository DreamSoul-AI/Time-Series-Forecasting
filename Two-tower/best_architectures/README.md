# Best Architectures Registry

This folder stores curated architecture snapshots that are worth preserving beyond the raw experiment output folders.

Each architecture folder should contain:

- `config.yml`: reproducible training config
- `model_config.json`: resolved model settings saved by training
- `training_summary.json`: final metrics and artifact paths
- `group_metrics_summary.csv`: comparison table from the source experiment group
- `training_history.csv`: epoch-level training curve data
- `best_model.pt`: best checkpoint
- `notes.md`: short architecture rationale and interpretation

Use `registry.csv` as the top-level index when comparing candidates.
