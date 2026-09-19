#!/usr/bin/env python
import argparse
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class Series:
    steps: List[int]
    values: List[float]


def _find_latest_event_run(runs_root: str) -> Optional[str]:
    if not os.path.isdir(runs_root):
        return None

    latest_mtime = -1.0
    latest_run_dir = None

    for root, _dirs, files in os.walk(runs_root):
        for f in files:
            if f.startswith("events.out.tfevents"):
                path = os.path.join(root, f)
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    continue
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_run_dir = root

    return latest_run_dir


def _load_scalars_from_run(run_dir: str) -> Dict[str, Series]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(
        run_dir,
        size_guidance={
            "scalars": 0,
            "images": 0,
            "histograms": 0,
            "tensors": 0,
            "compressedHistograms": 0,
        },
    )
    ea.Reload()

    out: Dict[str, Series] = {}
    for tag in ea.Tags().get("scalars", []):
        events = ea.Scalars(tag)
        out[tag] = Series(
            steps=[int(e.step) for e in events],
            values=[float(e.value) for e in events],
        )
    return out


def _pick_tags(all_tags: List[str]) -> List[Tuple[str, str]]:
    # Prefer Loss, but also plot MSE if available.
    preferred = [
        ("train/Loss", "train Loss"),
        ("test/Loss", "test Loss"),
        ("train/MSE", "train MSE"),
        ("test/MSE", "test MSE"),
    ]
    picked: List[Tuple[str, str]] = []
    tag_set = set(all_tags)
    for tag, label in preferred:
        if tag in tag_set:
            picked.append((tag, label))
    return picked


def _safe_ylim(values: List[float]) -> Optional[Tuple[float, float]]:
    """Choose a robust y-lim to avoid a single outlier flattening the curve."""
    if not values:
        return None
    v = [float(x) for x in values if x is not None]
    if not v:
        return None
    v_sorted = sorted(v)
    n = len(v_sorted)
    lo = v_sorted[max(0, int(n * 0.01) - 1)]
    hi = v_sorted[min(n - 1, int(n * 0.99))]
    if lo == hi:
        return None
    # Add a small headroom
    pad = (hi - lo) * 0.05
    return (lo - pad, hi + pad)


def plot_loss(runs_root: str, out_path: str, run_dir: Optional[str] = None, title: Optional[str] = None) -> str:
    if run_dir is None:
        run_dir = _find_latest_event_run(runs_root)

    if run_dir is None:
        raise SystemExit(
            f"No TensorBoard event files found under runs_root={runs_root}. "
            f"Expected something like output/logger/train/runs/<tag>/events.out.tfevents.*"
        )

    scalars = _load_scalars_from_run(run_dir)
    picked = _pick_tags(list(scalars.keys()))
    if not picked:
        raise SystemExit(
            f"No expected scalar tags found in {run_dir}. Available tags: {sorted(scalars.keys())}"
        )

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    # Split into two panels to avoid MSE spikes flattening Loss.
    loss_tags = [(t, l) for (t, l) in picked if t.endswith("/Loss")]
    mse_tags = [(t, l) for (t, l) in picked if t.endswith("/MSE")]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax_loss, ax_mse = axes

    if loss_tags:
        for tag, label in loss_tags:
            s = scalars[tag]
            ax_loss.plot(s.steps, s.values, label=label, marker='.', markersize=3, linewidth=1)
        ax_loss.set_title("Loss")
        ax_loss.set_xlabel("step")
        ax_loss.set_ylabel("value")
        ax_loss.grid(True, alpha=0.3)
        # robust y-lim
        all_loss_vals = []
        for tag, _ in loss_tags:
            all_loss_vals.extend(scalars[tag].values)
        yl = _safe_ylim(all_loss_vals)
        if yl is not None:
            ax_loss.set_ylim(*yl)
        ax_loss.legend()
    else:
        ax_loss.axis('off')
        ax_loss.set_title("Loss (no tags)")

    if mse_tags:
        for tag, label in mse_tags:
            s = scalars[tag]
            ax_mse.plot(s.steps, s.values, label=label, marker='.', markersize=3, linewidth=1)
        ax_mse.set_title("MSE")
        ax_mse.set_xlabel("step")
        ax_mse.set_ylabel("value")
        ax_mse.grid(True, alpha=0.3)
        all_mse_vals = []
        for tag, _ in mse_tags:
            all_mse_vals.extend(scalars[tag].values)
        yl = _safe_ylim(all_mse_vals)
        if yl is not None:
            ax_mse.set_ylim(*yl)
        ax_mse.legend()
    else:
        ax_mse.axis('off')
        ax_mse.set_title("MSE (no tags)")

    if title is None:
        title = f"Curves ({os.path.relpath(run_dir)})"
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out_path, dpi=180)
    return run_dir


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs_root", default="output/logger/train/runs", help="TensorBoard runs root directory")
    p.add_argument("--run_dir", default=None, help="Specific run directory (if omitted, auto-picks latest)")
    p.add_argument("--out", required=True, help="Output PNG path")
    p.add_argument("--title", default=None, help="Plot title")
    args = p.parse_args()

    used_run_dir = plot_loss(args.runs_root, args.out, run_dir=args.run_dir, title=args.title)
    print(f"Plotted scalars from: {used_run_dir}")
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()
