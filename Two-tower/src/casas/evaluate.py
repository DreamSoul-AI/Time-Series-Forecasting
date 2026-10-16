"""Standalone offline scoring for event-query prediction CSVs.

The evaluator deliberately keeps normalization outside the model/data-module
path.  Per-device means and population standard deviations are computed from
the supplied training reference only; validation/test targets are never read.
Raw metrics use every finite prediction row.  Normalized metrics use only
devices with a finite, strictly positive training standard deviation.

The command-line entry point is intentionally small so it can be used from a
runner without importing the training stack::

    python src/casas/evaluate.py --predictions P.csv \
        --reference-train train.csv --output score.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd


PREDICTION_COLUMNS = ("device_name", "label", "prediction")
IDENTITY_COLUMNS = ("device_name", "query_time", "horizon_sec")
REFERENCE_COLUMNS = ("d_name", "d_value")
DEFAULT_CHUNKSIZE = 250_000


class ScoringError(ValueError):
    """Raised when an input would make the score ambiguous or invalid."""


def _json_float(value: float) -> float | None:
    """Represent a non-finite diagnostic value as JSON null."""

    return float(value) if np.isfinite(value) else None


def _require_columns(columns: Iterable[str], required: Iterable[str], source: str) -> None:
    available = set(columns)
    missing = sorted(set(required) - available)
    if missing:
        raise ScoringError(f"{source} is missing required columns: {missing}")


def _finite_numeric(series: pd.Series, name: str, source: str) -> np.ndarray:
    """Convert a numeric column and hard-fail on missing/non-finite values."""

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    bad = ~np.isfinite(values)
    if bad.any():
        locations = np.flatnonzero(bad)[:5].tolist()
        raise ScoringError(
            f"{source}.{name} contains {int(bad.sum())} non-finite values "
            f"(first row offsets: {locations})"
        )
    return values


def _normalize_device_names(series: pd.Series, source: str) -> np.ndarray:
    """Return non-empty string sensor names without silently coercing missing values."""

    if series.isna().any():
        rows = np.flatnonzero(series.isna().to_numpy())[:5].tolist()
        raise ScoringError(f"{source}.device_name contains missing values at {rows}")
    names = series.astype(str).to_numpy(dtype=object)
    empty = np.fromiter((not value.strip() for value in names), dtype=bool, count=len(names))
    if empty.any():
        rows = np.flatnonzero(empty)[:5].tolist()
        raise ScoringError(f"{source}.device_name contains empty values at {rows}")
    return names


def compute_train_device_stats(
    reference_train: str | Path,
    *,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> dict[str, dict[str, float | int]]:
    """Compute train-only per-device population statistics.

    ``ddof=0`` is intentional: this is the population scale used by the
    training data module and by the paper's normalized error definition.  A
    two-pass accumulation avoids retaining the full reference CSV in memory.
    Non-finite reference values are rejected because they cannot define a
    training denominator.
    """

    path = Path(reference_train)
    if not path.exists():
        raise FileNotFoundError(f"Reference training CSV does not exist: {path}")

    # Welford's algorithm is stable and produces the exact population variance
    # definition without storing all values.  Keep the sum of squares in
    # float64; the source values are ordinary scalar sensor readings.
    accum: dict[str, list[float | int]] = {}
    first = True
    for chunk in pd.read_csv(path, usecols=None, chunksize=chunksize):
        if first:
            _require_columns(chunk.columns, REFERENCE_COLUMNS, str(path))
            first = False
        names = _normalize_reference_names(chunk["d_name"], str(path))
        values = _finite_numeric(chunk["d_value"], "d_value", str(path))
        for name, value in zip(names, values):
            state = accum.setdefault(name, [0, 0.0, 0.0])
            count = int(state[0]) + 1
            delta = float(value) - float(state[1])
            mean = float(state[1]) + delta / count
            delta2 = float(value) - mean
            state[0] = count
            state[1] = mean
            state[2] = float(state[2]) + delta * delta2

    if first or not accum:
        raise ScoringError(f"Reference training CSV has no rows: {path}")

    stats: dict[str, dict[str, float | int]] = {}
    for name, (count, mean, m2) in accum.items():
        variance = float(m2) / int(count)  # population variance, ddof=0
        # Tiny negative values can arise only from floating-point roundoff.
        if variance < 0.0 and variance > -1e-12:
            variance = 0.0
        std = float(math.sqrt(variance)) if variance >= 0.0 else float("nan")
        stats[name] = {
            "train_count": int(count),
            "train_mean": float(mean),
            "train_std": std,
        }
    return stats


def _normalize_reference_names(series: pd.Series, source: str) -> np.ndarray:
    if series.isna().any():
        rows = np.flatnonzero(series.isna().to_numpy())[:5].tolist()
        raise ScoringError(f"{source}.d_name contains missing values at {rows}")
    names = series.astype(str).to_numpy(dtype=object)
    empty = np.fromiter((not value.strip() for value in names), dtype=bool, count=len(names))
    if empty.any():
        rows = np.flatnonzero(empty)[:5].tolist()
        raise ScoringError(f"{source}.d_name contains empty values at {rows}")
    return names


def _canonical_identity_value(value: Any) -> str:
    """Canonical scalar text for the stable query identity hash."""

    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "<missing>"
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return format(float(value), ".17g")
    text = str(value)
    return text


def query_identity_hash(frame: pd.DataFrame) -> str | None:
    """Hash row count and query identity fields after stable sorting.

    Labels are outcomes, not query identities, and may differ by float32 roundoff.
    Older artifacts may omit query metadata.  In that case the metric remains
    usable but the identity field is ``None`` rather than pretending that a
    weaker hash has the same meaning.
    """

    if not set(IDENTITY_COLUMNS).issubset(frame.columns):
        return None
    digest = hashlib.sha256()
    digest.update(f"rows={len(frame)}\n".encode("utf-8"))
    identities = frame.loc[:, IDENTITY_COLUMNS].sort_values(list(IDENTITY_COLUMNS), kind="mergesort")
    for row in identities.itertuples(index=False, name=None):
        encoded = "\x1f".join(_canonical_identity_value(value) for value in row)
        digest.update(encoded.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _read_predictions(path: str | Path) -> pd.DataFrame:
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Prediction CSV does not exist: {path_obj}")
    frame = pd.read_csv(path_obj)
    _require_columns(frame.columns, PREDICTION_COLUMNS, str(path_obj))
    if frame.empty:
        raise ScoringError(f"Prediction CSV has no rows: {path_obj}")
    names = _normalize_device_names(frame["device_name"], str(path_obj))
    labels = _finite_numeric(frame["label"], "label", str(path_obj))
    predictions = _finite_numeric(frame["prediction"], "prediction", str(path_obj))
    # Store normalized arrays so downstream calculations cannot accidentally
    # use object dtype or a precomputed error column with a different scale.
    frame = frame.copy()
    frame["device_name"] = names
    frame["label"] = labels
    frame["prediction"] = predictions
    return frame


def score_predictions(
    predictions: str | Path | pd.DataFrame,
    reference_train: str | Path | Mapping[str, Mapping[str, float | int]],
    *,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> dict[str, Any]:
    """Score raw-unit prediction artifacts with train-only normalization.

    ``reference_train`` may be a CSV path or precomputed stats mapping.  The
    latter is useful for unit tests and callers that already made a verified
    train-only pass.  For each prediction row ``e = prediction - label``.

    * raw RMSE denominator: every prediction row;
    * pooled nRMSE denominator: every prediction row whose device has finite
      positive train std;
    * macro nRMSE denominator: the number of devices with finite positive train
      std (each device contributes one per-device RMSE).
    """

    frame = _read_predictions(predictions) if not isinstance(predictions, pd.DataFrame) else predictions.copy()
    _require_columns(frame.columns, PREDICTION_COLUMNS, "predictions")
    names = _normalize_device_names(frame["device_name"], "predictions")
    labels = _finite_numeric(frame["label"], "label", "predictions")
    preds = _finite_numeric(frame["prediction"], "prediction", "predictions")
    frame["device_name"] = names
    frame["label"] = labels
    frame["prediction"] = preds

    if isinstance(reference_train, Mapping):
        stats = {str(name): dict(values) for name, values in reference_train.items()}
    else:
        stats = compute_train_device_stats(reference_train, chunksize=chunksize)

    prediction_devices = set(str(name) for name in names)
    unmatched = sorted(prediction_devices - set(stats))
    if unmatched:
        raise ScoringError(
            "Prediction contains sensors absent from the train reference: "
            f"{unmatched}"
        )

    errors = preds - labels
    num_rows = int(len(frame))
    raw_sse = float(np.square(errors, dtype=np.float64).sum())
    raw_sae = float(np.abs(errors).sum())

    per_device: dict[str, dict[str, Any]] = {}
    normalized_sse = 0.0
    normalized_points = 0
    eligible_nrmse: list[float] = []
    excluded: list[dict[str, Any]] = []
    for name in sorted(prediction_devices):
        selected = names == name
        device_errors = errors[selected]
        train = stats[name]
        train_std = float(train.get("train_std", float("nan")))
        finite_positive_std = bool(np.isfinite(train_std) and train_std > 0.0)
        raw_device_sse = float(np.square(device_errors, dtype=np.float64).sum())
        raw_device_mae = float(np.abs(device_errors).sum() / int(selected.sum()))
        row: dict[str, Any] = {
            "num_queries": int(selected.sum()),
            "train_count": int(train.get("train_count", 0)),
            "train_mean": _json_float(float(train.get("train_mean", float("nan")))),
            "train_std": _json_float(train_std),
            "raw_rmse": float(math.sqrt(raw_device_sse / int(selected.sum()))),
            "raw_mae": raw_device_mae,
            "normalized_eligible": finite_positive_std,
        }
        if finite_positive_std:
            normalized_errors = device_errors / train_std
            device_norm_sse = float(np.square(normalized_errors, dtype=np.float64).sum())
            device_nrmse = float(math.sqrt(device_norm_sse / int(selected.sum())))
            row["nrmse"] = device_nrmse
            row["normalized_num_queries"] = int(selected.sum())
            normalized_sse += device_norm_sse
            normalized_points += int(selected.sum())
            eligible_nrmse.append(device_nrmse)
        else:
            row["nrmse"] = None
            row["normalized_num_queries"] = 0
            reason = "nonfinite_train_std" if not np.isfinite(train_std) else "zero_or_negative_train_std"
            excluded.append(
                {
                    "device_name": name,
                    "reason": reason,
                    "train_std": _json_float(train_std),
                    "num_queries": int(selected.sum()),
                }
            )
        per_device[name] = row

    if normalized_points == 0:
        pooled_nrmse: float | None = None
        macro_nrmse: float | None = None
    else:
        pooled_nrmse = float(math.sqrt(normalized_sse / normalized_points))
        macro_nrmse = float(np.mean(np.asarray(eligible_nrmse, dtype=np.float64)))

    result: dict[str, Any] = {
        "schema_version": 1,
        "num_prediction_rows": num_rows,
        "raw": {
            "rmse": float(math.sqrt(raw_sse / num_rows)),
            "mae": float(raw_sae / num_rows),
            "num_points": num_rows,
            "denominator": num_rows,
        },
        "normalized": {
            "pooled_nrmse": pooled_nrmse,
            "macro_nrmse": macro_nrmse,
            "pooled_num_points": normalized_points,
            "pooled_denominator": normalized_points,
            "macro_num_devices": len(eligible_nrmse),
            "macro_denominator": len(eligible_nrmse),
            "excluded_devices": excluded,
        },
        # Flat aliases make the result convenient for existing summary code.
        "pooled_normalized_rmse": pooled_nrmse,
        "macro_normalized_rmse": macro_nrmse,
        "per_device": per_device,
        "query_identity_hash": query_identity_hash(frame),
    }
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline raw and train-normalized scores for prediction CSVs"
    )
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--reference-train", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.chunksize <= 0:
        raise SystemExit("--chunksize must be positive")
    try:
        result = score_predictions(
            args.predictions,
            args.reference_train,
            chunksize=args.chunksize,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False, allow_nan=False)
    except (OSError, ScoringError, KeyError, ValueError) as exc:
        print(f"offline scoring failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    print(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
