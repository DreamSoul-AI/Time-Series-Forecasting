"""Measure M2M event-query lengths for CASAS multi-type protocol v2.

The event-query dataset requires fixed TimeMixer context/query lengths.  This
tool computes them from the actual M2M sampling rules without materializing
millions of Dataset samples.  It is intended to be run before choosing a
feasible smoke/full-run configuration.

Example:
    python src/analyze_multitype_v2_lengths.py --house hh105
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "casas_multitype_v2"
DEFAULT_MANIFEST = DEFAULT_DATA_DIR / "protocol_v2_manifest.json"
SPLITS = ("train", "val", "test")


def summary(values: np.ndarray) -> dict[str, int | float]:
    if values.size == 0:
        return {"count": 0}
    quantiles = np.quantile(values, [0.5, 0.9, 0.95, 0.99])
    return {
        "count": int(values.size),
        "min": int(values.min()),
        "p50": float(quantiles[0]),
        "p90": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "p99": float(quantiles[3]),
        "max": int(values.max()),
        "mean": float(values.mean()),
    }


def scan_split(
    csv_path: Path,
    context_devices: set[str],
    query_devices: set[str],
    history_sec: int,
    query_span_sec: int,
    per_device_context_cap: int | None,
) -> dict:
    frame = pd.read_csv(csv_path, usecols=["ts", "d_name"])
    # Do not assume pandas' datetime storage unit: pandas 3 may use
    # datetime64[us], while older versions commonly use datetime64[ns].
    # Relative seconds are all this analysis needs and are unit-stable.
    parsed_ts = pd.to_datetime(frame["ts"], utc=False)
    timestamps = (parsed_ts - parsed_ts.iloc[0]).dt.total_seconds().to_numpy()
    sensors = frame["d_name"].astype(str).to_numpy()
    if not np.all(timestamps[1:] >= timestamps[:-1]):
        raise ValueError(f"{csv_path} is not chronologically sorted")

    context_member = np.isin(sensors, list(context_devices))
    query_member = np.isin(sensors, list(query_devices))
    # Prefix counters permit exact event-index semantics: the current event is
    # excluded from context, and all events at the anchor timestamp are
    # excluded from future queries (matching CasasDataset's searchsorted calls).
    context_prefix = np.concatenate(([0], np.cumsum(context_member, dtype=np.int64)))
    query_prefix = np.concatenate(([0], np.cumsum(query_member, dtype=np.int64)))
    left_idx = np.searchsorted(timestamps, timestamps - history_sec, side="left")
    future_start = np.searchsorted(timestamps, timestamps, side="right")
    future_end = np.searchsorted(
        timestamps, timestamps + query_span_sec, side="right"
    )
    context_counts = context_prefix[np.arange(len(frame))] - context_prefix[left_idx]
    query_counts = query_prefix[future_end] - query_prefix[future_start]

    valid_time = (
        (timestamps >= timestamps[0] + history_sec)
        & (timestamps <= timestamps[-1] - query_span_sec)
    )
    valid = valid_time & (context_counts > 0) & (query_counts > 0)
    raw_context = context_counts[valid]
    raw_query = query_counts[valid]

    result = {
        "events": int(len(frame)),
        "candidate_anchors": int(valid.sum()),
        "uncapped_context_length": summary(raw_context),
        "uncapped_query_length": summary(raw_query),
    }

    if per_device_context_cap is not None:
        # Compute the effective context length after retaining the most recent
        # K events per device.  This mirrors CasasDataset's cap semantics but
        # only measures lengths, not values.
        capped = np.zeros(len(frame), dtype=np.int32)
        for sensor in sorted(context_devices):
            sensor_times = timestamps[sensors == sensor]
            if sensor_times.size == 0:
                continue
            starts = np.searchsorted(sensor_times, timestamps - history_sec, side="left")
            ends = np.searchsorted(sensor_times, timestamps, side="left")
            capped += np.minimum(ends - starts, per_device_context_cap)
        result["context_length_with_per_device_cap"] = {
            "cap": per_device_context_cap,
            **summary(capped[valid]),
        }

    per_sensor = {}
    for sensor in sorted(context_devices):
        sensor_times = timestamps[sensors == sensor]
        if sensor_times.size == 0:
            continue
        starts = np.searchsorted(sensor_times, sensor_times - history_sec, side="left")
        per_sensor[sensor] = {
            "events": int(sensor_times.size),
            "max_events_in_history_window": int((np.arange(sensor_times.size) - starts).max()),
        }
    result["context_per_sensor_window_max"] = per_sensor
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--house", required=True, choices=[f"hh10{i}" for i in range(1, 7)])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--history-sec", type=int, default=21600)
    parser.add_argument("--query-span-sec", type=int, default=1800)
    parser.add_argument(
        "--per-device-context-cap",
        type=int,
        default=32,
        help="Also measure effective length with this cap; pass 0 to disable.",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    house_info = manifest["houses"][args.house]
    cap = args.per_device_context_cap if args.per_device_context_cap > 0 else None
    result = {
        "protocol": manifest["protocol"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "house": args.house,
        "history_sec": args.history_sec,
        "query_span_sec": args.query_span_sec,
        "context_devices": house_info["context_devices"],
        "query_devices": house_info["query_devices"],
        "splits": {},
    }
    for split in SPLITS:
        csv_path = args.data_dir / f"{args.house}_multitype_v2_{split}.csv"
        result["splits"][split] = scan_split(
            csv_path=csv_path,
            context_devices=set(house_info["context_devices"]),
            query_devices=set(house_info["query_devices"]),
            history_sec=args.history_sec,
            query_span_sec=args.query_span_sec,
            per_device_context_cap=cap,
        )
        print(
            f"{split}: uncapped context={result['splits'][split]['uncapped_context_length']} "
            f"query={result['splits'][split]['uncapped_query_length']}"
        )
    output = args.out or args.data_dir / f"{args.house}_multitype_v2_length_stats.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
