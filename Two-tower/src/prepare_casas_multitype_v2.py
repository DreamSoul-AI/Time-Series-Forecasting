"""Prepare CASAS multi-type event-query protocol v2 datasets.

Protocol v2 keeps the established 2012-07-20--2013-07-25 six-house window
and full-precision timestamps, but expands the LS-only stream:

* QUERY devices: continuous light (LS) and temperature (T) sensors.
* CTX devices: LS/T plus binary motion (M/MA), door (D), and lamp (L)
  sensors.  Binary states are represented as 0/1 and remain regression
  inputs; they are not classification labels in this first protocol version.
* Battery, controller, Zigbee, and system records are deliberately excluded.

Each house is split chronologically 80/10/10 before any multi-house merge,
matching the established project protocol.  The script also writes a manifest
with the frozen device roles and counts so later training configs do not infer
roles from prefixes.

Example:
    python src/prepare_casas_multitype_v2.py

Raw files are expected under:
    /root/autodl-tmp/casas_hh_raw_everything_20120720_20130725/
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import pandas as pd


PROJECT_ROOT: Final = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
DEFAULT_RAW_DIR: Final = Path(
    "/root/autodl-tmp/casas_hh_raw_everything_20120720_20130725"
)
DEFAULT_OUT_DIR: Final = PROJECT_ROOT / "data" / "casas_multitype_v2"
DEFAULT_HOUSES: Final = ("hh101", "hh102", "hh103", "hh104", "hh105", "hh106")
DEFAULT_START: Final = "2012-07-20"
DEFAULT_END: Final = "2013-07-25"

# Sort longest prefixes first: MA must not be classified as M, and LS must not
# be classified as L.
PREFIX_TO_FUNCTION: Final = (
    ("LS", "light"),
    ("MA", "motion_area"),
    ("M", "motion"),
    ("T", "temperature"),
    ("D", "door"),
    ("L", "lamp"),
)
QUERY_FUNCTIONS: Final = frozenset({"light", "temperature"})
CONTEXT_FUNCTIONS: Final = frozenset(
    {"light", "temperature", "motion", "motion_area", "door", "lamp"}
)
STATE_VALUES: Final = {
    "ON": 1.0,
    "OFF": 0.0,
    "OPEN": 1.0,
    "CLOSE": 0.0,
}


def device_function(device_name: str) -> str | None:
    """Classify only protocol-v2 device families; return None for exclusions."""
    name = str(device_name).upper()
    for prefix, function in PREFIX_TO_FUNCTION:
        if name.startswith(prefix):
            return function
    return None


def locate_raw_file(raw_dir: Path, house: str) -> Path:
    matches = sorted(raw_dir.glob(f"{house}.*.txt"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one raw file for {house} in {raw_dir}; found {matches}"
        )
    return matches[0]


def read_and_encode(raw_path: Path, start_date: str, end_date: str) -> pd.DataFrame:
    """Read downloader-format raw events and map supported values to floats."""
    raw = pd.read_csv(
        raw_path,
        sep="\t",
        header=None,
        usecols=[0, 1, 2],
        names=["ts", "d_name", "raw_value"],
        dtype={"d_name": "string", "raw_value": "string"},
    )
    raw["ts"] = pd.to_datetime(raw["ts"], errors="coerce")
    raw = raw.dropna(subset=["ts", "d_name", "raw_value"]).copy()

    start = pd.Timestamp(start_date)
    # Date-only end bounds are inclusive of the full final date.
    end_exclusive = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    raw = raw[(raw["ts"] >= start) & (raw["ts"] < end_exclusive)].copy()
    raw["d_name"] = raw["d_name"].astype(str)
    raw["d_func"] = raw["d_name"].map(device_function)
    raw = raw.dropna(subset=["d_func"]).copy()

    raw_value = raw["raw_value"].str.strip().str.upper()
    mapped = raw_value.map(STATE_VALUES)
    numeric = pd.to_numeric(raw_value, errors="coerce")
    raw["d_value"] = mapped.fillna(numeric)
    raw = raw.dropna(subset=["d_value"]).copy()

    # Lamp sensors are normally 0/100.  Preserve dimmer levels, but express
    # them in the same [0, 1] state space used by the other discrete sensors.
    lamp = raw["d_func"].eq("lamp")
    raw.loc[lamp, "d_value"] = raw.loc[lamp, "d_value"] / 100.0
    raw.loc[lamp, "d_value"] = raw.loc[lamp, "d_value"].clip(0.0, 1.0)
    raw["d_value"] = raw["d_value"].astype("float32")

    raw["role"] = raw["d_func"].map(
        lambda function: "query" if function in QUERY_FUNCTIONS else "context"
    )
    return raw[["ts", "d_name", "d_func", "role", "d_value"]].sort_values(
        "ts", kind="stable"
    ).reset_index(drop=True)


def filter_eligible_devices(
    events: pd.DataFrame,
    min_context_events: int,
    min_light_query_events: int,
    min_temperature_query_events: int,
) -> tuple[pd.DataFrame, dict]:
    """Keep devices with enough data and make the role decision explicit."""
    counts = events["d_name"].value_counts()
    metadata: list[dict] = []
    keep: list[str] = []
    for device_name, count in counts.sort_index().items():
        group = events.loc[events["d_name"].eq(device_name)]
        function = str(group["d_func"].iloc[0])
        requested_role = str(group["role"].iloc[0])
        if function == "light":
            threshold = min_light_query_events
        elif function == "temperature":
            # Temperature is deliberately retained despite its lower event
            # frequency: adding this continuous modality is the point of v2.
            threshold = min_temperature_query_events
        else:
            threshold = min_context_events
        included = int(count) >= threshold
        role = requested_role if included else "drop"
        metadata.append(
            {
                "device": str(device_name),
                "function": function,
                "role": role,
                "events": int(count),
                "unique_values": int(group["d_value"].nunique()),
                "value_min": float(group["d_value"].min()),
                "value_max": float(group["d_value"].max()),
                "reason": None if included else f"events<{threshold}",
            }
        )
        if included:
            keep.append(str(device_name))

    selected = events[events["d_name"].isin(keep)].copy()
    query_devices = sorted(
        row["device"] for row in metadata if row["role"] == "query"
    )
    context_devices = sorted(
        row["device"] for row in metadata if row["role"] in {"query", "context"}
    )
    if not query_devices:
        raise ValueError("No query devices remain after eligibility filtering.")
    return selected, {
        "devices": metadata,
        "query_devices": query_devices,
        "context_devices": context_devices,
    }


def chronological_split(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Use the same global-event 80/10/10 chronological split as prior runs."""
    count = len(events)
    train_end, val_end = int(count * 0.8), int(count * 0.9)
    return {
        "train": events.iloc[:train_end].copy(),
        "val": events.iloc[train_end:val_end].copy(),
        "test": events.iloc[val_end:].copy(),
    }


def prepare_house(
    house: str,
    raw_dir: Path,
    out_dir: Path,
    start_date: str,
    end_date: str,
    min_context_events: int,
    min_light_query_events: int,
    min_temperature_query_events: int,
) -> dict:
    raw_path = locate_raw_file(raw_dir, house)
    events = read_and_encode(raw_path, start_date=start_date, end_date=end_date)
    selected, eligibility = filter_eligible_devices(
        events,
        min_context_events=min_context_events,
        min_light_query_events=min_light_query_events,
        min_temperature_query_events=min_temperature_query_events,
    )
    splits = chronological_split(selected)
    for split, frame in splits.items():
        output = out_dir / f"{house}_multitype_v2_{split}.csv"
        frame.to_csv(output, index=False)

    split_summary = {
        split: {
            "events": int(len(frame)),
            "start": frame["ts"].iloc[0].isoformat() if not frame.empty else None,
            "end": frame["ts"].iloc[-1].isoformat() if not frame.empty else None,
        }
        for split, frame in splits.items()
    }
    return {
        "raw_file": str(raw_path),
        "source_events_after_value_encoding": int(len(events)),
        "selected_events": int(len(selected)),
        "by_function": dict(sorted(Counter(selected["d_func"]).items())),
        "query_devices": eligibility["query_devices"],
        "context_devices": eligibility["context_devices"],
        "devices": eligibility["devices"],
        "splits": split_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--houses", nargs="+", default=list(DEFAULT_HOUSES))
    parser.add_argument("--start-date", default=DEFAULT_START)
    parser.add_argument("--end-date", default=DEFAULT_END)
    parser.add_argument(
        "--min-context-events",
        type=int,
        default=500,
        help="Minimum events for context-only devices (default: 500).",
    )
    parser.add_argument(
        "--min-light-query-events",
        type=int,
        default=2000,
        help="Minimum events for light query devices (default: 2000).",
    )
    parser.add_argument(
        "--min-temperature-query-events",
        type=int,
        default=500,
        help="Minimum events for temperature query devices (default: 500).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    houses = [str(house).lower() for house in args.houses]
    manifest = {
        "protocol": "casas_multitype_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window": {"start": args.start_date, "end": args.end_date},
        "timestamp_precision": "original/full_precision",
        "split_policy": "per-house global-event chronological 80/10/10",
        "value_encoding": {
            "motion": {"OFF": 0.0, "ON": 1.0},
            "motion_area": {"OFF": 0.0, "ON": 1.0},
            "door": {"CLOSE": 0.0, "OPEN": 1.0},
            "lamp": "numeric raw value / 100, clipped to [0, 1]",
        },
        "roles": {
            "query_functions": sorted(QUERY_FUNCTIONS),
            "context_functions": sorted(CONTEXT_FUNCTIONS),
            "excluded_families": ["battery", "button", "controller", "system", "zigbee"],
        },
        "thresholds": {
            "min_context_events": args.min_context_events,
            "min_light_query_events": args.min_light_query_events,
            "min_temperature_query_events": args.min_temperature_query_events,
        },
        "houses": {},
    }
    for house in houses:
        result = prepare_house(
            house=house,
            raw_dir=args.raw_dir,
            out_dir=args.out_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            min_context_events=args.min_context_events,
            min_light_query_events=args.min_light_query_events,
            min_temperature_query_events=args.min_temperature_query_events,
        )
        manifest["houses"][house] = result
        print(
            f"{house}: selected {result['selected_events']:,} events; "
            f"{len(result['query_devices'])} query, "
            f"{len(result['context_devices'])} context devices"
        )

    manifest_path = args.out_dir / "protocol_v2_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
