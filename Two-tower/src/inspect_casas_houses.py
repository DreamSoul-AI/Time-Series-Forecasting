"""盘点 CASAS multi-house 原始数据与平面图，为后续 embedding 打基础。

扫描 raw txt（tab 分隔：datetime, sensor, message, sensor_type）并输出：
- 每个 house 的时间跨度、事件量、传感器类型分布
- LS / T 设备清单与事件数
- LS 数值可解析比例
- floorplan 是否存在
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

PREFIX_TO_FAMILY = {
    "LS": "light",
    "L": "light_switch",
    "LL": "light_switch",
    "T": "temperature",
    "M": "motion",
    "MA": "motion_area",
    "D": "door",
    "BA": "battery",
    "BAT": "battery",
    "ZB": "zigbee",
    "I": "item",
}


def sensor_family(name: str) -> str:
    for prefix in sorted(PREFIX_TO_FAMILY, key=len, reverse=True):
        if name.startswith(prefix):
            return PREFIX_TO_FAMILY[prefix]
    return "other"


def parse_house_id(path: Path) -> str:
    m = re.match(r"(hh\d+)", path.name, re.I)
    return m.group(1).lower() if m else path.stem.lower()


def parse_span_from_name(path: Path) -> Optional[str]:
    m = re.search(r"(\d{8})-(\d{8})", path.name)
    if not m:
        return None
    s, e = m.groups()
    return f"{s[:4]}-{s[4:6]}-{s[6:]} ~ {e[:4]}-{e[4:6]}-{e[6:]}"


@dataclass
class HouseStats:
    house_id: str
    raw_file: Optional[str] = None
    filename_span: Optional[str] = None
    floorplan: Optional[str] = None
    total_events: int = 0
    ts_min: Optional[str] = None
    ts_max: Optional[str] = None
    span_days: Optional[float] = None
    unique_sensors: int = 0
    family_counts: Dict[str, int] = field(default_factory=dict)
    sensortype_counts: Dict[str, int] = field(default_factory=dict)
    ls_devices: Dict[str, int] = field(default_factory=dict)
    t_devices: Dict[str, int] = field(default_factory=dict)
    ls_numeric_events: int = 0
    ls_non_numeric_events: int = 0
    ls_value_min: Optional[float] = None
    ls_value_max: Optional[float] = None
    suitable_for_ls_task: bool = False
    notes: List[str] = field(default_factory=list)


def find_floorplan(floorplan_dir: Path, house_id: str) -> Optional[Path]:
    candidates = [
        floorplan_dir / f"{house_id}.png",
        floorplan_dir / f"{house_id.upper()}.png",
        floorplan_dir / f"{house_id.upper()}-sensormap.png",
        floorplan_dir / f"{house_id}-sensormap.png",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def scan_raw_file(path: Path, stats: HouseStats) -> None:
    sensor_set: Set[str] = set()
    family_counts: Counter = Counter()
    sensortype_counts: Counter = Counter()
    ls_counts: Counter = Counter()
    t_counts: Counter = Counter()
    ts_min: Optional[datetime] = None
    ts_max: Optional[datetime] = None
    ls_numeric = 0
    ls_non_numeric = 0
    ls_vmin: Optional[float] = None
    ls_vmax: Optional[float] = None
    total = 0

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            ts_str, sensor, message = parts[0], parts[1], parts[2]
            stype = parts[3] if len(parts) > 3 else ""
            try:
                ts = datetime.fromisoformat(ts_str.replace(" ", "T", 1))
            except ValueError:
                continue

            total += 1
            sensor_set.add(sensor)
            family = sensor_family(sensor)
            family_counts[family] += 1
            if stype:
                sensortype_counts[stype] += 1

            if ts_min is None or ts < ts_min:
                ts_min = ts
            if ts_max is None or ts > ts_max:
                ts_max = ts

            if sensor.startswith("LS"):
                ls_counts[sensor] += 1
                try:
                    val = float(message)
                except ValueError:
                    ls_non_numeric += 1
                else:
                    ls_numeric += 1
                    ls_vmin = val if ls_vmin is None else min(ls_vmin, val)
                    ls_vmax = val if ls_vmax is None else max(ls_vmax, val)
            elif sensor.startswith("T"):
                t_counts[sensor] += 1

    stats.total_events = total
    stats.unique_sensors = len(sensor_set)
    stats.family_counts = dict(sorted(family_counts.items(), key=lambda x: -x[1]))
    stats.sensortype_counts = dict(
        sorted(sensortype_counts.items(), key=lambda x: -x[1])[:12]
    )
    stats.ls_devices = dict(sorted(ls_counts.items(), key=lambda x: (-x[1], x[0])))
    stats.t_devices = dict(sorted(t_counts.items(), key=lambda x: (-x[1], x[0])))
    stats.ls_numeric_events = ls_numeric
    stats.ls_non_numeric_events = ls_non_numeric
    stats.ls_value_min = ls_vmin
    stats.ls_value_max = ls_vmax

    if ts_min and ts_max:
        stats.ts_min = ts_min.strftime("%Y-%m-%d %H:%M:%S")
        stats.ts_max = ts_max.strftime("%Y-%m-%d %H:%M:%S")
        stats.span_days = (ts_max - ts_min).total_seconds() / 86400.0

    n_ls = len(ls_counts)
    ls_total = sum(ls_counts.values())
    if n_ls == 0:
        stats.notes.append("无 LS 光照传感器")
    elif ls_total < 5000:
        stats.notes.append(f"LS 事件偏少 ({ls_total:,})")
    if ls_non_numeric > 0:
        stats.notes.append(f"LS 含 {ls_non_numeric:,} 条非数值事件")
    if stats.span_days is not None and stats.span_days < 180:
        stats.notes.append(f"跨度仅 {stats.span_days:.0f} 天 (<6 个月)")

    stats.suitable_for_ls_task = (
        n_ls >= 3 and ls_total >= 5000 and ls_numeric > ls_non_numeric
    )


def render_markdown(rows: List[HouseStats], out_path: Path) -> None:
    lines = [
        "# CASAS Multi-House 数据盘点",
        "",
        "| House | 原始文件 | 时间跨度(实际) | 天数 | 总事件 | LS数 | LS事件 | T数 | 平面图 | 适合LS任务 |",
        "|-------|----------|----------------|------|--------|------|--------|-----|--------|------------|",
    ]
    for r in rows:
        lines.append(
            "| {house} | {raw} | {span} | {days} | {total:,} | {nls} | {lse:,} | {nt} | {fp} | {ok} |".format(
                house=r.house_id,
                raw="✅" if r.raw_file else "❌",
                span=f"{r.ts_min or '-'} → {r.ts_max or '-'}",
                days=f"{r.span_days:.0f}" if r.span_days else "-",
                total=r.total_events,
                nls=len(r.ls_devices),
                lse=sum(r.ls_devices.values()),
                nt=len(r.t_devices),
                fp="✅" if r.floorplan else "❌",
                ok="✅" if r.suitable_for_ls_task else "⚠️",
            )
        )

    lines += ["", "## 各 House 详情", ""]
    for r in rows:
        lines += [
            f"### {r.house_id}",
            f"- 原始文件: `{r.raw_file or '缺失'}`",
            f"- 文件名标注跨度: {r.filename_span or '-'}",
            f"- 平面图: `{r.floorplan or '缺失'}`",
            f"- 传感器家族分布: {r.family_counts}",
            f"- LS 设备 ({len(r.ls_devices)}): "
            + ", ".join(f"{k}({v:,})" for k, v in r.ls_devices.items())
            if r.ls_devices
            else "无",
            f"- T 设备 ({len(r.t_devices)}): "
            + ", ".join(f"{k}({v:,})" for k, v in r.t_devices.items())
            if r.t_devices
            else "无",
            f"- LS 数值范围: {r.ls_value_min} ~ {r.ls_value_max}",
            f"- 备注: {'; '.join(r.notes) if r.notes else '无'}",
            "",
        ]

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect CASAS multi-house raw data")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/root/autodl-tmp/casas_hh_raw"),
    )
    parser.add_argument(
        "--floorplan-dir",
        type=Path,
        default=None,
        help="defaults to <raw-dir>/floorplans",
    )
    parser.add_argument(
        "--houses",
        nargs="*",
        default=[f"hh{h}" for h in range(101, 108)],
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/root/autodl-tmp/casas_hh_raw/inspect"),
    )
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    floorplan_dir = args.floorplan_dir or (raw_dir / "floorplans")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_by_house: Dict[str, Path] = {}
    for p in sorted(raw_dir.glob("hh*.txt")):
        hid = parse_house_id(p)
        raw_by_house[hid] = p

    rows: List[HouseStats] = []
    for house_id in args.houses:
        house_id = house_id.lower()
        stats = HouseStats(house_id=house_id)
        fp = find_floorplan(floorplan_dir, house_id)
        stats.floorplan = str(fp) if fp else None

        raw_path = raw_by_house.get(house_id)
        if raw_path:
            stats.raw_file = str(raw_path)
            stats.filename_span = parse_span_from_name(raw_path)
            print(f"[scan] {house_id} <- {raw_path.name}")
            scan_raw_file(raw_path, stats)
        else:
            stats.notes.append("缺少原始 txt（仅有平面图或其他来源）")
        rows.append(stats)

    json_path = out_dir / "house_inventory.json"
    csv_path = out_dir / "house_inventory.csv"
    md_path = out_dir / "house_inventory.md"

    payload = [asdict(r) for r in rows]
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    import csv

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "house_id",
                "raw_file",
                "floorplan",
                "ts_min",
                "ts_max",
                "span_days",
                "total_events",
                "n_ls",
                "ls_events",
                "n_t",
                "suitable_for_ls_task",
                "notes",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "house_id": r.house_id,
                    "raw_file": r.raw_file or "",
                    "floorplan": r.floorplan or "",
                    "ts_min": r.ts_min or "",
                    "ts_max": r.ts_max or "",
                    "span_days": f"{r.span_days:.1f}" if r.span_days else "",
                    "total_events": r.total_events,
                    "n_ls": len(r.ls_devices),
                    "ls_events": sum(r.ls_devices.values()),
                    "n_t": len(r.t_devices),
                    "suitable_for_ls_task": r.suitable_for_ls_task,
                    "notes": "; ".join(r.notes),
                }
            )

    render_markdown(rows, md_path)
    print(f"\n[done] wrote:\n  {json_path}\n  {csv_path}\n  {md_path}")


if __name__ == "__main__":
    main()
