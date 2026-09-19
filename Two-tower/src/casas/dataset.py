"""CASAS 事件流数据集。

提供训练采样和标签生成逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class QueryConfig:
    history_window_sec: int = 3600
    context_max_len: int = 256
    query_max_len: int = 32
    query_mode: str = "random"
    count_delta: int = 300
    query_span_sec: Optional[int] = None
    min_queries: int = 1
    # Optional time-uniform anchor subsampling. When enabled, retain the first
    # eligible anchor in every interval within each stream/group. This avoids
    # letting high-frequency devices determine the number of training samples.
    anchor_interval_sec: Optional[int] = None
    # 每设备截断：在 history 窗口内，每个设备只保留最近 K 个 event（None/<=0 表示不启用）。
    context_per_device_cap: Optional[int] = None
    # 按设备覆盖 context cap：{device_name: cap}。未列出的设备沿用 context_per_device_cap。
    context_per_device_cap_overrides: Optional[dict] = None
    # 每设备查询槽位：启用后 query 在未来窗口内每设备最多保留最近 K 个 event，不足补 padding。
    query_per_device_cap: Optional[int] = None
    # per-device 选出事件后的排列方式：time/global_time 保持全局时间序；device_block 每设备一个连续 block。
    per_device_event_order: str = "time"
    binary_threshold: float = 0.0
    seed: Optional[int] = None
    value_key: str = "d_value"
    sensor_key: str = "d_name"
    timestamp_key: str = "ts"
    # 多房屋/多序列隔离：设置后，context/query/target 只在同一 group 内构造。
    group_key: Optional[str] = None
    # 设备过滤：None/空列表表示不过滤。
    context_sensors: Optional[List[str]] = None
    query_sensors: Optional[List[str]] = None
    # 锚点筛选用的 context 设备集合。None 表示沿用 context_sensors。
    # O2O 任务会把实际 context 限定到目标设备，但锚点仍应按 M2M 的设备池判断。
    anchor_context_sensors: Optional[List[str]] = None


class CasasDataset(Dataset):
    """CASAS 事件流抽样数据集。"""

    def __init__(
        self,
        events: Iterable,
        config: QueryConfig,
        split: str = "train",
        sensor_vocab: Optional[Dict[str, int]] = None,
        value_mean: float = 0.0,
        value_std: float = 1.0,
        value_stats_by_sensor: Optional[Dict[str, tuple]] = None,
    ):
        self.cfg = config
        self.split = split
        self._rng = np.random.default_rng(config.seed)
        self.value_mean = float(value_mean)
        self.value_std = float(value_std) if abs(value_std) > 1e-8 else 1.0
        self.value_stats_by_sensor = value_stats_by_sensor or {}

        (
            self.timestamps,
            self.sensor_indices,
            self.raw_values,
            self.values,
            self.sensor_vocab,
            self.base_timestamp,
            self.group_indices,
            self.group_vocab,
        ) = self._prepare_events(events, sensor_vocab)
        if self.group_indices is None:
            self.sensor_timestamps = {
                int(sensor_idx): self.timestamps[self.sensor_indices == sensor_idx]
                for sensor_idx in np.unique(self.sensor_indices)
            }
            self.group_time_bounds = None
        else:
            self.sensor_timestamps = {}
            self.group_time_bounds = {}
            for group_idx in np.unique(self.group_indices):
                group_times = self.timestamps[self.group_indices == group_idx]
                self.group_time_bounds[int(group_idx)] = (
                    float(group_times[0]),
                    float(group_times[-1]),
                )
            for sensor_idx in np.unique(self.sensor_indices):
                sensor_mask = self.sensor_indices == sensor_idx
                for group_idx in np.unique(self.group_indices[sensor_mask]):
                    mask = sensor_mask & (self.group_indices == group_idx)
                    self.sensor_timestamps[(int(sensor_idx), int(group_idx))] = self.timestamps[mask]

        # 解析设备过滤集合，并预计算成员布尔掩码（覆盖全体事件）。
        self.context_sensor_ids = self._resolve_sensor_ids(config.context_sensors)
        self.query_sensor_ids = self._resolve_sensor_ids(config.query_sensors)
        self.context_cap_overrides: Optional[Dict[int, int]] = None
        if config.context_per_device_cap_overrides:
            overrides: Dict[int, int] = {}
            for name, cap_value in config.context_per_device_cap_overrides.items():
                if name not in self.sensor_vocab:
                    raise KeyError(
                        f"context cap override 设备 {name} 不在 sensor_vocab 中"
                    )
                overrides[int(self.sensor_vocab[name])] = int(cap_value)
            self.context_cap_overrides = overrides or None
        self.anchor_context_sensor_ids = self._resolve_sensor_ids(config.anchor_context_sensors)
        self.context_member = (
            np.isin(self.sensor_indices, self.context_sensor_ids)
            if self.context_sensor_ids is not None
            else None
        )
        self.query_member = (
            np.isin(self.sensor_indices, self.query_sensor_ids)
            if self.query_sensor_ids is not None
            else None
        )
        if config.anchor_context_sensors is None:
            self.anchor_context_member = self.context_member
        elif self.anchor_context_sensor_ids is None:
            self.anchor_context_member = None
        else:
            self.anchor_context_member = np.isin(
                self.sensor_indices,
                self.anchor_context_sensor_ids,
            )
        self._all_sensor_ids = np.sort(np.unique(self.sensor_indices).astype(np.int64))
        self._sensor_ids_cache: Dict[tuple[str, int], np.ndarray] = {}
        self.per_device_slot_mode = (
            config.query_per_device_cap is not None
            and int(config.query_per_device_cap) > 0
        )
        self.per_device_event_order = self._normalize_per_device_event_order(
            config.per_device_event_order
        )
        if self.per_device_slot_mode:
            if config.context_per_device_cap is None or int(config.context_per_device_cap) <= 0:
                raise ValueError("query_per_device_cap requires context_per_device_cap > 0")

        self.value_dim = self.values.shape[1]
        self.anchor_indices = self._build_anchor_indices()
        if len(self.anchor_indices) == 0:
            raise ValueError("没有可用的锚点，请检查窗口参数或数据长度。")

    def __len__(self):
        return len(self.anchor_indices)

    def __getitem__(self, index):
        anchor_idx = self.anchor_indices[index]
        anchor_time = self.timestamps[anchor_idx]

        context_result = self._build_context(anchor_idx)
        if self.per_device_slot_mode:
            context_sensor, context_value, context_time, context_slot_mask = context_result
            query_sensor, query_time, query_indices, query_slot_mask = self._build_queries(anchor_idx)
            targets = self._build_targets(
                query_indices,
                query_sensor=query_sensor,
                query_time=query_time,
                query_mask=query_slot_mask,
            )
        else:
            context_sensor, context_value, context_time = context_result
            query_indices = self._build_queries(anchor_idx)
            query_sensor = self.sensor_indices[query_indices]
            query_time = self.timestamps[query_indices]
            targets = self._build_targets(query_indices)

        sample = {
            "anchor_time": torch.tensor(anchor_time, dtype=torch.float32),
            "context_sensor": torch.from_numpy(context_sensor.astype(np.int64)),
            "context_value": torch.from_numpy(context_value.astype(np.float32)),
            "context_time": torch.from_numpy(context_time.astype(np.float32)),
            "query_sensor": torch.from_numpy(query_sensor.astype(np.int64)),
            "query_time": torch.from_numpy(query_time.astype(np.float32)),
        }
        if self.per_device_slot_mode:
            sample["context_slot_mask"] = torch.from_numpy(context_slot_mask.astype(np.bool_))
            sample["query_slot_mask"] = torch.from_numpy(query_slot_mask.astype(np.bool_))
        sample.update({k: torch.from_numpy(v) for k, v in targets.items()})
        return sample

    # ------------------------------------------------------------------
    # 数据准备
    # ------------------------------------------------------------------
    def _prepare_events(
        self,
        events: Iterable,
        sensor_vocab: Optional[Dict[str, int]],
    ):
        if isinstance(events, pd.DataFrame):
            df = events.copy()
        else:
            df = pd.DataFrame(events)

        cfg = self.cfg
        if cfg.timestamp_key not in df:
            raise KeyError(f"缺少时间戳列 {cfg.timestamp_key}")

        ts_raw = df[cfg.timestamp_key]

        def _calendar_relative_seconds(ts_dt: pd.Series):
            """E0.2 修复：时间原点取首事件所在周的周一 00:00（本地时间）。

            这样 remainder(t, 86400) 等于真实本地时刻、remainder(t, 604800) 是
            周一锚定的星期相位，且 train/val/test 各 split 的日历相位一致。
            旧实现以各 split 首事件为原点，相位既不对齐日历、也不跨 split 一致。
            """
            base = ts_dt.min()
            week_anchor = base.normalize() - pd.Timedelta(days=int(base.weekday()))
            seconds = (ts_dt - week_anchor).dt.total_seconds().astype(np.float64)
            return seconds, base

        # 修复 numpy 2.x 兼容性问题
        try:
            if np.issubdtype(ts_raw.dtype, np.number):
                timestamps = ts_raw.astype(np.float64)
                base_ts = float(timestamps.min())
            else:
                ts_dt = pd.to_datetime(ts_raw)
                timestamps, base_ts = _calendar_relative_seconds(ts_dt)
        except TypeError:
            # numpy 2.x 下 StringDtype 的兼容处理
            ts_dt = pd.to_datetime(ts_raw)
            timestamps, base_ts = _calendar_relative_seconds(ts_dt)

        df = df.assign(_ts=timestamps).sort_values("_ts").reset_index(drop=True)
        timestamps = df["_ts"].to_numpy(np.float64)

        if cfg.sensor_key not in df:
            df[cfg.sensor_key] = "sensor_0"

        sensor_names = df[cfg.sensor_key].astype(str)
        if sensor_vocab is None:
            unique_sensors = sorted(sensor_names.unique())
            sensor_vocab = {name: idx for idx, name in enumerate(unique_sensors)}

        sensor_indices = sensor_names.map(sensor_vocab).to_numpy(np.int64)

        group_indices = None
        group_vocab = None
        if cfg.group_key:
            if cfg.group_key not in df:
                raise KeyError(f"缺少 group_key 列 {cfg.group_key}")
            group_names = df[cfg.group_key].astype(str)
            unique_groups = sorted(group_names.unique())
            group_vocab = {name: idx for idx, name in enumerate(unique_groups)}
            group_indices = group_names.map(group_vocab).to_numpy(np.int64)

        if cfg.value_key in df:
            values = df[cfg.value_key].to_numpy(np.float32)
        else:
            values = np.zeros(len(df), dtype=np.float32)
        raw_values = np.nan_to_num(values, nan=0.0).reshape(-1, 1)

        if self.value_stats_by_sensor:
            # 按设备归一化：每个事件用其设备的 (mean, std)。
            means = np.array(
                [
                    self.value_stats_by_sensor.get(name, (self.value_mean, self.value_std))[0]
                    for name in sensor_names
                ],
                dtype=np.float32,
            ).reshape(-1, 1)
            stds = np.array(
                [
                    self.value_stats_by_sensor.get(name, (self.value_mean, self.value_std))[1]
                    for name in sensor_names
                ],
                dtype=np.float32,
            ).reshape(-1, 1)
            stds = np.where(np.abs(stds) > 1e-8, stds, 1.0)
            values = ((raw_values - means) / stds).astype(np.float32)
        else:
            values = ((raw_values - self.value_mean) / self.value_std).astype(np.float32)

        return timestamps, sensor_indices, raw_values, values, sensor_vocab, base_ts, group_indices, group_vocab

    def _resolve_sensor_ids(self, sensor_names) -> Optional[np.ndarray]:
        """把设备名列表解析为索引数组；None 或空列表表示不过滤。"""
        if not sensor_names:
            return None
        ids = []
        for name in sensor_names:
            if name not in self.sensor_vocab:
                raise KeyError(f"设备 {name} 不在 sensor_vocab 中: {sorted(self.sensor_vocab)}")
            ids.append(int(self.sensor_vocab[name]))
        return np.asarray(sorted(set(ids)), dtype=np.int64)

    def _filter_same_group(self, indices: np.ndarray, anchor_idx: int) -> np.ndarray:
        if self.group_indices is None or indices.shape[0] == 0:
            return indices
        group_idx = self.group_indices[anchor_idx]
        return indices[self.group_indices[indices] == group_idx]

    @staticmethod
    def _normalize_per_device_event_order(order: str) -> str:
        value = str(order or "time").strip().lower().replace("-", "_")
        aliases = {
            "time": "time",
            "global_time": "time",
            "chronological": "time",
            "device_block": "device_block",
            "block": "device_block",
            "per_device_block": "device_block",
        }
        if value not in aliases:
            raise ValueError(
                "per_device_event_order must be one of "
                "time/global_time/chronological/device_block/block"
            )
        return aliases[value]

    def _sensor_ids_for_anchor(self, member: Optional[np.ndarray], anchor_idx: int) -> np.ndarray:
        if member is self.context_member:
            cache_name = "context"
            fixed_ids = self.context_sensor_ids
        elif member is self.query_member:
            cache_name = "query"
            fixed_ids = self.query_sensor_ids
        else:
            cache_name = "all" if member is None else f"member_{id(member)}"
            fixed_ids = None

        group_key = -1
        if self.group_indices is not None:
            group_key = int(self.group_indices[anchor_idx])
        cache_key = (cache_name, group_key)
        cached = self._sensor_ids_cache.get(cache_key)
        if cached is not None:
            return cached

        if self.group_indices is None and fixed_ids is not None:
            ids = fixed_ids
        elif self.group_indices is None and member is None:
            ids = self._all_sensor_ids
        else:
            mask = np.ones(self.sensor_indices.shape[0], dtype=bool)
            if member is not None:
                mask &= member
            if self.group_indices is not None:
                mask &= self.group_indices == self.group_indices[anchor_idx]
            ids = np.sort(np.unique(self.sensor_indices[mask]).astype(np.int64))

        self._sensor_ids_cache[cache_key] = ids
        return ids

    def _build_per_device_slots(
        self,
        base_indices: np.ndarray,
        sensor_ids: np.ndarray,
        cap: int,
        take: str,
    ):
        total = int(sensor_ids.shape[0]) * int(cap)
        slot_sensor = np.zeros(total, dtype=np.int64)
        slot_value = np.zeros((total, self.value_dim), dtype=np.float32)
        slot_time = np.zeros(total, dtype=np.float64)
        slot_indices = np.full(total, -1, dtype=np.int64)
        slot_mask = np.ones(total, dtype=np.bool_)

        selected_by_sensor = []
        for pos, sensor_id in enumerate(sensor_ids):
            sensor_indices = base_indices[self.sensor_indices[base_indices] == int(sensor_id)]
            if take == "last":
                selected = sensor_indices[-cap:]
            elif take == "first":
                selected = sensor_indices[:cap]
            else:
                raise ValueError(f"Unsupported per-device slot take={take!r}")
            selected_by_sensor.append((pos, int(sensor_id), selected))

        if self.per_device_event_order == "time":
            selected_all = [
                int(idx)
                for _, _, selected in selected_by_sensor
                for idx in selected
            ]
            if selected_all:
                selected_indices = np.asarray(sorted(selected_all), dtype=np.int64)
                valid_len = selected_indices.shape[0]
                # Historical context is left-padded so its newest event stays
                # aligned with the final context slot. Future query slots keep
                # their original right-padding behavior.
                valid_start = total - valid_len if take == "last" else 0
                valid_end = valid_start + valid_len
                slot_indices[valid_start:valid_end] = selected_indices
                slot_sensor[valid_start:valid_end] = self.sensor_indices[selected_indices]
                slot_value[valid_start:valid_end] = self.values[selected_indices]
                slot_time[valid_start:valid_end] = self.timestamps[selected_indices].astype(np.float64)
                slot_mask[valid_start:valid_end] = False
            return slot_sensor, slot_value, slot_time, slot_indices, slot_mask

        for pos, sensor_id, selected in selected_by_sensor:
            start = pos * cap
            end = start + cap
            slot_sensor[start:end] = int(sensor_id)
            if selected.shape[0] == 0:
                continue
            valid_start = end - selected.shape[0] if take == "last" else start
            valid_end = valid_start + selected.shape[0]
            slot_indices[valid_start:valid_end] = selected
            slot_value[valid_start:valid_end] = self.values[selected]
            slot_time[valid_start:valid_end] = self.timestamps[selected].astype(np.float64)
            slot_mask[valid_start:valid_end] = False

        return slot_sensor, slot_value, slot_time, slot_indices, slot_mask

    def _build_anchor_indices(self):
        cfg = self.cfg
        history = cfg.history_window_sec
        future_span = self._get_query_span()
        min_future_events = max(1, cfg.min_queries)
        anchor_interval_sec = cfg.anchor_interval_sec
        if anchor_interval_sec is not None and anchor_interval_sec <= 0:
            anchor_interval_sec = None

        anchors = []
        retained_buckets = set()
        for idx, t in enumerate(self.timestamps):
            if self.group_indices is None:
                stream_start = self.timestamps[0]
                stream_end = self.timestamps[-1]
            else:
                stream_start, stream_end = self.group_time_bounds[int(self.group_indices[idx])]
            min_time = stream_start + history
            max_time = stream_end - future_span
            if t < min_time or t > max_time:
                continue
            left_bound = t - history
            left_idx = np.searchsorted(self.timestamps, left_bound, side="left")
            if self.group_indices is None:
                if idx - left_idx <= 0:
                    continue
                if self.anchor_context_member is not None:
                    if not self.anchor_context_member[left_idx:idx].any():
                        continue
            else:
                context_indices = np.arange(left_idx, idx, dtype=np.int64)
                context_indices = self._filter_same_group(context_indices, idx)
                if context_indices.shape[0] == 0:
                    continue
                if (
                    self.anchor_context_member is not None
                    and not self.anchor_context_member[context_indices].any()
                ):
                    continue
            future_indices = self._future_event_indices(t, anchor_idx=idx)
            if self.per_device_slot_mode and future_indices.shape[0] > 0:
                cap = int(cfg.query_per_device_cap)
                sensor_ids = self._sensor_ids_for_anchor(self.query_member, idx)
                if sensor_ids.shape[0] == 0:
                    future_count = 0
                else:
                    future_sensors = self.sensor_indices[future_indices]
                    counts = np.bincount(
                        future_sensors,
                        minlength=max(int(sensor_ids.max()) + 1, int(future_sensors.max()) + 1),
                    )
                    future_count = int(np.minimum(counts[sensor_ids], cap).sum())
            else:
                future_count = int(future_indices.shape[0])
            if future_count < min_future_events:
                continue
            if anchor_interval_sec is not None:
                group_id = (
                    0
                    if self.group_indices is None
                    else int(self.group_indices[idx])
                )
                bucket = int((t - stream_start) // anchor_interval_sec)
                bucket_key = (group_id, bucket)
                if bucket_key in retained_buckets:
                    continue
                retained_buckets.add(bucket_key)
            anchors.append(idx)
        return anchors

    # ------------------------------------------------------------------
    # 构建上下文与查询
    # ------------------------------------------------------------------
    def _get_query_span(self) -> int:
        cfg = self.cfg
        if cfg.query_span_sec is not None:
            return cfg.query_span_sec
        return max(cfg.count_delta * cfg.query_max_len, cfg.count_delta)

    def _future_event_indices(self, anchor_time: float, anchor_idx: Optional[int] = None) -> np.ndarray:
        span = self._get_query_span()
        start_idx = np.searchsorted(self.timestamps, anchor_time, side="right")
        if self.group_indices is not None and anchor_idx is not None:
            _, stream_end = self.group_time_bounds[int(self.group_indices[anchor_idx])]
        else:
            stream_end = self.timestamps[-1]
        end_time = min(anchor_time + span, stream_end)
        end_idx = np.searchsorted(self.timestamps, end_time, side="right")
        indices = np.arange(start_idx, end_idx, dtype=np.int64)
        if anchor_idx is not None:
            indices = self._filter_same_group(indices, anchor_idx)
        if self.query_member is not None and indices.shape[0] > 0:
            indices = indices[self.query_member[indices]]
        return indices

    def _build_context(self, anchor_idx: int):
        cfg = self.cfg
        anchor_time = self.timestamps[anchor_idx]
        left_bound = anchor_time - cfg.history_window_sec
        left_idx = np.searchsorted(self.timestamps, left_bound, side="left")

        context_indices = np.arange(left_idx, anchor_idx, dtype=np.int64)
        context_indices = self._filter_same_group(context_indices, anchor_idx)
        if self.context_member is not None and context_indices.shape[0] > 0:
            context_indices = context_indices[self.context_member[context_indices]]

        if self.per_device_slot_mode:
            cap = int(cfg.context_per_device_cap)
            sensor_ids = self._sensor_ids_for_anchor(self.context_member, anchor_idx)
            sensor, value, time, _, mask = self._build_per_device_slots(
                context_indices,
                sensor_ids,
                cap,
                take="last",
            )
            return sensor, value, time, mask

        # 每设备截断：在 history 窗口内，每个设备只保留最近 K 个 event（保持时间序）。
        cap = getattr(cfg, "context_per_device_cap", None)
        overrides = self.context_cap_overrides
        has_default_cap = cap is not None and cap > 0
        if (has_default_cap or overrides) and context_indices.shape[0] > 0:
            devs = self.sensor_indices[context_indices]
            # context_indices 为时间升序；反转后取每设备前 K 个 = 最近 K 个。
            rev = devs[::-1]
            sort_idx = np.argsort(rev, kind="stable")
            _, counts = np.unique(rev[sort_idx], return_counts=True)
            ranks_sorted = (
                np.concatenate([np.arange(c) for c in counts])
                if counts.size
                else np.empty(0, dtype=np.int64)
            )
            ranks = np.empty(rev.shape[0], dtype=np.int64)
            ranks[sort_idx] = ranks_sorted
            default_cap = int(cap) if has_default_cap else np.iinfo(np.int64).max
            if overrides:
                caps = np.full(rev.shape[0], default_cap, dtype=np.int64)
                for sensor_id, sensor_cap in overrides.items():
                    caps[rev == sensor_id] = sensor_cap
                keep = (ranks < caps)[::-1]
            else:
                keep = (ranks < default_cap)[::-1]
            context_indices = context_indices[keep]

        sensor = self.sensor_indices[context_indices]
        value = self.values[context_indices]
        time = self.timestamps[context_indices]

        if sensor.shape[0] > cfg.context_max_len:
            sensor = sensor[-cfg.context_max_len :]
            value = value[-cfg.context_max_len :]
            time = time[-cfg.context_max_len :]

        return sensor, value, time

    def _build_queries(self, anchor_idx: int):
        cfg = self.cfg
        anchor_time = self.timestamps[anchor_idx]
        if self.per_device_slot_mode:
            cap = int(cfg.query_per_device_cap)
            sensor_ids = self._sensor_ids_for_anchor(self.query_member, anchor_idx)
            future_indices = self._future_event_indices(anchor_time, anchor_idx=anchor_idx)
            sensor, _, time, indices, mask = self._build_per_device_slots(
                future_indices,
                sensor_ids,
                cap,
                take="first",
            )
            return sensor, time, indices, mask

        max_len = max(cfg.min_queries, cfg.query_max_len)
        future_indices = self._future_event_indices(anchor_time, anchor_idx=anchor_idx)
        if future_indices.shape[0] == 0:
            return future_indices

        max_queries = min(max_len, future_indices.shape[0])
        if cfg.query_mode == "first":
            query_indices = future_indices[:max_queries]
        elif self.split == "train" and cfg.query_mode == "random":
            min_queries = min(max(1, cfg.min_queries), max_queries)
            if min_queries == max_queries:
                num_queries = max_queries
            else:
                num_queries = int(self._rng.integers(min_queries, max_queries + 1))
            query_indices = np.sort(self._rng.choice(future_indices, size=num_queries, replace=False))
        else:
            if future_indices.shape[0] <= max_queries:
                query_indices = future_indices
            else:
                positions = np.linspace(
                    0,
                    future_indices.shape[0] - 1,
                    num=max_queries,
                    dtype=np.int64,
                )
                query_indices = future_indices[positions]
        return query_indices.astype(np.int64)

    def _build_targets(
        self,
        query_indices: np.ndarray,
        query_sensor: Optional[np.ndarray] = None,
        query_time: Optional[np.ndarray] = None,
        query_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        cfg = self.cfg
        if query_sensor is None:
            query_time = self.timestamps[query_indices]
            query_sensor = self.sensor_indices[query_indices]
            query_mask = np.zeros(query_indices.shape[0], dtype=np.bool_)
        elif query_time is None or query_mask is None:
            raise ValueError("query_sensor/query_time/query_mask must be provided together")
        L = len(query_indices)
        binary = np.zeros((L, 1), dtype=np.float32)
        count = np.zeros((L, 1), dtype=np.float32)
        tte = np.zeros((L, 1), dtype=np.float32)
        reg = np.zeros((L, self.value_dim), dtype=np.float32)

        mask_binary = np.zeros((L,), dtype=bool)
        mask_count = np.zeros((L,), dtype=bool)
        mask_tte = np.zeros((L,), dtype=bool)
        mask_reg = np.zeros((L,), dtype=bool)

        for i, (qt, sensor_idx) in enumerate(zip(query_time, query_sensor)):
            if query_mask is not None and query_mask[i]:
                continue
            event_idx = int(query_indices[i])
            if event_idx < 0:
                continue
            val = self.values[event_idx]
            raw_val = self.raw_values[event_idx]
            reg[i] = val
            binary[i, 0] = 1.0 if raw_val[0] > cfg.binary_threshold else 0.0
            mask_binary[i] = True
            mask_reg[i] = True

            if self.group_indices is None:
                sensor_times = self.sensor_timestamps[int(sensor_idx)]
                stream_end = self.timestamps[-1]
            else:
                group_idx = int(self.group_indices[query_indices[i]])
                sensor_times = self.sensor_timestamps[(int(sensor_idx), group_idx)]
                stream_end = self.group_time_bounds[group_idx][1]
            end_time = qt + cfg.count_delta
            if end_time <= stream_end:
                start_idx = np.searchsorted(sensor_times, qt, side="left")
                end_idx = np.searchsorted(sensor_times, end_time, side="left")
                count[i, 0] = float(max(0, end_idx - start_idx))
                mask_count[i] = True

            next_idx = np.searchsorted(sensor_times, qt, side="right")
            if next_idx < len(sensor_times):
                tte_value = sensor_times[next_idx] - qt
                if tte_value > 0:
                    tte[i, 0] = np.log(tte_value)
                    mask_tte[i] = True

        targets = {
            "target_binary": binary,
            "target_count": count,
            "target_tte": tte,
            "target_reg": reg,
            "mask_binary": mask_binary.astype(np.bool_),
            "mask_count": mask_count.astype(np.bool_),
            "mask_tte": mask_tte.astype(np.bool_),
            "mask_reg": mask_reg.astype(np.bool_),
        }
        return targets


def casas_collate_fn(batch: List[Dict]):
    if len(batch) == 0:
        return {}

    def pad_sequence(tensors: List[torch.Tensor], pad_value=0.0):
        lengths = [t.size(0) for t in tensors]
        max_len = max(lengths)
        trailing_shape = tensors[0].shape[1:]
        dtype = tensors[0].dtype
        device = tensors[0].device
        output = torch.full((len(tensors), max_len, *trailing_shape), pad_value, dtype=dtype, device=device)
        mask = torch.ones((len(tensors), max_len), dtype=torch.bool, device=device)
        for i, tensor in enumerate(tensors):
            length = tensor.size(0)
            if length == 0:
                continue
            output[i, :length] = tensor
            mask[i, :length] = False
        return output, mask

    def pad_existing_mask(mask_tensors: List[torch.Tensor], max_len: int):
        output = torch.ones((len(mask_tensors), max_len), dtype=torch.bool, device=device)
        for i, tensor in enumerate(mask_tensors):
            length = tensor.size(0)
            if length == 0:
                continue
            output[i, :length] = tensor.to(device).bool()
        return output

    device = batch[0]["context_sensor"].device
    context_sensor, context_mask = pad_sequence([b["context_sensor"] for b in batch], pad_value=0)
    context_value, _ = pad_sequence([b["context_value"] for b in batch], pad_value=0.0)
    context_time, _ = pad_sequence([b["context_time"] for b in batch], pad_value=0.0)
    if all("context_slot_mask" in b for b in batch):
        context_mask = pad_existing_mask(
            [b["context_slot_mask"] for b in batch],
            context_sensor.size(1),
        )

    query_sensor, _ = pad_sequence([b["query_sensor"] for b in batch], pad_value=0)
    query_time, query_mask = pad_sequence([b["query_time"] for b in batch], pad_value=0.0)
    if all("query_slot_mask" in b for b in batch):
        query_mask = pad_existing_mask(
            [b["query_slot_mask"] for b in batch],
            query_sensor.size(1),
        )

    def pad_targets(key, mask_key, pad_value=0.0):
        tensors = [b[key] for b in batch]
        masks = [b[mask_key] for b in batch]
        lengths = [t.size(0) for t in tensors]
        max_len = max(lengths)
        trailing_shape = tensors[0].shape[1:]
        dtype = tensors[0].dtype
        output = torch.full((len(batch), max_len, *trailing_shape), pad_value, dtype=dtype, device=device)
        mask_out = torch.zeros((len(batch), max_len), dtype=torch.bool, device=device)
        for i, (tensor, mask_tensor) in enumerate(zip(tensors, masks)):
            length = tensor.size(0)
            if length == 0:
                continue
            output[i, :length] = tensor.to(device)
            mask_out[i, :length] = mask_tensor.to(device)
        return output, mask_out

    target_binary, mask_binary = pad_targets("target_binary", "mask_binary")
    target_count, mask_count = pad_targets("target_count", "mask_count")
    target_tte, mask_tte = pad_targets("target_tte", "mask_tte")
    target_reg, mask_reg = pad_targets("target_reg", "mask_reg")

    anchor_time = torch.stack([b["anchor_time"] for b in batch]).to(device)
    loss_mask = mask_binary | mask_count | mask_tte | mask_reg

    return {
        "anchor_time": anchor_time,
        "context_sensor": context_sensor.to(device),
        "context_value": context_value.to(device),
        "context_time": context_time.to(device),
        "context_mask": context_mask.to(device),
        "query_sensor": query_sensor.to(device),
        "query_time": query_time.to(device),
        "query_mask": query_mask.to(device),
        "target_binary": target_binary,
        "target_count": target_count,
        "target_tte": target_tte,
        "target_reg": target_reg,
        "mask_binary": mask_binary,
        "mask_count": mask_count,
        "mask_tte": mask_tte,
        "mask_reg": mask_reg,
        "loss_mask": loss_mask,
    }
