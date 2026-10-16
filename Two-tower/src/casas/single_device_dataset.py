"""Single-device forecasting dataset built from event streams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _parse_datetime(values):
    try:
        return pd.to_datetime(values, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values)


@dataclass
class SingleDeviceForecastConfig:
    target_sensor: str = "LS019"
    hist_events: int = 32
    pred_events: int = 4
    context_max_len: int = 864
    include_aux_context: bool = True
    aux_sensor_names: tuple[str, ...] = ()
    aux_max_events: int = -1
    aux_sampling: str = "recent"  # recent | random
    aux_random_seed: int = 0
    aux_placement: str = "chronological"  # chronological | tail
    mask_aux_context: bool = False
    aux_zero_value: bool = False
    context_sampling_mode: str = "target_aux_window"  # target_aux_window | recent_mixed
    # KL-divergence sample filtering (used to train low/high-divergence regime models).
    kl_filter_mode: str = "none"  # none | low | high
    kl_threshold: float = 0.0
    kl_future_k: int = 4
    value_key: str = "d_value"
    sensor_key: str = "d_name"
    timestamp_key: str = "ts"


class SingleDeviceForecastDataset(Dataset):
    """Predict future events of a target device from target history and optional auxiliary events."""

    def __init__(
        self,
        events: Iterable,
        config: SingleDeviceForecastConfig,
        split: str = "train",
        sensor_vocab: Optional[Dict[str, int]] = None,
        value_mean: float = 0.0,
        value_std: float = 1.0,
        value_stats_by_sensor: Optional[Dict[str, tuple[float, float]]] = None,
    ):
        self.cfg = config
        self.split = split
        self.value_mean = float(value_mean)
        self.value_std = float(value_std) if abs(value_std) > 1e-8 else 1.0
        self.value_stats_by_sensor = value_stats_by_sensor or {}
        self.aux_sensor_set = set(config.aux_sensor_names)

        (
            self.timestamps,
            self.sensor_names,
            self.sensor_indices,
            self.raw_values,
            self.values,
            self.sensor_vocab,
        ) = self._prepare_events(events, sensor_vocab)

        self.target_sensor_idx = self.sensor_vocab.get(config.target_sensor)
        if self.target_sensor_idx is None:
            raise KeyError(f"目标传感器 {config.target_sensor} 不在 sensor_vocab 中。")

        self.target_rows = np.flatnonzero(self.sensor_names == config.target_sensor)
        required = config.hist_events + config.pred_events
        if self.target_rows.shape[0] < required:
            raise ValueError(
                f"{split} split 中传感器 {config.target_sensor} 仅有 {self.target_rows.shape[0]} 条事件，"
                f"不足以构造 hist={config.hist_events}, pred={config.pred_events} 的样本。"
            )

        if config.context_sampling_mode not in {"target_aux_window", "recent_mixed"}:
            raise ValueError(f"Unsupported context_sampling_mode: {config.context_sampling_mode}")
        if config.context_sampling_mode != "recent_mixed" and config.hist_events > config.context_max_len:
            raise ValueError(
                f"hist_events={config.hist_events} 不能大于 context_max_len={config.context_max_len}。"
            )
        if (
            config.context_sampling_mode != "recent_mixed"
            and config.aux_max_events >= 0
            and config.hist_events + config.aux_max_events > config.context_max_len
        ):
            raise ValueError(
                f"hist_events + aux_max_events = {config.hist_events + config.aux_max_events} "
                f"不能大于 context_max_len={config.context_max_len}。"
            )
        if config.aux_sampling not in {"recent", "random"}:
            raise ValueError(f"Unsupported aux_sampling: {config.aux_sampling}")
        if config.aux_placement not in {"chronological", "tail"}:
            raise ValueError(f"Unsupported aux_placement: {config.aux_placement}")
        if config.kl_filter_mode not in {"none", "low", "high"}:
            raise ValueError(f"Unsupported kl_filter_mode: {config.kl_filter_mode}")

        self.kept_indices = None
        if config.kl_filter_mode != "none":
            self.kept_indices = self._compute_kl_keep_mask()

    def _base_len(self) -> int:
        cfg = self.cfg
        return max(0, self.target_rows.shape[0] - cfg.hist_events - cfg.pred_events + 1)

    def _compute_kl_keep_mask(self) -> np.ndarray:
        """Keep samples whose context/predict device-distribution KL matches the regime.

        Mirrors the KL computed in analyze_multidevice_kl_eval: P over the most recent
        `context_max_len` mixed events, Q over the next `kl_future_k` events of any device
        in the pool (target + aux), with Laplace smoothing.
        """
        cfg = self.cfg
        allowed = set(self.aux_sensor_set) | {cfg.target_sensor}
        dev_list = sorted(allowed)
        dev_idx = {d: i for i, d in enumerate(dev_list)}
        m = len(dev_list)

        allowed_mask = np.array([nm in allowed for nm in self.sensor_names], dtype=bool)
        allowed_rows = np.flatnonzero(allowed_mask)
        allowed_ts = self.timestamps[allowed_rows]
        allowed_dev = np.array([dev_idx[self.sensor_names[r]] for r in allowed_rows], dtype=np.int64)

        n = cfg.context_max_len
        k = cfg.kl_future_k
        alpha = 0.5
        kept = []
        for i in range(self._base_len()):
            anchor_time = float(self.timestamps[self.target_rows[i + cfg.hist_events - 1]])
            r = int(np.searchsorted(allowed_ts, anchor_time, side="right"))
            ctx = allowed_dev[max(0, r - n) : r]
            fut = allowed_dev[r : r + k]
            if ctx.size == 0 or fut.size == 0:
                continue
            p = np.bincount(ctx, minlength=m).astype(np.float64) + alpha
            p /= p.sum()
            q = np.bincount(fut, minlength=m).astype(np.float64) + alpha
            q /= q.sum()
            kl = float(np.sum(q * np.log(q / p)))
            if cfg.kl_filter_mode == "low" and kl <= cfg.kl_threshold:
                kept.append(i)
            elif cfg.kl_filter_mode == "high" and kl > cfg.kl_threshold:
                kept.append(i)
        return np.array(kept, dtype=np.int64)

    def __len__(self):
        if self.kept_indices is not None:
            return int(self.kept_indices.shape[0])
        return self._base_len()

    def __getitem__(self, index):
        cfg = self.cfg
        if self.kept_indices is not None:
            index = int(self.kept_indices[index])
        hist_rows = self.target_rows[index : index + cfg.hist_events]
        future_rows = self.target_rows[index + cfg.hist_events : index + cfg.hist_events + cfg.pred_events]

        hist_start_time = self.timestamps[hist_rows[0]]
        anchor_time = self.timestamps[hist_rows[-1]]

        if cfg.context_sampling_mode == "recent_mixed":
            right = np.searchsorted(self.timestamps, anchor_time, side="right")
            allowed_sensor_set = set(self.aux_sensor_set)
            allowed_sensor_set.add(cfg.target_sensor)
            candidate_rows = np.array(
                [
                    row
                    for row in range(right)
                    if not allowed_sensor_set or self.sensor_names[row] in allowed_sensor_set
                ],
                dtype=np.int64,
            )
            context_rows = candidate_rows[-cfg.context_max_len:].astype(np.int64)
            aux_context_mask = (self.sensor_names[context_rows] != cfg.target_sensor).astype(np.bool_)
        elif cfg.include_aux_context:
            left = np.searchsorted(self.timestamps, hist_start_time, side="left")
            right = np.searchsorted(self.timestamps, anchor_time, side="right")
            interval_rows = np.arange(left, right, dtype=np.int64)

            hist_row_set = set(hist_rows.tolist())
            aux_rows = np.array(
                [
                    row
                    for row in interval_rows
                    if row not in hist_row_set
                    and self.sensor_names[row] != cfg.target_sensor
                    and (not self.aux_sensor_set or self.sensor_names[row] in self.aux_sensor_set)
                ],
                dtype=np.int64,
            )

            max_aux = max(0, cfg.context_max_len - cfg.hist_events)
            if cfg.aux_max_events >= 0:
                max_aux = min(max_aux, cfg.aux_max_events)
            if aux_rows.shape[0] > max_aux:
                if cfg.aux_sampling == "random":
                    rng = np.random.default_rng(int(cfg.aux_random_seed) + int(index))
                    aux_rows = np.sort(rng.choice(aux_rows, size=max_aux, replace=False))
                else:
                    # Keep the most recent auxiliary events closest to the prediction anchor.
                    aux_rows = aux_rows[-max_aux:]

            if cfg.aux_placement == "tail":
                context_rows = np.concatenate([hist_rows, aux_rows]).astype(np.int64)
                aux_context_mask = np.concatenate(
                    [
                        np.zeros((hist_rows.shape[0],), dtype=np.bool_),
                        np.ones((aux_rows.shape[0],), dtype=np.bool_),
                    ]
                )
            else:
                context_rows = np.concatenate([hist_rows, aux_rows]).astype(np.int64)
                aux_flags = np.concatenate(
                    [
                        np.zeros((hist_rows.shape[0],), dtype=np.bool_),
                        np.ones((aux_rows.shape[0],), dtype=np.bool_),
                    ]
                )
                order = np.argsort(context_rows, kind="mergesort")
                context_rows = context_rows[order]
                aux_context_mask = aux_flags[order]
        else:
            context_rows = hist_rows
            aux_context_mask = np.zeros((context_rows.shape[0],), dtype=np.bool_)

        query_rows = future_rows
        target_reg = self.values[query_rows]
        target_binary = (self.raw_values[query_rows] > 0).astype(np.float32)
        zeros = np.zeros((cfg.pred_events, 1), dtype=np.float32)
        false_mask = np.zeros((cfg.pred_events,), dtype=np.bool_)

        sample = {
            "anchor_time": torch.tensor(anchor_time, dtype=torch.float64),
            "context_sensor": torch.from_numpy(self.sensor_indices[context_rows].astype(np.int64)),
            "context_value": torch.from_numpy(self.values[context_rows].astype(np.float32)),
            "context_time": torch.from_numpy(self.timestamps[context_rows].astype(np.float64)),
            "context_mask": torch.from_numpy(aux_context_mask.copy()) if cfg.mask_aux_context else torch.zeros(
                (context_rows.shape[0],), dtype=torch.bool
            ),
            "context_aux_mask": torch.from_numpy(aux_context_mask.copy()),
            "query_sensor": torch.from_numpy(self.sensor_indices[query_rows].astype(np.int64)),
            "query_time": torch.from_numpy(self.timestamps[query_rows].astype(np.float64)),
            "target_binary": torch.from_numpy(target_binary.astype(np.float32)),
            "target_count": torch.from_numpy(zeros.copy()),
            "target_tte": torch.from_numpy(zeros.copy()),
            "target_reg": torch.from_numpy(target_reg.astype(np.float32)),
            "mask_binary": torch.from_numpy(false_mask.copy()),
            "mask_count": torch.from_numpy(false_mask.copy()),
            "mask_tte": torch.from_numpy(false_mask.copy()),
            "mask_reg": torch.from_numpy(np.ones((cfg.pred_events,), dtype=np.bool_)),
        }
        return sample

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
        required_cols = {cfg.timestamp_key, cfg.sensor_key, cfg.value_key}
        missing = required_cols - set(df.columns)
        if missing:
            raise KeyError(f"输入数据缺少必要列: {missing}")

        ts_dt = _parse_datetime(df[cfg.timestamp_key])
        base_ts = ts_dt.min()
        timestamps = (ts_dt - base_ts).dt.total_seconds().astype(np.float64)

        df = (
            df.assign(_ts=timestamps, _order=np.arange(len(df), dtype=np.int64))
            .sort_values(["_ts", "_order"], kind="mergesort")
            .reset_index(drop=True)
        )

        sensor_names = df[cfg.sensor_key].astype(str)
        if sensor_vocab is None:
            unique_sensors = sorted(sensor_names.unique())
            sensor_vocab = {name: idx for idx, name in enumerate(unique_sensors)}

        sensor_indices = sensor_names.map(sensor_vocab)
        if sensor_indices.isnull().any():
            missing_sensors = sorted(sensor_names[sensor_indices.isnull()].unique())
            raise KeyError(f"以下传感器在训练 vocab 中不存在: {missing_sensors}")

        values = df[cfg.value_key].to_numpy(np.float32)
        raw_values = np.nan_to_num(values, nan=0.0).reshape(-1, 1)
        if self.value_stats_by_sensor:
            means = np.array(
                [self.value_stats_by_sensor.get(name, (self.value_mean, self.value_std))[0] for name in sensor_names],
                dtype=np.float32,
            ).reshape(-1, 1)
            stds = np.array(
                [self.value_stats_by_sensor.get(name, (self.value_mean, self.value_std))[1] for name in sensor_names],
                dtype=np.float32,
            ).reshape(-1, 1)
            stds = np.where(np.abs(stds) > 1e-8, stds, 1.0)
            values = ((raw_values - means) / stds).astype(np.float32)
        else:
            values = ((raw_values - self.value_mean) / self.value_std).astype(np.float32)

        return (
            df["_ts"].to_numpy(np.float64),
            sensor_names.to_numpy(dtype=object),
            sensor_indices.to_numpy(np.int64),
            raw_values,
            values,
            sensor_vocab,
        )


def build_single_device_collate_fn(
    base_collate_fn,
    context_max_len: int,
    *,
    padding_side: str = "right",
):
    """Pad context tensors to a fixed maximum length.

    ``left`` keeps the most recent context event aligned with the final input
    slot. The default remains ``right`` for legacy single-device experiments;
    event-query callers opt into left padding explicitly.
    """

    padding_side = str(padding_side).strip().lower()
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")

    def collate(batch):
        output = base_collate_fn(batch)
        current_len = output["context_sensor"].size(1)
        if current_len > context_max_len:
            raise ValueError(
                f"批次中的 context 长度 {current_len} 超过了设定上限 {context_max_len}。"
            )

        if padding_side == "right":
            pad_len = context_max_len - current_len
            if pad_len == 0:
                return output

            output["context_sensor"] = F.pad(output["context_sensor"], (0, pad_len), value=0)
            output["context_value"] = F.pad(output["context_value"], (0, 0, 0, pad_len), value=0.0)
            output["context_time"] = F.pad(output["context_time"], (0, pad_len), value=0.0)
            output["context_mask"] = F.pad(output["context_mask"], (0, pad_len), value=True)
            if "context_aux_mask" in output:
                output["context_aux_mask"] = F.pad(
                    output["context_aux_mask"], (0, pad_len), value=False
                )
            return output

        # The base collate right-pads each row to the batch maximum. Repack
        # each original sample as one block so that batch-local padding cannot
        # remain between the real context and the new left padding.
        lengths = [int(sample["context_sensor"].size(0)) for sample in batch]
        fields_and_pad_values = {
            "context_sensor": 0,
            "context_value": 0.0,
            "context_time": 0.0,
            "context_mask": True,
            "context_aux_mask": False,
        }
        for key, pad_value in fields_and_pad_values.items():
            if key not in output:
                continue
            source = output[key]
            target_shape = list(source.shape)
            target_shape[1] = context_max_len
            padded = source.new_full(target_shape, pad_value)
            for row, length in enumerate(lengths):
                if length > 0:
                    padded[row, context_max_len - length :] = source[row, :length]
            output[key] = padded
        return output

    return collate
