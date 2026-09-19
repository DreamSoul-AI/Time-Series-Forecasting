"""CASAS 数据模块：支持事件流任务与单 device 预测任务。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from torch.utils.data import ConcatDataset, DataLoader

import torch.nn.functional as F

from .dataset import CasasDataset, QueryConfig, casas_collate_fn
from .single_device_dataset import (
    SingleDeviceForecastConfig,
    SingleDeviceForecastDataset,
    build_single_device_collate_fn,
)


def build_event_query_collate_fn(base_collate_fn, context_max_len: int, query_max_len: int):
    """event_query 模式下将 context 与 query 都 pad 到固定长度。

    timemixer backbone 需要固定 context 长度；query_temporal_weights_only decoder
    需要固定 query 长度（= timemixer_pred_len），不足部分用 query_mask/各 target mask 屏蔽。

    Context 使用左 padding，使最近的历史 event 固定对齐到序列末端；
    query/target 保持右 padding，保留“第 k 个未来 event”的 slot 语义。
    """
    pad_context = build_single_device_collate_fn(
        base_collate_fn,
        context_max_len,
        padding_side="left",
    )

    def collate(batch):
        output = pad_context(batch)
        current_len = output["query_time"].size(1)
        if current_len > query_max_len:
            raise ValueError(
                f"批次中的 query 长度 {current_len} 超过了设定上限 {query_max_len}。"
            )
        pad_len = query_max_len - current_len
        if pad_len == 0:
            return output

        output["query_sensor"] = F.pad(output["query_sensor"], (0, pad_len), value=0)
        output["query_time"] = F.pad(output["query_time"], (0, pad_len), value=0.0)
        output["query_mask"] = F.pad(output["query_mask"], (0, pad_len), value=True)
        for key in ("target_binary", "target_count", "target_tte", "target_reg"):
            output[key] = F.pad(output[key], (0, 0, 0, pad_len), value=0.0)
        for key in ("mask_binary", "mask_count", "mask_tte", "mask_reg", "loss_mask"):
            if key in output:
                output[key] = F.pad(output[key], (0, pad_len), value=False)
        return output

    return collate


@dataclass
class CasasDataConfig:
    data_dir: str
    batch_size: int
    # 支持单个文件或文件列表
    train_csv: str | List[str] = "data.csv"
    val_csv: str | List[str] = "data.csv"
    test_csv: str | List[str] = "data.csv"
    # 多 house joint training: 每个 house 单独构造 CasasDataset，再 concat 训练。
    # 这样不会把不同 house 的 context/query 混进同一个 sample。
    joint_house_mode: str = "none"  # none | concat
    house_csvs: Optional[List[Dict[str, Any]]] = None
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = False
    dataset_mode: str = "event_query"
    dataset_kwargs: Dict = field(default_factory=dict)
    normalize_values: bool = False
    value_normalization: str = "global"  # global | per_device
    # event_query 模式下将 context pad 到固定的 query_cfg.context_max_len
    pad_context_to_max: bool = False


class CasasDataModule:
    def __init__(self, cfg: CasasDataConfig, query_cfg: Optional[QueryConfig]):
        self.cfg = cfg
        self.query_cfg = query_cfg
        self.sensor_vocab: Optional[Dict[str, int]] = None
        self.value_mean: float = 0.0
        self.value_std: float = 1.0
        self.value_stats_by_sensor: Dict[str, tuple[float, float]] = {}

        self.train_dataset: Optional[CasasDataset] = None
        self.val_dataset: Optional[CasasDataset] = None
        self.test_dataset: Optional[CasasDataset] = None

    def _resolve_value_key(self) -> str:
        if self.cfg.dataset_mode == "single_device_forecast":
            return str(self.cfg.dataset_kwargs.get("value_key", "d_value"))
        if self.query_cfg is not None:
            return self.query_cfg.value_key
        return "d_value"

    def _resolve_sensor_key(self) -> str:
        if self.cfg.dataset_mode == "single_device_forecast":
            return str(self.cfg.dataset_kwargs.get("sensor_key", "d_name"))
        if self.query_cfg is not None:
            return self.query_cfg.sensor_key
        return "d_name"

    def _compute_value_stats(self, df: pd.DataFrame) -> tuple[float, float]:
        value_key = self._resolve_value_key()
        if value_key not in df.columns:
            return 0.0, 1.0

        values = pd.to_numeric(df[value_key], errors="coerce").fillna(0.0).to_numpy(np.float32)
        if values.size == 0:
            return 0.0, 1.0

        mean = float(values.mean())
        std = float(values.std())
        if not np.isfinite(std) or std < 1e-8:
            std = 1.0
        return mean, std

    def _compute_value_stats_by_sensor(self, df: pd.DataFrame) -> Dict[str, tuple[float, float]]:
        value_key = self._resolve_value_key()
        sensor_key = self._resolve_sensor_key()
        if value_key not in df.columns or sensor_key not in df.columns:
            return {}

        stats: Dict[str, tuple[float, float]] = {}
        clean_df = df[[sensor_key, value_key]].copy()
        clean_df[value_key] = pd.to_numeric(clean_df[value_key], errors="coerce").fillna(0.0)
        for sensor_name, group in clean_df.groupby(sensor_key):
            values = group[value_key].to_numpy(np.float32)
            if values.size == 0:
                continue
            mean = float(values.mean())
            std = float(values.std())
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            stats[str(sensor_name)] = (mean, std)
        return stats

    def _load_single_csv(self, filename: str) -> pd.DataFrame:
        """加载单个 CSV 文件。"""
        path = os.path.join(self.cfg.data_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"未找到数据文件: {path}")
        df = pd.read_csv(path)
        if self.cfg.dataset_mode == "single_device_forecast":
            required_cols = {"ts", "d_name", "d_value"}
        else:
            if self.query_cfg is None:
                raise RuntimeError("event_query 模式要求提供 QueryConfig。")
            required_cols = {self.query_cfg.timestamp_key, self.query_cfg.sensor_key}
        missing = required_cols - set(df.columns)
        if missing:
            raise KeyError(f"CSV 缺少必要列: {missing}")
        return df

    def _load_csv(self, csv_config) -> pd.DataFrame:
        """加载单个或多个 CSV 文件并合并。"""
        if isinstance(csv_config, str):
            # 单个文件
            return self._load_single_csv(csv_config)
        elif isinstance(csv_config, list):
            # 多个文件：合并
            dfs = []
            for filename in csv_config:
                df = self._load_single_csv(filename)
                dfs.append(df)
            if not dfs:
                raise ValueError("文件列表为空")
            # 合并所有数据
            combined = pd.concat(dfs, ignore_index=True)
            return combined
        else:
            raise TypeError(f"不支持的配置类型: {type(csv_config)}")

    @staticmethod
    def _with_house_prefix(sensor_names: pd.Series, house: str) -> pd.Series:
        prefix = f"{house}:"
        names = sensor_names.astype(str)
        return names.where(names.str.startswith(prefix), prefix + names)

    def _load_house_split(self, split: str) -> list[tuple[str, pd.DataFrame]]:
        """Load configured per-house CSVs and add house-prefixed sensor names."""
        specs = self.cfg.house_csvs or []
        if not specs:
            raise ValueError("joint_house_mode=concat requires dataset.house_csvs")

        parts: list[tuple[str, pd.DataFrame]] = []
        sensor_key = self._resolve_sensor_key()
        for spec in specs:
            house = str(spec["house"])
            prefix = str(spec["prefix"])
            filename = str(spec.get(f"{split}_csv", f"{prefix}_{split}.csv"))
            df = self._load_single_csv(filename)
            df = df.copy()
            df["house"] = house
            df[sensor_key] = self._with_house_prefix(df[sensor_key], house)
            parts.append((house, df))
        return parts

    def _query_config_for_house(self, df: pd.DataFrame) -> QueryConfig:
        """Narrow query/context sensors to those present in one house dataframe."""
        if self.query_cfg is None:
            raise RuntimeError("event_query 模式要求提供 QueryConfig。")

        sensor_key = self.query_cfg.sensor_key
        present = set(df[sensor_key].astype(str).unique())

        def narrow(names):
            if names:
                return [str(name) for name in names if str(name) in present]
            return sorted(present)

        anchor_names = (
            narrow(self.query_cfg.anchor_context_sensors)
            if self.query_cfg.anchor_context_sensors is not None
            else None
        )
        return replace(
            self.query_cfg,
            context_sensors=narrow(self.query_cfg.context_sensors),
            query_sensors=narrow(self.query_cfg.query_sensors),
            anchor_context_sensors=anchor_names,
            # Each sub-dataset contains exactly one house, so group filtering is unnecessary.
            group_key=None,
        )

    def _build_joint_house_dataset(self, parts: list[tuple[str, pd.DataFrame]], split: str):
        sub_datasets = []
        for _, df in parts:
            sub_datasets.append(
                CasasDataset(
                    df,
                    self._query_config_for_house(df),
                    split=split,
                    sensor_vocab=self.sensor_vocab,
                    value_mean=self.value_mean,
                    value_std=self.value_std,
                    value_stats_by_sensor=self.value_stats_by_sensor,
                )
            )
        if len(sub_datasets) == 1:
            return sub_datasets[0]
        concat = ConcatDataset(sub_datasets)
        concat.sensor_vocab = self.sensor_vocab or sub_datasets[0].sensor_vocab
        concat.house_datasets = sub_datasets
        return concat

    def _resolve_target_sensors(self) -> List[str]:
        """Return the list of target sensors. Multi-target if `target_sensors` is set."""
        kw = self.cfg.dataset_kwargs
        target_sensors = kw.get("target_sensors")
        if target_sensors:
            return [str(s) for s in target_sensors]
        return [str(kw.get("target_sensor", "LS019"))]

    def _make_sd_config(self, target_sensor: str, aux_sensor_names: tuple) -> SingleDeviceForecastConfig:
        kw = self.cfg.dataset_kwargs
        return SingleDeviceForecastConfig(
            target_sensor=target_sensor,
            hist_events=int(kw.get("hist_events", 32)),
            pred_events=int(kw.get("pred_events", 4)),
            context_max_len=int(kw.get("context_max_len", 864)),
            include_aux_context=bool(kw.get("include_aux_context", True)),
            aux_sensor_names=tuple(aux_sensor_names),
            aux_max_events=int(kw.get("aux_max_events", -1)),
            aux_sampling=str(kw.get("aux_sampling", "recent")),
            aux_random_seed=int(kw.get("aux_random_seed", 0)),
            aux_placement=str(kw.get("aux_placement", "chronological")),
            mask_aux_context=bool(kw.get("mask_aux_context", False)),
            context_sampling_mode=str(kw.get("context_sampling_mode", "target_aux_window")),
            kl_filter_mode=str(kw.get("kl_filter_mode", "none")),
            kl_threshold=float(kw.get("kl_threshold", 0.0)),
            kl_future_k=int(kw.get("kl_future_k", 4)),
        )

    def _build_dataset(self, df: pd.DataFrame, split: str):
        if self.cfg.dataset_mode == "single_device_forecast":
            kw = self.cfg.dataset_kwargs
            target_sensors = kw.get("target_sensors")

            if target_sensors:
                # Multi-target: build one dataset per target sensor and concatenate.
                # Each target uses the same device pool as context, with the target
                # itself moved out of the aux list.
                target_sensors = [str(s) for s in target_sensors]
                base_aux = [str(s) for s in (kw.get("aux_sensor_names", ()) or ())]
                pool = list(dict.fromkeys([*target_sensors, *base_aux]))
                sub_datasets = []
                for tgt in target_sensors:
                    aux = tuple(s for s in pool if s != tgt)
                    sd_cfg = self._make_sd_config(tgt, aux)
                    sub_datasets.append(
                        SingleDeviceForecastDataset(
                            df,
                            sd_cfg,
                            split=split,
                            sensor_vocab=self.sensor_vocab,
                            value_mean=self.value_mean,
                            value_std=self.value_std,
                            value_stats_by_sensor=self.value_stats_by_sensor,
                        )
                    )
                if len(sub_datasets) == 1:
                    return sub_datasets[0]
                concat = ConcatDataset(sub_datasets)
                # Expose vocab for downstream compatibility (e.g. setup(), collate).
                concat.sensor_vocab = self.sensor_vocab or sub_datasets[0].sensor_vocab
                return concat

            sd_cfg = self._make_sd_config(
                str(kw.get("target_sensor", "LS019")),
                tuple(kw.get("aux_sensor_names", ()) or ()),
            )
            return SingleDeviceForecastDataset(
                df,
                sd_cfg,
                split=split,
                sensor_vocab=self.sensor_vocab,
                value_mean=self.value_mean,
                value_std=self.value_std,
                value_stats_by_sensor=self.value_stats_by_sensor,
            )

        if self.query_cfg is None:
            raise RuntimeError("event_query 模式要求提供 QueryConfig。")
        return CasasDataset(
            df,
            self.query_cfg,
            split=split,
            sensor_vocab=self.sensor_vocab,
            value_mean=self.value_mean,
            value_std=self.value_std,
            value_stats_by_sensor=self.value_stats_by_sensor,
        )

    def _build_sensor_vocab(self, df: pd.DataFrame) -> Dict[str, int]:
        """Build a shared sensor vocab (matches SingleDeviceForecastDataset._prepare_events)."""
        sensor_key = self._resolve_sensor_key()
        names = df[sensor_key].astype(str)
        unique_sensors = sorted(names.unique())
        return {name: idx for idx, name in enumerate(unique_sensors)}

    def setup(self):
        if str(self.cfg.joint_house_mode).lower() == "concat":
            train_parts = self._load_house_split("train")
            train_df = pd.concat([df for _, df in train_parts], ignore_index=True)
            if self.cfg.normalize_values:
                if str(self.cfg.value_normalization).lower() == "per_device":
                    self.value_stats_by_sensor = self._compute_value_stats_by_sensor(train_df)
                    self.value_mean, self.value_std = self._compute_value_stats(train_df)
                else:
                    self.value_mean, self.value_std = self._compute_value_stats(train_df)
                    self.value_stats_by_sensor = {}

            self.sensor_vocab = self._build_sensor_vocab(train_df)
            self.train_dataset = self._build_joint_house_dataset(train_parts, split="train")
            self.val_dataset = self._build_joint_house_dataset(
                self._load_house_split("val"),
                split="eval",
            )
            self.test_dataset = self._build_joint_house_dataset(
                self._load_house_split("test"),
                split="test",
            )
            return

        train_df = self._load_csv(self.cfg.train_csv)
        if self.cfg.normalize_values:
            if str(self.cfg.value_normalization).lower() == "per_device":
                self.value_stats_by_sensor = self._compute_value_stats_by_sensor(train_df)
                if self.cfg.dataset_mode == "single_device_forecast":
                    fallback_target = self._resolve_target_sensors()[0]
                    self.value_mean, self.value_std = self.value_stats_by_sensor.get(
                        fallback_target,
                        self._compute_value_stats(train_df),
                    )
                else:
                    # event_query 模式没有单一目标设备，缺失统计时退回全局统计。
                    self.value_mean, self.value_std = self._compute_value_stats(train_df)
            else:
                self.value_mean, self.value_std = self._compute_value_stats(train_df)
                self.value_stats_by_sensor = {}

        # Build a shared vocab from the train split BEFORE constructing datasets so that
        # multi-target sub-datasets all share identical sensor indices.
        if self.cfg.dataset_mode == "single_device_forecast":
            self.sensor_vocab = self._build_sensor_vocab(train_df)

        self.train_dataset = self._build_dataset(train_df, split="train")
        if self.sensor_vocab is None:
            self.sensor_vocab = self.train_dataset.sensor_vocab

        val_df = self._load_csv(self.cfg.val_csv)
        self.val_dataset = self._build_dataset(val_df, split="eval")

        test_df = self._load_csv(self.cfg.test_csv)
        self.test_dataset = self._build_dataset(test_df, split="test")

    def inverse_transform_values(self, values, device_ids=None):
        arr = np.asarray(values, dtype=np.float32)
        if self.value_stats_by_sensor:
            # Per-device denormalization: each point uses its own query device stats.
            if device_ids is not None:
                ids = np.asarray(device_ids).reshape(-1)
                if ids.shape[0] == arr.shape[0]:
                    id_to_name = {idx: name for name, idx in (self.sensor_vocab or {}).items()}
                    means = np.empty_like(arr, dtype=np.float32)
                    stds = np.empty_like(arr, dtype=np.float32)
                    for i, dev_id in enumerate(ids):
                        name = id_to_name.get(int(dev_id))
                        mean, std = self.value_stats_by_sensor.get(
                            name, (self.value_mean, self.value_std)
                        )
                        means[i] = mean
                        stds[i] = std
                    return arr * stds + means
            if self.cfg.dataset_mode == "single_device_forecast":
                # Fallback: single-target stats (backward compatible).
                target_sensor = self._resolve_target_sensors()[0]
                mean, std = self.value_stats_by_sensor.get(target_sensor, (self.value_mean, self.value_std))
                return arr * std + mean
        return arr * self.value_std + self.value_mean

    def _make_loader(self, dataset, shuffle: bool) -> DataLoader:
        collate_fn = casas_collate_fn
        if self.cfg.dataset_mode == "single_device_forecast":
            fixed_context_len = int(self.cfg.dataset_kwargs.get("context_max_len", 864))
            collate_fn = build_single_device_collate_fn(casas_collate_fn, fixed_context_len)
        elif self.cfg.pad_context_to_max and self.query_cfg is not None:
            # event_query 模式下 pad 到固定 context_max_len / query_max_len。
            collate_fn = build_event_query_collate_fn(
                casas_collate_fn,
                int(self.query_cfg.context_max_len),
                int(self.query_cfg.query_max_len),
            )

        return DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            num_workers=self.cfg.num_workers,
            pin_memory=self.cfg.pin_memory,
            drop_last=self.cfg.drop_last,
            collate_fn=collate_fn,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise RuntimeError("数据集尚未初始化，请先调用 setup()")
        return self._make_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise RuntimeError("数据集尚未初始化，请先调用 setup()")
        return self._make_loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise RuntimeError("数据集尚未初始化，请先调用 setup()")
        return self._make_loader(self.test_dataset, shuffle=False)

