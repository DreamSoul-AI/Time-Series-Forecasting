"""CASAS 数据模块：支持事件流任务与单 device 预测任务。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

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
        if "target_change" in output:
            output["target_change"] = F.pad(output["target_change"], (0, 0, 0, pad_len), value=0.0)
            output["mask_change"] = F.pad(output["mask_change"], (0, pad_len), value=False)
        # context 归一化的逐 query 统计：padding 位补 (0, 1, False)。
        if "query_norm_mean" in output:
            output["query_norm_mean"] = F.pad(output["query_norm_mean"], (0, pad_len), value=0.0)
            output["query_norm_std"] = F.pad(output["query_norm_std"], (0, pad_len), value=1.0)
            output["query_norm_fallback"] = F.pad(output["query_norm_fallback"], (0, pad_len), value=False)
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
    num_workers: int = 0
    pin_memory: bool = True
    drop_last: bool = False
    dataset_mode: str = "event_query"
    dataset_kwargs: Dict = field(default_factory=dict)
    normalize_values: bool = False
    # global：源 train 全局 (mean,std)；per_device：源 train 逐设备；
    # context（2026-09-24 严格协议）：每个样本内逐设备用 6h 窗口自身读数归一化，
    #   窗口里没有该设备时退回 global；反归一化用 batch 里的 query_norm_mean/std。
    value_normalization: str = "global"  # global | per_device | context
    context_norm_min_events: int = 2
    context_norm_std_floor_ratio: float = 1.0
    # event_query 模式下将 context pad 到固定的 query_cfg.context_max_len
    pad_context_to_max: bool = False
    # 可选：词表与逐设备归一化统计改从该 CSV 推导（例如含全部房屋的合并 train），
    # 训练样本仍只来自 train_csv。用于 held-out 房屋零样本：其设备不在 train_csv 里。
    vocab_stats_csv: Optional[str | List[str]] = None
    # Explicit train-period calibration references, separate from the metadata vocab.
    # Only per_device mode supports this. References never become training examples.
    normalization_stats_csv: Optional[str | List[str]] = None
    # strict_source_stats 模式下的独立设备元数据词表（不从任何 split 的读数推导）。
    sensor_vocab_names: Optional[List[str]] = None
    strict_source_stats: bool = False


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
            self._query_cfg_for_split(split),
            split=split,
            sensor_vocab=self.sensor_vocab,
            value_mean=self.value_mean,
            value_std=self.value_std,
            value_stats_by_sensor=self.value_stats_by_sensor,
            context_normalization=self.uses_context_normalization,
            context_norm_min_events=int(self.cfg.context_norm_min_events),
            context_norm_std_floor_ratio=float(self.cfg.context_norm_std_floor_ratio),
        )

    @property
    def uses_context_normalization(self) -> bool:
        return (
            bool(self.cfg.normalize_values)
            and str(self.cfg.value_normalization).lower() == "context"
            and self.cfg.dataset_mode == "event_query"
        )

    def _query_cfg_for_split(self, split: str) -> QueryConfig:
        """按 split 覆盖 query_sensors；未配置时原样返回，不影响历史实验。"""
        cfg = self.query_cfg
        by_split = getattr(cfg, "query_sensors_by_split", None) or {}
        if not by_split:
            return cfg
        aliases = {"eval": "val", "validation": "val"}
        key = aliases.get(split, split)
        if key not in by_split:
            return cfg
        sensors = by_split[key]
        return replace(cfg, query_sensors=None if sensors is None else list(sensors))

    def _validate_strict_source_config(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> List[str]:
        """Validate strict source-only statistics and the independent metadata vocab."""
        if self.cfg.vocab_stats_csv is not None:
            raise ValueError(
                "strict_source_stats=True forbids vocab_stats_csv; "
                "statistics must come from train_csv only."
            )
        if self.cfg.normalization_stats_csv is not None:
            raise ValueError(
                "strict_source_stats=True forbids normalization_stats_csv; "
                "target-history calibration must use a separately named protocol."
            )
        if str(self.cfg.value_normalization).lower() not in {"global", "context"}:
            raise ValueError(
                "strict_source_stats=True requires value_normalization='global' or 'context'."
            )

        return self._validate_metadata_vocab(train_df, val_df, test_df)

    def _validate_metadata_vocab(self, train_df, val_df, test_df) -> List[str]:
        """Validate device identities without deriving the vocabulary from readings."""
        raw_names = self.cfg.sensor_vocab_names
        if not isinstance(raw_names, (list, tuple)) or not raw_names:
            raise ValueError(
                "Explicit metadata vocabulary requires a non-empty sensor_vocab_names list."
            )
        names = []
        for name in raw_names:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("sensor_vocab_names cannot contain empty device names.")
            names.append(name)
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"sensor_vocab_names contains duplicate names: {duplicates}")

        sensor_key = self._resolve_sensor_key()
        metadata_names = set(names)
        missing_by_split = {}
        for split, frame in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            if sensor_key not in frame.columns:
                raise KeyError(f"CSV 缺少必要列: {sensor_key}")
            missing = sorted(set(frame[sensor_key].astype(str)) - metadata_names)
            if missing:
                missing_by_split[split] = missing
        if missing_by_split:
            raise ValueError(
                "Every train/val/test device must be present in sensor_vocab_names; "
                f"missing mappings: {missing_by_split}"
            )
        return names

    def _csv_paths(self, filenames) -> List[str]:
        names = [filenames] if isinstance(filenames, str) else filenames
        if not isinstance(names, list) or not names or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ValueError("CSV references must be a non-empty filename or list of filenames")
        return [os.path.realpath(os.path.join(self.cfg.data_dir, name)) for name in names]

    def _validate_explicit_normalization_config(self):
        if self.cfg.strict_source_stats:
            raise ValueError("strict_source_stats=True forbids normalization_stats_csv")
        if self.cfg.vocab_stats_csv is not None:
            raise ValueError("normalization_stats_csv cannot be combined with vocab_stats_csv")
        if not self.cfg.normalize_values or self.cfg.value_normalization.lower() != "per_device":
            raise ValueError("normalization_stats_csv requires normalize_values=True and per_device mode")
        if self.cfg.dataset_mode != "event_query":
            raise ValueError("Explicit train-period calibration currently requires event_query mode")
        references = self._csv_paths(self.cfg.normalization_stats_csv)
        if len(references) != len(set(references)):
            raise ValueError("normalization_stats_csv contains duplicate reference files")
        evaluation = set(self._csv_paths(self.cfg.val_csv) + self._csv_paths(self.cfg.test_csv))
        if set(references) & evaluation:
            raise ValueError("normalization_stats_csv must not reference val/test files")
        if not set(self._csv_paths(self.cfg.train_csv)).issubset(references):
            raise ValueError("normalization_stats_csv must include all source train_csv files")

    def _validate_explicit_stats(self, stats_df, train_df, val_df, test_df):
        """Never silently fall back to pooled statistics for a real device in this protocol."""
        key = self._resolve_sensor_key()
        values = pd.to_numeric(stats_df[self._resolve_value_key()], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise ValueError("normalization_stats_csv contains missing or non-finite readings")
        available = set(stats_df[key].astype(str))
        missing = {
            split: sorted(set(frame[key].astype(str)) - available)
            for split, frame in (("train", train_df), ("val", val_df), ("test", test_df))
        }
        missing = {split: names for split, names in missing.items() if names}
        if missing:
            raise ValueError(f"Missing per-device training statistics: {missing}")

    def _build_sensor_vocab(self, df: pd.DataFrame) -> Dict[str, int]:
        """Build a shared sensor vocab (matches SingleDeviceForecastDataset._prepare_events)."""
        sensor_key = self._resolve_sensor_key()
        names = df[sensor_key].astype(str)
        unique_sensors = sorted(names.unique())
        return {name: idx for idx, name in enumerate(unique_sensors)}

    def _build_sensor_vocab_from_names(self, names: List[str]) -> Dict[str, int]:
        """Build the legacy 0-based vocab from explicit metadata names only."""
        sensor_key = self._resolve_sensor_key()
        return self._build_sensor_vocab(pd.DataFrame({sensor_key: list(names)}))

    def setup(self):
        train_df = self._load_csv(self.cfg.train_csv)
        strict_names = None
        explicit_stats = self.cfg.normalization_stats_csv is not None
        if explicit_stats:
            self._validate_explicit_normalization_config()
        if self.cfg.strict_source_stats or explicit_stats:
            # Load eval splits only to validate their device names. Their values are
            # never passed to either statistics computation below.
            val_df = self._load_csv(self.cfg.val_csv)
            test_df = self._load_csv(self.cfg.test_csv)
            validator = (
                self._validate_strict_source_config
                if self.cfg.strict_source_stats else self._validate_metadata_vocab
            )
            strict_names = validator(train_df, val_df, test_df)

        # 默认沿用历史行为；strict 模式固定只使用本 run 的 train_csv。
        stats_df = train_df
        if explicit_stats:
            stats_df = self._load_csv(self.cfg.normalization_stats_csv)
            self._validate_explicit_stats(stats_df, train_df, val_df, test_df)
        elif not self.cfg.strict_source_stats and self.cfg.vocab_stats_csv:
            stats_df = self._load_csv(self.cfg.vocab_stats_csv)
        if self.cfg.normalize_values:
            mode = str(self.cfg.value_normalization).lower()
            if mode not in {"global", "per_device", "context"}:
                raise ValueError(f"unsupported value_normalization={mode!r}")
            if mode == "context" and self.cfg.dataset_mode != "event_query":
                raise ValueError("value_normalization='context' 仅支持 event_query 模式")
            if mode == "per_device":
                self.value_stats_by_sensor = self._compute_value_stats_by_sensor(stats_df)
                if self.cfg.dataset_mode == "single_device_forecast":
                    fallback_target = self._resolve_target_sensors()[0]
                    self.value_mean, self.value_std = self.value_stats_by_sensor.get(
                        fallback_target,
                        self._compute_value_stats(stats_df),
                    )
                else:
                    # event_query 模式没有单一目标设备，缺失统计时退回全局统计。
                    # Calibration readings must not change source training fallback statistics.
                    self.value_mean, self.value_std = self._compute_value_stats(
                        train_df if explicit_stats else stats_df
                    )
            else:
                # global 与 context 都只需要源 train 的全局统计（context 模式拿它做回退）。
                self.value_mean, self.value_std = self._compute_value_stats(stats_df)
                self.value_stats_by_sensor = {}

        # Build a shared vocab before constructing datasets so that all splits and
        # multi-target sub-datasets use identical sensor indices.
        if self.cfg.strict_source_stats or explicit_stats:
            self.sensor_vocab = self._build_sensor_vocab_from_names(strict_names)
        elif self.cfg.dataset_mode == "single_device_forecast":
            self.sensor_vocab = self._build_sensor_vocab(train_df)
        elif self.cfg.vocab_stats_csv:
            # held-out 房屋的设备不在 train_csv 中，词表必须来自覆盖全部房屋的 CSV。
            self.sensor_vocab = self._build_sensor_vocab(stats_df)

        self.train_dataset = self._build_dataset(train_df, split="train")
        if self.sensor_vocab is None:
            self.sensor_vocab = self.train_dataset.sensor_vocab

        if not (self.cfg.strict_source_stats or explicit_stats):
            val_df = self._load_csv(self.cfg.val_csv)
        self.val_dataset = self._build_dataset(val_df, split="eval")

        if not (self.cfg.strict_source_stats or explicit_stats):
            test_df = self._load_csv(self.cfg.test_csv)
        self.test_dataset = self._build_dataset(test_df, split="test")

    def inverse_transform_values(self, values, device_ids=None, norm_mean=None, norm_std=None):
        arr = np.asarray(values, dtype=np.float32)
        if norm_mean is not None and norm_std is not None:
            # context 归一化：逐点用样本内 (mean, std) 还原。
            means = np.asarray(norm_mean, dtype=np.float32).reshape(-1)
            stds = np.asarray(norm_std, dtype=np.float32).reshape(-1)
            if means.shape[0] != arr.shape[0] or stds.shape[0] != arr.shape[0]:
                raise ValueError("norm_mean/norm_std 长度必须与 values 一致")
            return arr * stds + means
        if self.uses_context_normalization:
            raise RuntimeError(
                "value_normalization='context' 需要逐点 norm_mean/norm_std 才能反归一化"
            )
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
