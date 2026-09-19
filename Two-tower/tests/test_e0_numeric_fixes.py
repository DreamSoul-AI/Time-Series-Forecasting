# pyright: reportMissingImports=false
"""E0 数值修复的回归测试。

E0.1: TimeMixer 归一化/多尺度下采样跳过 padding。
E0.2: 时间戳原点对齐真实日历（首事件所在周的周一 00:00）。
"""

import os
import pathlib

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))
TWO_TOWER_SRC_DIR = ROOT / "Two-tower" / "src"
if str(TWO_TOWER_SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(TWO_TOWER_SRC_DIR))

from casas.dataset import CasasDataset, QueryConfig
from casas.dual_tower_model import _load_src_timemixer_class
from model.timemixer import Normalize

TimeMixer = _load_src_timemixer_class()


# ---------------------------------------------------------------------------
# E0.1
# ---------------------------------------------------------------------------

def test_normalize_masked_stats_match_valid_slice():
    """masked 统计量必须等于只在有效位置上手工计算的统计量。"""
    torch.manual_seed(0)
    B, T, C, valid_len = 2, 32, 1, 20
    x = torch.randn(B, T, C)
    x[:, valid_len:, :] = 0.0  # 右侧 padding
    valid = torch.zeros(B, T, 1)
    valid[:, :valid_len, :] = 1.0

    layer = Normalize(C, affine=False)
    layer(x, "norm", valid_mask=valid)

    expected_mean = x[:, :valid_len, :].mean(dim=1, keepdim=True)
    expected_std = torch.sqrt(
        x[:, :valid_len, :].var(dim=1, keepdim=True, unbiased=False) + 1e-5
    )
    assert torch.allclose(layer.mean, expected_mean, atol=1e-6)
    assert torch.allclose(layer.std, expected_std, atol=1e-6)


def test_normalize_unmasked_backward_compatible():
    """不传 mask 时行为与旧实现一致（全序列统计）。"""
    torch.manual_seed(0)
    x = torch.randn(2, 16, 1)
    layer = Normalize(1, affine=False)
    out = layer(x, "norm")
    expected_mean = x.mean(dim=1, keepdim=True)
    assert torch.allclose(layer.mean, expected_mean, atol=1e-6)
    assert torch.allclose(out, (x - expected_mean) / layer.std, atol=1e-6)


def _run_timemixer(pad_value: float, seq_len: int = 32, valid_len: int = 20):
    torch.manual_seed(42)
    model = TimeMixer(
        data_shape=(seq_len, 1),
        hidden_size=8,
        target_size=1,
        seq_len=seq_len,
        pred_len=4,
    )
    model.eval()

    torch.manual_seed(7)
    values = torch.randn(1, seq_len, 1)
    values[:, valid_len:, :] = pad_value
    sensor_ids = torch.randint(1, 5, (1, seq_len))
    sensor_mask = torch.zeros(1, seq_len, dtype=torch.bool)
    sensor_mask[:, valid_len:] = True  # True = padding
    time_emb = torch.randn(1, seq_len, 8)
    time_emb[:, valid_len:, :] = 0.0

    with torch.no_grad():
        out = model({
            "data": values,
            "sensor_ids": sensor_ids,
            "sensor_mask": sensor_mask,
            "time_emb": time_emb,
            "time_mask": sensor_mask,
        })
    return out["context_hidden"][:, :valid_len, :]


def test_timemixer_padding_garbage_invariance():
    """mask 生效的充分条件：padding 位置填 0 还是填垃圾值，有效位置输出必须一致。"""
    hidden_zero = _run_timemixer(pad_value=0.0)
    hidden_garbage = _run_timemixer(pad_value=999.0)
    max_diff = (hidden_zero - hidden_garbage).abs().max().item()
    assert max_diff < 1e-5, f"padding 值泄漏进有效位置输出, max diff = {max_diff}"


def test_timemixer_stats_not_diluted_by_padding():
    """归一化统计量不再被 padding 稀释：均值应接近有效段均值而非被拉向 0。"""
    seq_len, valid_len = 32, 8  # 大量 padding, 稀释效应最明显
    torch.manual_seed(42)
    model = TimeMixer(
        data_shape=(seq_len, 1),
        hidden_size=8,
        target_size=1,
        seq_len=seq_len,
        pred_len=4,
    )
    model.eval()

    values = torch.full((1, seq_len, 1), 5.0)
    values[:, valid_len:, :] = 0.0
    sensor_mask = torch.zeros(1, seq_len, dtype=torch.bool)
    sensor_mask[:, valid_len:] = True

    with torch.no_grad():
        model({
            "data": values,
            "sensor_ids": torch.ones(1, seq_len, dtype=torch.long),
            "sensor_mask": sensor_mask,
            "time_emb": torch.zeros(1, seq_len, 8),
            "time_mask": sensor_mask,
        })

    # 有效段恒为 5.0：masked mean 应为 5.0；旧实现是 5*8/32 = 1.25。
    got_mean = model.normalize_layers[0].mean.item()
    assert abs(got_mean - 5.0) < 1e-5, f"统计量仍被 padding 稀释: mean={got_mean}"


# ---------------------------------------------------------------------------
# E0.2
# ---------------------------------------------------------------------------

class _TimestampsOnly:
    """直接调用 _prepare_events 的轻量包装（绕开锚点构建，只测时间戳转换）。"""

    def __init__(self, ts_strings):
        df = pd.DataFrame({
            "ts": ts_strings,
            "d_name": ["LS001"] * len(ts_strings),
            "d_value": np.arange(len(ts_strings), dtype=np.float32),
        })
        ds = CasasDataset.__new__(CasasDataset)
        ds.cfg = QueryConfig()
        ds.value_mean = 0.0
        ds.value_std = 1.0
        ds.value_stats_by_sensor = {}
        self.timestamps = ds._prepare_events(df, None)[0]


def _make_dataset(ts_strings):
    return _TimestampsOnly(ts_strings)


def test_calendar_hour_phase_alignment():
    """remainder(t, 86400) 必须等于事件的真实本地时刻。"""
    # 2012-07-25 是周三
    ds = _make_dataset([
        "2012-07-25 00:00:00",
        "2012-07-25 06:30:00",
        "2012-07-25 15:45:10",
        "2012-07-26 23:59:59",
    ])
    expected_secs_of_day = [0.0, 6 * 3600 + 1800, 15 * 3600 + 45 * 60 + 10, 23 * 3600 + 59 * 60 + 59]
    got = np.remainder(ds.timestamps, 86400.0)
    assert np.allclose(got, expected_secs_of_day), f"{got} != {expected_secs_of_day}"


def test_calendar_weekday_phase_alignment():
    """remainder(t, 604800) // 86400 必须等于真实星期几（周一=0）。"""
    ds = _make_dataset([
        "2012-07-23 12:00:00",  # 周一
        "2012-07-25 12:00:00",  # 周三
        "2012-07-29 12:00:00",  # 周日
        "2012-08-06 12:00:00",  # 下下周一
    ])
    got_weekdays = (np.remainder(ds.timestamps, 604800.0) // 86400.0).astype(int)
    assert got_weekdays.tolist() == [0, 2, 6, 0], got_weekdays.tolist()


def test_calendar_phase_consistent_across_splits():
    """不同 split（不同起始日期）对同一钟点必须给出相同相位。"""
    ds_a = _make_dataset(["2012-07-23 08:00:00", "2012-07-23 20:00:00"])   # 从周一开始
    ds_b = _make_dataset(["2013-03-15 08:00:00", "2013-03-15 20:00:00"])   # 从周五开始
    phase_a = np.remainder(ds_a.timestamps, 86400.0)
    phase_b = np.remainder(ds_b.timestamps, 86400.0)
    assert np.allclose(phase_a, phase_b), f"{phase_a} != {phase_b}"


def test_relative_time_unaffected_by_origin_shift():
    """原点平移不得改变事件间相对时间。"""
    ds = _make_dataset([
        "2012-07-25 10:00:00",
        "2012-07-25 10:05:00",
        "2012-07-25 11:00:00",
    ])
    diffs = np.diff(ds.timestamps)
    assert np.allclose(diffs, [300.0, 3300.0]), diffs.tolist()
