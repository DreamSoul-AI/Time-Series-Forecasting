"""value_normalization='context'：6h 窗口内逐设备实例归一化（2026-09-24 严格协议）。

覆盖：
1. 目标用 query 设备在 context 里的 (mean, std) 归一化，反归一化能逐位还原原始读数；
2. 窗口里没有该设备 → 退回全局源统计，且 query_norm_fallback 标 True；
3. 窗口内恒定读数 → std 取下限 floor_ratio * global_std，不会除零/爆炸；
4. context 值同样按各自设备的窗口统计归一化；
5. global 模式与 context 关闭时行为逐位不变（回归保护）；
6. collate 能对齐 query_norm_* 的 padding。
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casas.dataset import CasasDataset, QueryConfig, casas_collate_fn  # noqa: E402


def _events():
    # 设备 A：亮度基线 100、波动 ±10；设备 B：基线 2、恒定；设备 C 只在未来出现。
    rows = []
    t0 = pd.Timestamp("2013-01-07 00:00:00")
    for k in range(6):
        rows.append((t0 + pd.Timedelta(minutes=10 * k), "A", 100.0 + (10.0 if k % 2 else -10.0)))
        rows.append((t0 + pd.Timedelta(minutes=10 * k + 5), "B", 2.0))
    anchor = t0 + pd.Timedelta(minutes=60)
    rows.append((anchor, "A", 100.0))  # 锚点事件
    rows.append((anchor + pd.Timedelta(minutes=5), "A", 130.0))
    rows.append((anchor + pd.Timedelta(minutes=6), "B", 5.0))
    rows.append((anchor + pd.Timedelta(minutes=7), "C", 50.0))
    # 尾部事件只用来把事件流延长到锚点 +30 分钟之后（锚点合法性要求），不进入 query。
    rows.append((anchor + pd.Timedelta(minutes=40), "A", 100.0))
    rows.append((anchor + pd.Timedelta(minutes=41), "B", 2.0))
    df = pd.DataFrame(rows, columns=["ts", "d_name", "d_value"])
    df["ts"] = df["ts"].dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    return df


def _cfg():
    return QueryConfig(
        history_window_sec=3600,
        context_max_len=64,
        query_max_len=8,
        query_mode="first",
        query_span_sec=1800,
        count_delta=300,
        min_queries=1,
    )


VOCAB = {"A": 0, "B": 1, "C": 2}
G_MEAN, G_STD = 40.0, 20.0


def _dataset(context_normalization: bool, floor_ratio: float = 0.1):
    return CasasDataset(
        _events(),
        _cfg(),
        split="eval",
        sensor_vocab=VOCAB,
        value_mean=G_MEAN,
        value_std=G_STD,
        context_normalization=context_normalization,
        context_norm_min_events=2,
        context_norm_std_floor_ratio=floor_ratio,
    )


def _sample_at_anchor(ds, anchor_minutes=60):
    for i, anchor_idx in enumerate(ds.anchor_indices):
        t = ds.timestamps[anchor_idx] - ds.timestamps[0]
        if abs(t - anchor_minutes * 60) < 1e-6:
            return ds[i]
    raise AssertionError("anchor not found")


def test_context_targets_and_inverse_recover_raw():
    ds = _dataset(True)
    s = _sample_at_anchor(ds)
    q_sensor = s["query_sensor"].numpy()
    reg = s["target_reg"].numpy()[:, 0]
    mean = s["query_norm_mean"].numpy()
    std = s["query_norm_std"].numpy()
    fb = s["query_norm_fallback"].numpy()

    # A 在窗口内：6 条 ±10 + 锚点前……锚点事件本身不在 context（context 到 anchor_idx 为止）。
    a = np.flatnonzero(q_sensor == VOCAB["A"])[0]
    assert not fb[a]
    assert mean[a] == pytest.approx(100.0)
    assert std[a] == pytest.approx(10.0)
    assert reg[a] == pytest.approx((130.0 - 100.0) / 10.0)

    # B 恒定 2.0：std 取下限 0.1 * 20 = 2.0
    b = np.flatnonzero(q_sensor == VOCAB["B"])[0]
    assert not fb[b]
    assert mean[b] == pytest.approx(2.0)
    assert std[b] == pytest.approx(0.1 * G_STD)
    assert reg[b] == pytest.approx((5.0 - 2.0) / (0.1 * G_STD))

    # C 未出现在窗口：回退全局
    c = np.flatnonzero(q_sensor == VOCAB["C"])[0]
    assert fb[c]
    assert mean[c] == pytest.approx(G_MEAN)
    assert std[c] == pytest.approx(G_STD)
    assert reg[c] == pytest.approx((50.0 - G_MEAN) / G_STD)

    # 反归一化逐位还原
    raw = reg * std + mean
    assert raw[a] == pytest.approx(130.0)
    assert raw[b] == pytest.approx(5.0)
    assert raw[c] == pytest.approx(50.0)


def test_context_values_normalized_per_device():
    ds = _dataset(True)
    s = _sample_at_anchor(ds)
    ctx_sensor = s["context_sensor"].numpy()
    ctx_val = s["context_value"].numpy()[:, 0]
    a_vals = ctx_val[ctx_sensor == VOCAB["A"]]
    b_vals = ctx_val[ctx_sensor == VOCAB["B"]]
    assert np.allclose(np.abs(a_vals), 1.0)  # ±10 / 10
    assert np.allclose(b_vals, 0.0)  # 恒定 → (2-2)/floor = 0
    assert np.isfinite(ctx_val).all()


def test_global_mode_unchanged_when_context_disabled():
    ds = _dataset(False)
    s = _sample_at_anchor(ds)
    assert "query_norm_mean" not in s
    reg = s["target_reg"].numpy()[:, 0]
    q_sensor = s["query_sensor"].numpy()
    a = np.flatnonzero(q_sensor == VOCAB["A"])[0]
    assert reg[a] == pytest.approx((130.0 - G_MEAN) / G_STD)
    ctx_val = s["context_value"].numpy()[:, 0]
    ctx_sensor = s["context_sensor"].numpy()
    a_vals = ctx_val[ctx_sensor == VOCAB["A"]]
    assert np.allclose(np.sort(np.unique(np.round(a_vals, 6))), np.sort([(90 - G_MEAN) / G_STD, (110 - G_MEAN) / G_STD]))


def test_collate_pads_norm_fields():
    ds = _dataset(True)
    samples = [ds[i] for i in range(min(3, len(ds)))]
    batch = casas_collate_fn(samples)
    assert batch["query_norm_mean"].shape == batch["query_sensor"].shape
    assert batch["query_norm_std"].shape == batch["query_sensor"].shape
    assert batch["query_norm_fallback"].dtype == torch.bool
    # padding 位 std 应为 1、mean 为 0
    pad = batch["query_mask"]
    if pad.any():
        assert torch.all(batch["query_norm_std"][pad] == 1.0)
        assert torch.all(batch["query_norm_mean"][pad] == 0.0)


def test_context_and_per_device_stats_conflict():
    with pytest.raises(ValueError):
        CasasDataset(
            _events(),
            _cfg(),
            split="eval",
            sensor_vocab=VOCAB,
            value_mean=G_MEAN,
            value_std=G_STD,
            value_stats_by_sensor={"A": (1.0, 1.0)},
            context_normalization=True,
        )
