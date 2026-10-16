"""E4 闸门检查：文本设备表征的区分度是否足够（不占 GPU，不训练）。

动机：15–18 个光照传感器的自然语言描述高度雷同（都是「某房间的光照传感器」），
若句向量彼此过近，text embedding 无法替代查找表，E4 直接不成立。
本脚本在开训前离线回答这个问题。

判据（注意：全局中位数是**错误**的统计量，它被跨房间对拉低，会掩盖问题）：
  - 关键指标是**同房间设备对**的相似度，以及去掉设备编号后的文本碰撞数
  - 同房间设备若渲染出完全相同的文本 → 致命，模型无法区分它们
  - 编号是唯一区分手段 → 不可跨屋迁移（新屋的 LS007 与旧屋的 LS007 无关）

用法：
  python src/e4_gate_text_separability.py --registry <device_registry.json>
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from collections import Counter

import numpy as np


def render_sections(row: dict, house_layout: str, area_roster: str) -> dict[str, str]:
    """复刻 build_semantic_device_embeddings.render_device_sections 的四段式。"""
    dev = row["raw_device_id"]
    func = row.get("function", "unknown")
    detail = row.get("function_detail", "unknown")
    room = (row.get("room") or {}).get("canonical", "unknown")
    return {
        "device_identity": f"Device name: {dev}. Device function: {func} sensor. Detail: {detail}.",
        "house_layout": house_layout,
        "area_device_roster": area_roster,
        "current_location": f"Current device area: {room}.",
    }


def cosine_matrix(vecs: np.ndarray) -> np.ndarray:
    normed = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    return normed @ normed.T


def offdiag(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    return matrix[~np.eye(n, dtype=bool)]


def report(name: str, texts: list[str], names: list[str], rooms: list[str], encoder) -> dict:
    vecs = encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    sim = cosine_matrix(vecs)
    n = len(names)
    same, diff = [], []
    for i, j in itertools.combinations(range(n), 2):
        (same if rooms[i] == rooms[j] else diff).append(sim[i, j])
    same_arr = np.asarray(same) if same else np.asarray([np.nan])
    diff_arr = np.asarray(diff) if diff else np.asarray([np.nan])
    print(f"\n--- {name} ---")
    print(f"  全部对   中位数={np.median(offdiag(sim)):.4f}")
    print(f"  同房间对 中位数={np.median(same_arr):.4f} 最大={same_arr.max():.4f} (n={len(same)})  ← 关键")
    print(f"  跨房间对 中位数={np.median(diff_arr):.4f} 最小={diff_arr.min():.4f} (n={len(diff)})")
    pairs = sorted(
        ((sim[i, j], names[i], names[j]) for i, j in itertools.combinations(range(n), 2)),
        reverse=True,
    )
    print("  最相似的 5 对: " + ", ".join(f"{a}-{b} {s:.4f}" for s, a, b in pairs[:5]))
    return {"same_median": float(np.median(same_arr)), "same_max": float(same_arr.max())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", required=True)
    parser.add_argument("--prefix", default="LS", help="只看该前缀的设备")
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cache-dir", default="")
    args = parser.parse_args()

    if args.cache_dir:
        os.environ.setdefault("HF_HOME", args.cache_dir)
        os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", args.cache_dir)

    rows = json.load(open(args.registry, encoding="utf-8"))["rows"]
    rows = [r for r in rows if r["raw_device_id"].startswith(args.prefix)]
    rows.sort(key=lambda r: r["raw_device_id"])
    names = [r["raw_device_id"] for r in rows]
    print(f"设备数: {len(rows)}（前缀 {args.prefix}）")

    rooms = [(r.get("room") or {}).get("canonical", "unknown") for r in rows]
    room_counts = Counter(rooms)
    print(f"不同房间数: {len(room_counts)}")
    for room, cnt in room_counts.most_common():
        members = [n for n, rm in zip(names, rooms) if rm == room]
        print(f"  {room:16s} x{cnt}  {members}")

    # 各设备唯一的字段只有 device_identity 与 current_location；
    # house_layout / area_device_roster 全屋共享，拼进去会稀释差异。
    shared_layout = "House layout: shared across all devices in this house."
    shared_roster = "Device names by area: shared across all devices in this house."
    sections = [render_sections(r, shared_layout, shared_roster) for r in rows]

    # 关键诊断：去掉设备编号后，同房间设备是否还能区分
    anon = [
        s["device_identity"].split("Device function:")[1].strip() + " " + s["current_location"]
        for s in sections
    ]
    dup = Counter(anon)
    collisions = {t: c for t, c in dup.items() if c > 1}
    n_collided = sum(collisions.values())
    print(f"\n去掉设备编号后的文本去重: {len(dup)} 种唯一文本 / {len(rows)} 个设备")
    if collisions:
        print(f"  ⚠️ {n_collided} 个设备落入 {len(collisions)} 组完全相同的描述:")
        for text, cnt in sorted(collisions.items(), key=lambda kv: -kv[1]):
            members = [n for n, t in zip(names, anon) if t == text]
            print(f"    x{cnt}: {members}  <- \"{text[:70]}\"")

    import logging
    import warnings

    logging.getLogger("transformers").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(args.encoder)

    full = [" ".join(s.values()) for s in sections]
    stat_full = report("A. 四段拼接（含全屋共享字段，即当前 render_device_texts 的做法）",
                       full, names, rooms, encoder)
    disc = [s["device_identity"] + " " + s["current_location"] for s in sections]
    stat_disc = report("B. 只用区分性字段（device_identity + current_location）",
                       disc, names, rooms, encoder)
    stat_anon = report("C. 去掉设备编号（检验语义本身是否可迁移）", anon, names, rooms, encoder)

    print("\n===== 判读 =====")
    print("  注意：全局中位数被跨房间对拉低，看似正常，不能作为判据。")
    for label, stat in (("A 四段拼接", stat_full), ("B 仅区分字段", stat_disc), ("C 去掉编号", stat_anon)):
        verdict = "❌ 同房间不可分" if stat["same_median"] > 0.98 else "✅"
        print(f"  {label:12s} 同房间对中位相似度 {stat['same_median']:.4f} {verdict}")
    if collisions:
        print(
            f"\n  ⚠️ 致命项：去掉设备编号后，{n_collided}/{len(rows)} 个设备落入 "
            f"{len(collisions)} 组**完全相同**的文本（余弦 = 1.0000）。\n"
            f"     即：区分它们的唯一信息是设备编号字符串，而编号无语义、不可跨屋迁移。\n"
            f"     结论：当前模板不足以支撑 E4b 跨屋 zero-shot，必须先补充房间内位置/\n"
            f"     相邻关系/朝向等信息，使同房间设备可区分。"
        )


if __name__ == "__main__":
    main()
