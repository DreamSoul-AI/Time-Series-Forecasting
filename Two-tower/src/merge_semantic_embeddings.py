"""合并多房屋语义 npz：设备名加 "{house}:" 前缀，与 merge_houses.py 输出的 d_name 对齐。

用法：
  python src/merge_semantic_embeddings.py --house hh101 --house hh102 ... \
      --output metadata/device_semantics/multi_hh101_106_minilm_l6_v2.npz
默认从 metadata/device_semantics/{house}_all_minilm_l6_v2.npz 读取。
"""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--house", action="append", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pattern", default="metadata/device_semantics/{house}_all_minilm_l6_v2.npz")
    ap.add_argument("--override", action="append", default=[],
                    help="house=path，对某房屋改用另一份 npz（如 hh101 的平面图对齐版）")
    args = ap.parse_args()
    overrides = dict(o.split("=", 1) for o in args.override)

    names, vecs = [], []
    dim = None
    for house in args.house:
        path = ROOT / overrides.get(house, args.pattern.format(house=house))
        with np.load(path, allow_pickle=False) as a:
            n = [f"{house}:{s}" for s in a["sensor_names"].tolist()]
            v = np.asarray(a["embeddings"], dtype=np.float32)
        if dim is None:
            dim = v.shape[1]
        assert v.shape[1] == dim, f"{house} dim {v.shape[1]} != {dim}"
        names += n
        vecs.append(v)
        print(f"{house}: {len(n)} devices")
    emb = np.concatenate(vecs, 0)
    assert len(names) == len(set(names))
    out = ROOT / args.output
    np.savez(out, sensor_names=np.asarray(names), embeddings=emb)
    sim = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = sim @ sim.T
    off = sim[~np.eye(len(names), dtype=bool)]
    print(f"saved {out}: {emb.shape}, off-diagonal cosine max={off.max():.4f} mean={off.mean():.4f}")


if __name__ == "__main__":
    main()
