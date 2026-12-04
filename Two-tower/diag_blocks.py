"""Per-block (time-since-anchor) error of an exported prediction file, plus a teacher-forced Last bound.
Usage: python diag_blocks.py <predictions.csv.gz> [block_seconds]"""
import sys
import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
B = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
r = lambda a: float(np.sqrt(np.mean(np.asarray(a, dtype=float) ** 2)))
d["blk"] = np.minimum((d.horizon_sec // B).astype(int), int(1800 // B) - 1)
d = d.sort_values(["sample_id", "device_name", "horizon_sec"], kind="stable").reset_index(drop=True)
# teacher-forced last: latest TRUE reading of the same device in an EARLIER block of the same window, else context last
g = d.groupby(["sample_id", "device_name"], sort=False)
blk_change = d.blk != g.blk.shift(1)
prev_target = g.target_train_z.shift(1)
# value carried from the last query of the previous block (same window, same device)
carry = prev_target.where(blk_change & g.blk.shift(1).notna())
carry = carry.groupby([d.sample_id, d.device_name], sort=False).ffill()
d["tf_last"] = carry.fillna(d.last_train_z)
d["tf_used"] = carry.notna()
print("rows", len(d), "windows", d.sample_id.nunique(), "block_sec", B)
per_win = d.groupby("sample_id").size()
print("queries per window: mean", round(per_win.mean(), 1), "median", per_win.median(), "p90", per_win.quantile(.9), "max", per_win.max())
nb = d.groupby(["sample_id", "blk"]).size()
print("queries per (window, block): mean", round(nb.mean(), 1), "median", nb.median(), "p90", nb.quantile(.9), "max", nb.max())
print("blocks with >=1 query per window: mean", round(d.groupby("sample_id").blk.nunique().mean(), 2))
print("blk  n  share  last  pred  pred/last  tf_last  tf_share")
for k, x in d.groupby("blk"):
    print(k, len(x), round(len(x) / len(d), 3), round(r(x.target_train_z - x.last_train_z), 4),
          round(r(x.target_train_z - x.prediction_train_z), 4),
          round(r(x.target_train_z - x.prediction_train_z) / r(x.target_train_z - x.last_train_z), 3),
          round(r(x.target_train_z - x.tf_last), 4), round(x.tf_used.mean(), 3))
print("ALL last", round(r(d.target_train_z - d.last_train_z), 4), "pred", round(r(d.target_train_z - d.prediction_train_z), 4),
      "tf_last", round(r(d.target_train_z - d.tf_last), 4), "tf_share", round(d.tf_used.mean(), 3))
