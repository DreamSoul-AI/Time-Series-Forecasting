"""Decompose exported predictions into last + change. Usage: python diag_bias.py <predictions.csv.gz>"""
import sys
import numpy as np
import pandas as pd

d = pd.read_csv(sys.argv[1])
r = lambda a: float(np.sqrt(np.mean(np.asarray(a) ** 2)))
d["dy"] = d.target_train_z - d.last_train_z
d["dp"] = d.prediction_train_z - d.last_train_z
d["house"] = d.device_name.str.split(":").str[0]


def line(tag, g):
    b = g.dp.mean() - g.dy.mean()
    c = np.corrcoef(g.dy, g.dp)[0, 1]
    print(tag, "n", len(g), "last", round(r(g.dy), 4), "pred", round(r(g.dy - g.dp), 4),
          "debiased", round(r(g.dy - g.dp + b), 4), "mean_dp", round(g.dp.mean(), 4),
          "mean_dy", round(g.dy.mean(), 4), "share_dp>0", round((g.dp > 0).mean(), 3),
          "corr", round(c, 3), "rmse_dp", round(r(g.dp), 4))


line("ALL", d)
for k, g in d.groupby("house"):
    line(k, g)
for k, g in d.groupby("has_history"):
    line("hist=" + str(k), g)
d["lq"] = pd.qcut(d.last_train_z, 5, duplicates="drop")
for k, g in d.groupby("lq", observed=True):
    line("last_z" + str(k), g)
d["aq"] = pd.cut(d.dy.abs(), [-1, 0.1, 0.5, 1, 2, 100])
for k, g in d.groupby("aq", observed=True):
    line("|dy|" + str(k), g)
pb = d.groupby("device_name").apply(lambda g: g.dp.mean() - g.dy.mean())
print("per-device bias quantiles", pb.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).tolist(),
      "share positive", round((pb > 0).mean(), 3), "n devices", len(pb))
print("per-device debiased rmse", round(r(d.dy - d.dp + d.device_name.map(pb)), 4))
