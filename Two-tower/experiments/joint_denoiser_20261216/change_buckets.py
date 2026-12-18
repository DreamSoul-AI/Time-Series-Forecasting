"""Offline, read-only. Bucket errors by |target - Last| (train-z), same rule as the 12-12 change_groups.py:
<=0.25, 0.25-0.5, >0.5, no_history. Also bucket by horizon.
Usage: python change_buckets.py <out.json> <name>=<predictions.csv.gz> [...]"""
import json, sys
import numpy as np, pandas as pd

BK = ['<=0.25', '0.25-0.5', '>0.5', 'no_history']
HZ = [(0, 60), (60, 300), (300, 900), (900, 1801)]
out, ref, P = sys.argv[1], None, {}
for item in sys.argv[2:]:
    name, path = item.split('=', 1)
    d = pd.read_csv(path)
    if ref is None:
        ref = d
    else:
        assert len(d) == len(ref)
        for c in ['sample_id', 'query_slot', 'device_name', 'has_history']:
            np.testing.assert_array_equal(d[c].to_numpy(), ref[c].to_numpy())
        for c in ['target_train_z', 'last_train_z']:
            np.testing.assert_allclose(d[c], ref[c], rtol=0, atol=1e-5)
    P[name] = d.prediction_train_z.to_numpy(float)
y = ref.target_train_z.to_numpy(float)
last = ref.last_train_z.to_numpy(float)
kn = ref.has_history.to_numpy(bool)
hz = ref.horizon_sec.to_numpy(float)
P = {'Last': last, **P}
dl = np.abs(y - last)
N = len(y)
ch = np.where(~kn, 'no_history', np.select([dl <= .25, dl <= .5], BK[:2], default=BK[2]))


def stats(mk):
    # contrib_mse sums over buckets to (model MSE - Last MSE); mean_abs_move is |prediction - Last|
    n = int(mk.sum())
    r = {'n': n, 'share': n / N}
    if n == 0:
        return r
    sl = float(np.square(last[mk] - y[mk]).sum())
    for a, p in P.items():
        e = p[mk] - y[mk]
        s = float(np.square(e).sum())
        r[a] = {'nrmse': float(np.sqrt(s / n)), 'bias': float(e.mean()), 'contrib_mse': (s - sl) / N,
                'mean_abs_move': float(np.abs(p[mk] - last[mk]).mean())}
    return r


res = {'n': N, 'change': {'all': stats(np.ones(N, bool)), **{b: stats(ch == b) for b in BK}},
       'horizon_sec': {f'{a}-{b}': stats((hz >= a) & (hz < b)) for a, b in HZ}}
tc = (y - last)[kn]
M = {a: (p - last)[kn] for a, p in P.items() if a != 'Last'}
res['corr_move_vs_true_change'] = {a: float(np.corrcoef(m, tc)[0, 1]) for a, m in M.items()}
res['slope_move_on_true_change'] = {a: float((m * tc).sum() / np.square(tc).sum()) for a, m in M.items()}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
