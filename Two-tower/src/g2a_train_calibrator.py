"""G2a 第二步：训条件校正器，零样本应用到 held-out 4 台。

三个嵌套变体，全部只用 11 台训练设备的 val 数据（g2a_trainval_val.npz）拟合，
held-out 4 台任何数据不参与拟合/选型：

  const   pred' = last + α·d，α 全局标量（闭式）——即 9/1 的零样本基线，应复现 0.5785
  linear  α(x) = w·x + b，x 为逐点特征（闭式最小二乘：对 r=target-last 回归 α(x)·d）
  mlp     α(x) = 1.5·sigmoid(MLP(x))，在训练设备内部 80/20 切分早停

预登记判据（见 plans/后训练校正器实验计划）：held-out test pooled < 0.579 记为有效。

用法：python src/g2a_train_calibrator.py
输出：output/exp_g1_heldout_20260826/change_only/g2a_calibrator_results.json
"""

import json
from pathlib import Path

import numpy as np
import torch

OUT = Path("/root/serverC_two_tower/output/exp_g1_heldout_20260826/change_only")
FEATS = ("d", "abs_d", "ctx_std", "log_n_dev", "last_minus_mean",
         "log_time_since", "horizon_frac", "tod_sin", "tod_cos")
SEED = 2
BIN_EDGES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, np.inf)


def load(name):
    a = np.load(OUT / name)
    return {k: a[k] for k in a.files}


def build_features(s):
    d = (s["pred"] - s["last_value"]).astype(np.float64)
    x = np.stack([
        d,
        np.abs(d),
        s["ctx_std"].astype(np.float64),
        np.log1p(s["n_dev_events"].astype(np.float64)),
        s["last_minus_mean"].astype(np.float64),
        np.log1p(np.maximum(s["time_since_last"].astype(np.float64), 0.0)),
        s["horizon"].astype(np.float64) / 1800.0,
        s["tod_sin"].astype(np.float64),
        s["tod_cos"].astype(np.float64),
    ], axis=1)
    return x, d


def metrics(pred, y, dev):
    err = pred - y
    pooled = float(np.sqrt((err ** 2).mean()))
    per = [float(np.sqrt((err[dev == i] ** 2).mean())) for i in np.unique(dev)]
    return {"pooled": pooled, "macro": float(np.mean(per))}


def per_bin(pred, y, lv, has):
    delta = np.abs(y - lv)
    out = {}
    sels = [("delta=0", has & (delta == 0))]
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        label = f"({lo}, {hi}]" if np.isfinite(hi) else f"> {lo}"
        sels.append((label, has & (delta > lo) & (delta <= hi)))
    for label, m in sels:
        if m.any():
            out[label] = float(np.sqrt(((pred[m] - y[m]) ** 2).mean()))
    return out


class AlphaMLP(torch.nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )

    def forward(self, x):
        return 1.5 * torch.sigmoid(self.net(x)).squeeze(-1)


def main():
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tv = load("g2a_trainval_val.npz")
    h = tv["has_last"]
    x_all, d_all = build_features(tv)
    r_all = (tv["target"] - tv["last_value"]).astype(np.float64)
    x, d, r = x_all[h], d_all[h], r_all[h]
    n = x.shape[0]
    print(f"fit points (train devices, has_last): {n}")

    # 特征标准化（trainval 统计，落盘供部署复现）
    mu, sd = x.mean(0), x.std(0) + 1e-8
    xs = (x - mu) / sd

    # 内部 80/20 切分：linear/mlp 选型与早停只看这 20%，held-out 不参与
    idx = rng.permutation(n)
    n_fit = int(n * 0.8)
    fit_i, ho_i = idx[:n_fit], idx[n_fit:]

    results = {"n_fit_points": int(n), "features": list(FEATS)}

    # ---- const（闭式，全部 trainval 点，与 9/1 完全同法）----
    alpha_const = float((d * r).sum() / (d ** 2).sum())
    results["const"] = {"alpha": alpha_const}
    print(f"const alpha = {alpha_const:.4f}  (9/1 曾得 0.8318)")

    # ---- linear（闭式：r ≈ (w·xs + b)·d，即对 [xs*d, d] 做最小二乘）----
    X = np.concatenate([xs * d[:, None], d[:, None]], axis=1)
    w_full, *_ = np.linalg.lstsq(X[fit_i], r[fit_i], rcond=None)
    ho_rmse_lin = float(np.sqrt(((X[ho_i] @ w_full - r[ho_i]) ** 2).mean()))
    results["linear"] = {"weights": w_full.tolist(), "holdout_resid_rmse": ho_rmse_lin}

    # ---- mlp ----
    xt = torch.tensor(xs, dtype=torch.float32, device=device)
    dt = torch.tensor(d, dtype=torch.float32, device=device)
    rt = torch.tensor(r, dtype=torch.float32, device=device)
    fit_t = torch.tensor(fit_i, device=device)
    ho_t = torch.tensor(ho_i, device=device)

    mlp = AlphaMLP(len(FEATS)).to(device)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    best_ho, best_state, patience = np.inf, None, 0
    bs = 262144
    for epoch in range(40):
        mlp.train()
        perm = fit_t[torch.randperm(fit_t.numel(), device=device)]
        for k in range(0, perm.numel(), bs):
            b = perm[k:k + bs]
            loss = ((mlp(xt[b]) * dt[b] - rt[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            ho_loss = float(((mlp(xt[ho_t]) * dt[ho_t] - rt[ho_t]) ** 2).mean().sqrt())
        marker = ""
        if ho_loss < best_ho - 1e-5:
            best_ho, patience = ho_loss, 0
            best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
            marker = " *"
        else:
            patience += 1
        print(f"  mlp epoch {epoch}: holdout resid rmse {ho_loss:.6f}{marker}")
        if patience >= 4:
            break
    mlp.load_state_dict(best_state)
    results["mlp"] = {"holdout_resid_rmse": best_ho}
    print(f"linear holdout {ho_rmse_lin:.6f} | mlp holdout {best_ho:.6f}")

    # ---- 应用到 held-out 4 台（零样本）----
    def apply_all(s):
        xh_all, dh_all = build_features(s)
        hh = s["has_last"]
        xhs = (xh_all[hh] - mu) / sd
        variants = {}
        # const
        p = s["pred"].astype(np.float64).copy()
        p[hh] = s["last_value"][hh] + alpha_const * dh_all[hh]
        variants["const"] = p
        # linear
        alpha_lin = xhs @ w_full[:-1] + w_full[-1]
        p = s["pred"].astype(np.float64).copy()
        p[hh] = s["last_value"][hh] + alpha_lin * dh_all[hh]
        variants["linear"] = p
        # mlp
        with torch.no_grad():
            a = mlp(torch.tensor(xhs, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float64)
        p = s["pred"].astype(np.float64).copy()
        p[hh] = s["last_value"][hh] + a * dh_all[hh]
        variants["mlp"] = p
        variants["raw"] = s["pred"].astype(np.float64)
        variants["last_value"] = np.where(hh, s["last_value"], s["pred"]).astype(np.float64)
        return variants, hh

    for split in ("val", "test"):
        s = load(f"g2a_heldout_{split}.npz")
        y = s["target"].astype(np.float64)
        dev = s["device_id"]
        variants, hh = apply_all(s)
        results[f"heldout_{split}"] = {}
        print(f"\n== held-out {split}")
        for name, p in variants.items():
            m = metrics(p, y, dev)
            m["per_bin"] = per_bin(p, y, s["last_value"].astype(np.float64), hh)
            results[f"heldout_{split}"][name] = m
            print(f"  {name:<10} pooled={m['pooled']:.4f} macro={m['macro']:.4f}")

    results["preregistered_criterion"] = "heldout test pooled < 0.579 (const zero-shot) 记为有效"
    results["feature_scaler"] = {"mu": mu.tolist(), "sd": sd.tolist()}
    torch.save(best_state, OUT / "g2a_mlp_calibrator.pt")
    with open(OUT / "g2a_calibrator_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUT / 'g2a_calibrator_results.json'}")


if __name__ == "__main__":
    main()
