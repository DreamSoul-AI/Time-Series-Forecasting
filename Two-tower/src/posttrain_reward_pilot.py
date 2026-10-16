"""后训练 pilot（导师 9/8 方案）：序列级 reward model + 预测器微调。

导师原话的要点：
  1. 预测器先用 MSE 训好（用已有 checkpoint，不重训）。
  2. 训一个判别器 D（reward model）：输入一段未来序列，输出「这是真实序列」的概率。
     真实序列 = target；伪序列 = 预测器输出。序列级打分弥补逐点 MSE 看不到分布形状的问题。
  3. 微调预测器：loss = MSE + λ·[-log D(pred)]，梯度经 D 直接回传（预测器可微，不需要 RL）。
     D 可冻结（--freeze-d）或按 GAN 惯例交替更新（默认交替，防止预测器钻 D 的空子）。
  论文措辞：post-training / reward model。

D 的结构（序列级，尊重槽位时间顺序）：
  每槽特征 = [值, 值-last, horizon/1800, tod_sin, tod_cos, 设备 embedding(16)]
  → 逐槽 MLP → 沿槽位 Conv1d(k=5) → masked mean+max pooling → MLP → logit
  其中 last 是该设备在 context 内最后一次读数（真伪共用，令 D 关注「变化模式」是否真实）。

评估（held-out 4 设备 val/test）：pooled/macro nRMSE；预测变化量 |pred-last| 的分布
（≤0.1σ 占比等）与真实 |target-last| 分布的贴近度；变化点分档 nRMSE。

用法：
  python src/posttrain_reward_pilot.py --config configs/hh101_g1_semantic_heldout.yml \
      --checkpoint output/exp_g1_heldout_20260826/hh101_E3a_g1_semantic_seed2/checkpoints/best_model.pt \
      --out-dir output/exp_posttrain_reward_20260908
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_constant_baselines import _baseline_predictions  # noqa: E402
from train import (  # noqa: E402
    create_data_module,
    create_model,
    load_config,
    prepare_runtime_paths,
)

BIN_EDGES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, float("inf"))
DELTA_SHARE_THRESHOLDS = (0.05, 0.1, 0.25)


# ---------------------------------------------------------------------------
# reward model / discriminator
# ---------------------------------------------------------------------------
class SequenceDiscriminator(nn.Module):
    def __init__(self, num_sensors: int, dev_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.dev_emb = nn.Embedding(num_sensors + 1, dev_dim)
        in_dim = 5 + dev_dim
        self.slot_mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=5, padding=2)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, values, last, horizon, tod, dev_ids, valid):
        """values/last/horizon: [B,N]; tod: [B,N,2]; dev_ids: [B,N] long; valid: [B,N] bool → logits [B]."""
        feats = torch.stack([values, values - last, horizon / 1800.0], dim=-1)
        x = torch.cat([feats, tod, self.dev_emb(dev_ids)], dim=-1)
        h = self.slot_mlp(x)                                   # [B,N,H]
        h = h * valid.unsqueeze(-1)
        h = self.conv(h.transpose(1, 2)).transpose(1, 2)       # [B,N,H]
        h = F.gelu(h) * valid.unsqueeze(-1)
        cnt = valid.sum(-1, keepdim=True).clamp(min=1).float()
        mean = h.sum(1) / cnt
        mx = h.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(1).values
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        return self.head(torch.cat([mean, mx], dim=-1)).squeeze(-1)


# ---------------------------------------------------------------------------
# batch helpers
# ---------------------------------------------------------------------------
def to_device(batch, device):
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def query_side(gbatch):
    """返回 target[B,N], valid[B,N], last[B,N], horizon[B,N], tod[B,N,2], dev[B,N], has_last[B,N]."""
    target = gbatch["target_reg"]
    target = target.squeeze(-1) if target.dim() == 3 else target
    mask = gbatch.get("mask_reg")
    valid = mask.bool() if mask is not None else torch.ones_like(target, dtype=torch.bool)
    last = _baseline_predictions(gbatch)["last_value"].to(target.dtype)
    ctx_mask = gbatch.get("context_mask")
    valid_ctx = ~ctx_mask.bool() if ctx_mask is not None else torch.ones_like(gbatch["context_sensor"], dtype=torch.bool)
    same = gbatch["context_sensor"].unsqueeze(1) == gbatch["query_sensor"].unsqueeze(-1)
    has_last = (same & valid_ctx.unsqueeze(1)).any(-1)
    q_time = gbatch["query_time"].to(torch.float64)
    horizon = (q_time - gbatch["anchor_time"].to(torch.float64).unsqueeze(1)).to(target.dtype)
    tod = torch.remainder(q_time, 86400.0) / 86400.0 * (2 * math.pi)
    tod = torch.stack([tod.sin(), tod.cos()], dim=-1).to(target.dtype)
    return target, valid, last, horizon, tod, gbatch["query_sensor"].long(), has_last


def masked_mse(pred, target, valid):
    diff = (pred - target).masked_select(valid)
    return (diff ** 2).mean() if diff.numel() > 0 else pred.sum() * 0.0


def model_pred(model, gbatch):
    pred = model(gbatch)["prediction"]
    return pred.squeeze(-1) if pred.dim() == 3 else pred


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    acc = {k: [] for k in ("pred", "target", "last", "dev", "has_last")}
    for batch in loader:
        if batch.get("target_reg") is None:
            continue
        g = to_device(batch, device)
        target, valid, last, _, _, dev, has_last = query_side(g)
        pred = model_pred(model, g)
        for k, v in (("pred", pred), ("target", target), ("last", last), ("dev", dev), ("has_last", has_last)):
            acc[k].append(v.masked_select(valid).cpu())
    out = {k: torch.cat(v).numpy() for k, v in acc.items()}
    for k in ("pred", "target", "last"):
        out[k] = out[k].astype(np.float64)
    return out


def summarize(arrs):
    pred, y, lv, dev, has = arrs["pred"], arrs["target"], arrs["last"], arrs["dev"], arrs["has_last"].astype(bool)
    err = pred - y
    pooled = float(np.sqrt((err ** 2).mean()))
    macro = float(np.mean([np.sqrt((err[dev == d] ** 2).mean()) for d in np.unique(dev)]))
    d_pred = np.abs(pred - lv)[has]
    d_real = np.abs(y - lv)[has]
    dist = {
        "real_share_le": {str(t): float((d_real <= t).mean()) for t in DELTA_SHARE_THRESHOLDS},
        "pred_share_le": {str(t): float((d_pred <= t).mean()) for t in DELTA_SHARE_THRESHOLDS},
        "real_share_eq0": float((d_real == 0).mean()),
        "pred_rms_delta": float(np.sqrt((d_pred ** 2).mean())),
        "real_rms_delta": float(np.sqrt((d_real ** 2).mean())),
    }
    # 直方图（σ 单位）用于图 3
    edges = np.array([0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf])
    dist["hist_edges"] = edges[:-1].tolist()
    dist["hist_real"] = (np.histogram(d_real, bins=edges)[0] / d_real.size).tolist()
    dist["hist_pred"] = (np.histogram(d_pred, bins=edges)[0] / d_pred.size).tolist()
    bins = {}
    delta = np.abs(y - lv)
    sels = [("delta=0", has & (delta == 0))] + [
        (f"({lo}, {hi}]" if np.isfinite(hi) else f"> {lo}", has & (delta > lo) & (delta <= hi))
        for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:])
    ]
    for label, m in sels:
        if m.any():
            bins[label] = {"model": float(np.sqrt((err[m] ** 2).mean())), "last_value": float(np.sqrt(((lv - y)[m] ** 2).mean()))}
    return {"pooled": pooled, "macro": macro, "n": int(pred.size), "delta_distribution": dist, "per_bin": bins}


def evaluate_all(model, data_module, device, tag):
    res = {}
    for split, loader_fn in (("val", data_module.val_dataloader), ("test", data_module.test_dataloader)):
        res[split] = summarize(collect(model, loader_fn(), device))
        d = res[split]["delta_distribution"]
        print(f"[{tag}] {split}: pooled={res[split]['pooled']:.4f} macro={res[split]['macro']:.4f} | "
              f"|Δ|≤0.1σ share real={d['real_share_le']['0.1']:.3f} pred={d['pred_share_le']['0.1']:.3f} | "
              f"rms Δ real={d['real_rms_delta']:.3f} pred={d['pred_rms_delta']:.3f}", flush=True)
    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--d-batches", type=int, default=1500, help="阶段 1：预测器冻结，训 D 的批数")
    ap.add_argument("--ft-epochs", type=int, default=2)
    ap.add_argument("--max-batches-per-epoch", type=int, default=None)
    ap.add_argument("--lambda-adv", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=4e-6, help="预测器微调 lr（原训练 8e-6）")
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--freeze-d", action="store_true", help="阶段 2 冻结 D（导师最简版）；默认交替更新")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--skip-baseline-eval", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = prepare_runtime_paths(load_config(args.config))
    data_module = create_data_module(cfg)
    data_module.setup()
    if data_module.sensor_vocab is not None:
        cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)
        cfg["model"]["semantic_device_names"] = [n for n, _ in sorted(data_module.sensor_vocab.items(), key=lambda kv: kv[1])]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(cfg, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"loaded predictor @ epoch {ckpt.get('epoch')} val_rmse={ckpt.get('val_rmse'):.4f}")

    results = {"args": vars(args), "config": args.config, "checkpoint": args.checkpoint}
    if not args.skip_baseline_eval:
        results["before"] = evaluate_all(model, data_module, device, "before")

    # ---------------- 阶段 1：训 D（预测器冻结） ----------------
    num_sensors = len(data_module.sensor_vocab) if data_module.sensor_vocab else 128
    D = SequenceDiscriminator(num_sensors).to(device)
    opt_d = torch.optim.Adam(D.parameters(), lr=args.d_lr, betas=(0.5, 0.999))
    model.eval()
    t0 = time.time()
    d_hist = []
    n_seen = 0
    while n_seen < args.d_batches:
        for batch in data_module.train_dataloader():
            if batch.get("target_reg") is None:
                continue
            g = to_device(batch, device)
            target, valid, last, horizon, tod, dev, _ = query_side(g)
            with torch.no_grad():
                fake = model_pred(model, g)
            keep = valid.any(-1)
            if keep.sum() == 0:
                continue
            logit_real = D(target, last, horizon, tod, dev, valid)[keep]
            logit_fake = D(fake, last, horizon, tod, dev, valid)[keep]
            loss_d = F.binary_cross_entropy_with_logits(logit_real, torch.ones_like(logit_real)) + \
                     F.binary_cross_entropy_with_logits(logit_fake, torch.zeros_like(logit_fake))
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()
            acc = 0.5 * ((logit_real > 0).float().mean() + (logit_fake < 0).float().mean())
            d_hist.append((float(loss_d), float(acc)))
            n_seen += 1
            if n_seen % 100 == 0:
                recent = np.array(d_hist[-100:])
                print(f"  D step {n_seen}: loss={recent[:,0].mean():.4f} acc={recent[:,1].mean():.3f} ({time.time()-t0:.0f}s)", flush=True)
            if n_seen >= args.d_batches:
                break
    results["stage1_D"] = {"steps": n_seen, "final_loss": float(np.mean([h[0] for h in d_hist[-100:]])),
                           "final_acc": float(np.mean([h[1] for h in d_hist[-100:]]))}
    torch.save(D.state_dict(), out_dir / "reward_model_stage1.pt")

    # ---------------- 阶段 2：微调预测器 ----------------
    opt_g = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=float(cfg.get("optimizer", {}).get("weight_decay", 0.0)))
    if args.freeze_d:
        for p in D.parameters():
            p.requires_grad_(False)
    ft_log = []
    for epoch in range(args.ft_epochs):
        model.train()
        t0 = time.time()
        sums = {"mse": 0.0, "adv": 0.0, "d": 0.0, "n": 0}
        for bi, batch in enumerate(data_module.train_dataloader()):
            if args.max_batches_per_epoch is not None and bi >= args.max_batches_per_epoch:
                break
            if batch.get("target_reg") is None:
                continue
            g = to_device(batch, device)
            target, valid, last, horizon, tod, dev, _ = query_side(g)
            keep = valid.any(-1)
            pred = model_pred(model, g)

            # 交替：先更新 D（用 detach 的预测），再更新预测器
            if not args.freeze_d:
                logit_real = D(target, last, horizon, tod, dev, valid)[keep]
                logit_fake = D(pred.detach(), last, horizon, tod, dev, valid)[keep]
                loss_d = F.binary_cross_entropy_with_logits(logit_real, torch.ones_like(logit_real)) + \
                         F.binary_cross_entropy_with_logits(logit_fake, torch.zeros_like(logit_fake))
                opt_d.zero_grad(); loss_d.backward(); opt_d.step()
                sums["d"] += float(loss_d)

            for p in D.parameters():
                p.requires_grad_(False)
            mse = masked_mse(pred, target, valid)
            logit_g = D(pred, last, horizon, tod, dev, valid)[keep]
            adv = F.binary_cross_entropy_with_logits(logit_g, torch.ones_like(logit_g))  # -log D(pred)
            loss = mse + args.lambda_adv * adv
            opt_g.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt_g.step()
            if not args.freeze_d:
                for p in D.parameters():
                    p.requires_grad_(True)

            sums["mse"] += float(mse); sums["adv"] += float(adv); sums["n"] += 1
            if (bi + 1) % 200 == 0:
                n = sums["n"]
                print(f"  ft epoch {epoch} batch {bi+1}: mse={sums['mse']/n:.4f} adv={sums['adv']/n:.4f} "
                      f"d={sums['d']/max(n,1):.4f} ({time.time()-t0:.0f}s)", flush=True)
        n = max(sums["n"], 1)
        ep = {"epoch": epoch, "train_mse": sums["mse"] / n, "train_adv": sums["adv"] / n, "train_d": sums["d"] / n}
        ep["eval"] = evaluate_all(model, data_module, device, f"after ep{epoch}")
        ft_log.append(ep)
        torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_rmse": ep["eval"]["val"]["pooled"]},
                   out_dir / f"predictor_posttrain_ep{epoch}.pt")
        torch.save(D.state_dict(), out_dir / f"reward_model_ep{epoch}.pt")
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump({**results, "finetune": ft_log}, f, indent=2, ensure_ascii=False)

    results["finetune"] = ft_log
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
