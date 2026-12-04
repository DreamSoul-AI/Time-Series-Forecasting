"""Block-autoregressive rollout diagnostics (scheme A) for a trained query-tower denoiser. Inference only.

The query range of every test window is cut into blocks of --block-sec seconds by physical time.
Block m is predicted from a re-anchored window:
    anchor'  = anchor + m * block_sec
    context' = events with time in [anchor' - history, anchor'], i.e. the original context plus the
               queries of earlier blocks, carrying either the model's own point predictions (free)
               or the true readings (teacher)
    queries' = the queries of block m, compacted to the front (right padding, as in training)
Context stays left-padded to the fixed length, as the event_query collate does.

Reported: pooled and per-block nRMSE in fixed train-z units for Last, joint (the usual one-shot
prediction), free rollout and teacher-forced rollout, plus the mean signed error per block.

  python -u diag_rollout.py --config configs/R5_last_deterministic.yml \
      --checkpoint output/R5_last_deterministic/checkpoints/best_model.pt \
      --output output/R5_last_deterministic/diag --samples 1 --steps 1
Add --check to run the implementation checks on the first batch only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import train  # noqa: E402
import train_denoiser as td  # noqa: E402
from casas.last_prediction import query_last  # noqa: E402

MODEL_KEYS = ("context_sensor", "context_value", "context_time", "context_mask",
              "query_sensor", "query_time", "query_mask", "anchor_time")


def block_index(batch, block_sec, num_blocks):
    horizon = batch["query_time"] - batch["anchor_time"][:, None]
    return (torch.ceil(horizon / block_sec).long() - 1).clamp(0, num_blocks - 1)


def build_block_batch(batch, blk, m, block_sec, history, feedback, stats):
    """Sub-batch for block m. feedback [B,N]: train-z values standing in for readings of earlier blocks."""
    cs, cv, ct = batch["context_sensor"], batch["context_value"], batch["context_time"]
    qs, qt = batch["query_sensor"], batch["query_time"]
    length, n_max = cs.shape[1], qs.shape[1]
    qvalid = ~batch["query_mask"].bool()
    rows, slots, out = [], [], {k: [] for k in MODEL_KEYS}
    for b in range(cs.shape[0]):
        cur = (qvalid[b] & (blk[b] == m)).nonzero().squeeze(-1)
        if cur.numel() == 0:
            continue
        anchor = batch["anchor_time"][b] + m * block_sec
        cvalid = ~batch["context_mask"][b].bool()
        prev = qvalid[b] & (blk[b] < m)
        sensor = torch.cat((cs[b][cvalid], qs[b][prev]))
        value = torch.cat((cv[b].reshape(length, -1)[cvalid, 0], feedback[b][prev].to(cv.dtype)))
        when = torch.cat((ct[b].reshape(length, -1)[cvalid, 0], qt[b][prev].to(ct.dtype)))
        keep = when >= anchor - history
        if keep.any():
            sensor, value, when = sensor[keep], value[keep], when[keep]
        else:
            stats["empty_context"] += 1
        if sensor.numel() > length:
            stats["context_truncated"] += 1
        sensor, value, when = sensor[-length:], value[-length:], when[-length:]
        if bool((when[1:] < when[:-1]).any()):
            raise RuntimeError("context is not time-ascending after appending")
        k = sensor.numel()
        new_cs = torch.zeros_like(cs[b])
        new_cs[length - k:] = sensor
        new_cv = torch.zeros(length, dtype=cv.dtype)
        new_cv[length - k:] = value
        new_ct = torch.zeros(length, dtype=ct.dtype)
        new_ct[length - k:] = when
        new_cm = torch.ones(length, dtype=torch.bool)
        new_cm[length - k:] = False
        n = cur.numel()
        new_qs = torch.zeros_like(qs[b])
        new_qs[:n] = qs[b][cur]
        new_qt = torch.zeros_like(qt[b])
        new_qt[:n] = qt[b][cur]
        new_qm = torch.ones(n_max, dtype=torch.bool)
        new_qm[:n] = False
        out["context_sensor"].append(new_cs)
        out["context_value"].append(new_cv.reshape(cv[b].shape))
        out["context_time"].append(new_ct.reshape(ct[b].shape))
        out["context_mask"].append(new_cm)
        out["query_sensor"].append(new_qs)
        out["query_time"].append(new_qt)
        out["query_mask"].append(new_qm)
        out["anchor_time"].append(anchor)
        rows.append(b)
        slots.append(cur)
    if not rows:
        return None, rows, slots
    return {k: torch.stack(v) for k, v in out.items()}, rows, slots


def rollout(model, batch, blk, num_blocks, block_sec, samples, steps, history, generator, teacher, stats):
    target = batch["target_reg"].squeeze(-1)
    feedback = target.clone() if teacher else torch.zeros_like(target)
    prediction = torch.zeros_like(target)
    for m in range(num_blocks):
        sub, rows, slots = build_block_batch(batch, blk, m, block_sec, history, feedback, stats)
        if sub is None:
            continue
        out = model.sample(td.move(sub, generator.device), generator=generator, num_samples=samples, steps=steps)
        pred = out["prediction"].squeeze(-1).cpu()
        for i, (b, cur) in enumerate(zip(rows, slots)):
            prediction[b, cur] = pred[i, :cur.numel()]
            if not teacher:
                feedback[b, cur] = pred[i, :cur.numel()]
    return prediction


class Acc:
    def __init__(self, names, num_blocks):
        self.sse = {k: torch.zeros(num_blocks, dtype=torch.float64) for k in names}
        self.err = {k: torch.zeros(num_blocks, dtype=torch.float64) for k in names}
        self.n = torch.zeros(num_blocks, dtype=torch.float64)

    def add(self, name, pred, target, valid, blk):
        d = (pred - target)[valid].double()
        self.sse[name].index_add_(0, blk[valid], d * d)
        self.err[name].index_add_(0, blk[valid], d)

    def count(self, valid, blk):
        self.n.index_add_(0, blk[valid], torch.ones(int(valid.sum()), dtype=torch.float64))

    def result(self):
        out = {"n_per_block": self.n.tolist(), "methods": {}}
        for k in self.sse:
            out["methods"][k] = dict(
                nrmse=float((self.sse[k].sum() / self.n.sum()).sqrt()),
                mean_error=float(self.err[k].sum() / self.n.sum()),
                nrmse_per_block=(self.sse[k] / self.n).sqrt().tolist(),
                mean_error_per_block=(self.err[k] / self.n).tolist())
        return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--block-sec", type=float, default=300.0)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--limit-batches", type=int, default=0)
    p.add_argument("--row-stride", type=int, default=1, help="keep every k-th window of each batch")
    p.add_argument("--batch-stride", type=int, default=1, help="keep every k-th batch")
    p.add_argument("--shuffle", action="store_true", help="process the kept batches in a fixed random order")
    p.add_argument("--tag", default="")
    p.add_argument("--check", action="store_true")
    p.add_argument("--any-span", action="store_true",
                   help="accept a checkpoint trained with a different query_span_sec (single-block models)")
    args = p.parse_args()

    cfg = train.prepare_runtime_paths(train.load_config(args.config))
    td.validate_config(cfg)
    # Batches are rebuilt on CPU; only the model calls run on the device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.threads)
    train.set_random_seed(cfg["control"]["seed"])
    dm = train.create_data_module(cfg)
    dm.setup()
    model = td.build_model(cfg, dm, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    for key in ("model", "dataset", "query_config", "denoiser"):
        want, got = dict(cfg[key]), dict(ckpt["config"][key])
        if key == "query_config" and args.any_span:
            print("TRAIN_SPAN", got.get("query_span_sec"), "DATA_SPAN", want.get("query_span_sec"), flush=True)
            want.pop("query_span_sec", None); got.pop("query_span_sec", None)
        if want != got:
            raise ValueError(f"Checkpoint/config mismatch in {key}")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    samples = model.cfg.num_samples if args.samples is None else args.samples
    steps = model.cfg.sampling_steps if args.steps is None else args.steps
    print("LOADED", json.dumps(dict(epoch=ckpt["epoch"], x0_mode=model.cfg.x0_mode, param=model.cfg.param,
                                    samples=samples, steps=steps, block_sec=args.block_sec)), flush=True)
    del ckpt
    history = float(cfg["query_config"]["history_window_sec"])
    span = float(cfg["query_config"]["query_span_sec"])
    num_blocks = int(round(span / args.block_sec))
    seed = model.cfg.evaluation_seed + 100
    gens = {k: torch.Generator(device=device).manual_seed(seed) for k in ("joint", "free", "teacher")}
    num_sensors = model.backbone.cfg.num_sensors
    acc = Acc(("last", "joint", "free", "teacher"), num_blocks)
    stats = dict(empty_context=0, context_truncated=0)
    started = time.monotonic()

    selected = []
    for index, batch in enumerate(dm.test_dataloader()):
        if args.limit_batches and index >= args.limit_batches:
            break
        if index % args.batch_stride:
            continue
        if "context_aux_mask" in batch:
            raise RuntimeError("context_aux_mask present; rollout does not rebuild it")
        if args.row_stride > 1:
            batch = {k: v[::args.row_stride].clone() if torch.is_tensor(v) else v for k, v in batch.items()}
        selected.append((index, batch))
    if args.shuffle:  # fixed order, so partial results are an even sample of the test period
        order = torch.randperm(len(selected), generator=torch.Generator().manual_seed(0)).tolist()
        selected = [selected[i] for i in order]
    windows = 0

    for index, batch in selected:
        qvalid = ~batch["query_mask"].bool()
        valid = batch["mask_reg"].bool() & qvalid
        if not bool((batch["mask_reg"].bool() == qvalid).all()):
            raise RuntimeError("supervised mask differs from query validity")
        target = batch["target_reg"].squeeze(-1)
        blk = block_index(batch, args.block_sec, num_blocks)
        plain = {k: batch[k] for k in MODEL_KEYS}

        if args.check:
            print("KEYS", {k: (tuple(v.shape), str(v.dtype)) for k, v in batch.items() if torch.is_tensor(v)})
            cm = batch["context_mask"].bool()
            width = cm.shape[1]
            n_valid = (~cm).sum(1)
            left = all(bool(cm[b, :width - int(n_valid[b])].all()) and bool((~cm[b, width - int(n_valid[b]):]).all())
                       for b in range(cm.shape[0]))
            compact = all(bool(qvalid[b, :int(qvalid[b].sum())].all()) for b in range(qvalid.shape[0]))
            print("CHECK context left-padded:", left, "| queries compact from slot 0:", compact)
            horizon = (batch["query_time"] - batch["anchor_time"][:, None])[qvalid]
            ctime = batch["context_time"].reshape(cm.shape[0], width, -1)[..., 0]
            gap = (batch["anchor_time"][:, None] - ctime)[~cm]
            print("CHECK horizon min/max", float(horizon.min()), float(horizon.max()),
                  "| anchor - context time min/max", float(gap.min()), float(gap.max()))
            blk1 = block_index(batch, span, 1)
            sub, rows, _ = build_block_batch(batch, blk1, 0, span, history, torch.zeros_like(target), stats)
            same = {k: bool(torch.equal(sub[k], batch[k].bool() if k.endswith("mask") else batch[k]))
                    for k in MODEL_KEYS}
            print("CHECK single-block batch identical to original:", same, "rows", len(rows))
            t0 = time.monotonic()
            fresh = lambda: torch.Generator(device=device).manual_seed(seed)
            a = model.sample(td.move(plain, device), generator=fresh(), num_samples=samples,
                             steps=steps)["prediction"].squeeze(-1).cpu()
            t1 = time.monotonic()
            one = rollout(model, batch, blk1, 1, span, samples, steps, history, fresh(), False, stats)
            print("CHECK single-block rollout vs joint max abs diff:", float((a - one)[valid].abs().max()),
                  "| joint seconds", round(t1 - t0, 1))
            t2 = time.monotonic()
            f = rollout(model, batch, blk, num_blocks, args.block_sec, samples, steps, history, fresh(), False, stats)
            t3 = time.monotonic()
            t_ = rollout(model, batch, blk, num_blocks, args.block_sec, samples, steps, history, fresh(), True, stats)
            first = valid & (blk == 0)
            later = valid & (blk > 0)
            print("CHECK block 0 free vs teacher max abs diff:", float((f - t_)[first].abs().max()),
                  "| later blocks mean abs diff:", float((f - t_)[later].abs().mean()),
                  "| rollout seconds", round(t3 - t2, 1))
            last = query_last(batch, num_sensors).value.squeeze(-1)
            rm = lambda x: float(((x - target)[valid] ** 2).mean().sqrt())
            print("CHECK first-batch nRMSE last/joint/free/teacher:", round(rm(last), 4), round(rm(a), 4),
                  round(rm(f), 4), round(rm(t_), 4))
            print("CHECK stats", stats)
            return

        last = query_last(batch, num_sensors).value.squeeze(-1)
        joint = model.sample(td.move(plain, device), generator=gens["joint"], num_samples=samples,
                             steps=steps)["prediction"].squeeze(-1).cpu()
        free = rollout(model, batch, blk, num_blocks, args.block_sec, samples, steps, history, gens["free"], False, stats)
        teacher = rollout(model, batch, blk, num_blocks, args.block_sec, samples, steps, history, gens["teacher"], True, stats)
        acc.count(valid, blk)
        for name, pred in (("last", last), ("joint", joint), ("free", free), ("teacher", teacher)):
            acc.add(name, pred, target, valid, blk)
        windows += int(batch["anchor_time"].shape[0])
        running = {k: round(float((acc.sse[k].sum() / acc.n.sum()).sqrt()), 4) for k in acc.sse}
        print(f"RUNNING batch {index} windows {windows} queries {int(acc.n.sum())} "
              f"{time.monotonic() - started:.0f}s {json.dumps(running)}", flush=True)

    result = acc.result()
    result.update(stats=stats, seconds=time.monotonic() - started, samples=samples, steps=steps,
                  block_sec=args.block_sec, evaluation_seed=seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result.update(windows=windows, row_stride=args.row_stride, batch_stride=args.batch_stride)
    stride = f"_rows{args.row_stride}" if args.row_stride > 1 else ""
    stride += f"_batches{args.batch_stride}" if args.batch_stride > 1 else ""
    name = f"rollout_block{int(args.block_sec)}_steps{steps}_samples{samples}{stride}{args.tag}.json"
    td.save_json(out / name, result)
    for k, v in result["methods"].items():
        print("ROLLOUT_RESULT", k, json.dumps(dict(
            nrmse=round(v["nrmse"], 4), mean_error=round(v["mean_error"], 4),
            per_block=[round(x, 4) for x in v["nrmse_per_block"]],
            bias_per_block=[round(x, 4) for x in v["mean_error_per_block"]])), flush=True)
    print("ROLLOUT_DONE", json.dumps(stats), round(result["seconds"]), flush=True)


if __name__ == "__main__":
    main()
