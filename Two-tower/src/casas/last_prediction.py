"""Query-device last values from the exact selected Context, in fixed train-z units."""
from typing import NamedTuple
import torch


class QueryLast(NamedTuple):
    value: torch.Tensor  # [B,Q,1], zero (= device training mean) if unavailable
    has_history: torch.Tensor  # [B,Q]
    context_index: torch.Tensor  # [B,Q], -1 if unavailable


def query_last(batch: dict, num_sensors: int) -> QueryLast:
    """Latest timestamp, breaking ties by last Context position; never reads labels."""
    x = batch['context_value'].squeeze(-1)
    ids = batch['context_sensor'].long()
    times = batch['context_time']
    if times.ndim == 3:
        times = times.squeeze(-1)
    valid = torch.ones_like(ids, dtype=torch.bool)
    if batch.get('context_mask') is not None:
        valid = ~batch['context_mask'].bool()
    qids = batch['query_sensor'].long()
    qvalid = torch.ones_like(qids, dtype=torch.bool)
    if batch.get('query_mask') is not None:
        qvalid = ~batch['query_mask'].bool()
    safe_ids = ids.masked_fill(~valid, 0)
    safe_qids = qids.masked_fill(~qvalid, 0)
    with torch.no_grad():
        if x.shape[1] == 0:
            return QueryLast(x.new_zeros((*qids.shape, 1)), torch.zeros_like(qvalid),
                             torch.full_like(qids, -1))
        t = times.double().masked_fill(~valid, -torch.inf)
        latest = t.new_full((x.shape[0], num_sensors), -torch.inf)
        latest.scatter_reduce_(1, safe_ids, t, reduce='amax', include_self=True)
        pos = torch.arange(x.shape[1], device=x.device).expand_as(ids)
        eligible = valid & (t == latest.gather(1, safe_ids))
        pos = pos.masked_fill(~eligible, -1)
        last_index = ids.new_full((x.shape[0], num_sensors), -1)
        last_index.scatter_reduce_(1, safe_ids, pos, reduce='amax', include_self=True)
        selected = last_index.gather(1, safe_qids).masked_fill(~qvalid, -1)
        has = selected >= 0
        value = x.gather(1, selected.clamp_min(0)).masked_fill(~has, 0)
        return QueryLast(value.unsqueeze(-1), has, selected)


def apply_last_strategy(outputs, batch, stats, num_sensors, strategy, gate_probability=0.5):
    """Restore model outputs into fixed training-z units without using labels."""
    from .sample_device_normalization import restore_queries
    last = query_last(batch, num_sensors)
    outputs["last_value"] = last.value
    outputs["has_last"] = last.has_history
    if strategy == "last_residual":
        ids = batch["query_sensor"].long().masked_fill(batch["query_mask"], 0)
        scale = stats.std.gather(1, ids).unsqueeze(-1)
        outputs["residual_prediction"] = outputs["prediction"] * scale
        outputs["prediction"] = last.value + outputs["residual_prediction"]
    elif strategy == "classification_gate":
        regression = restore_queries(outputs["prediction"], batch, stats)
        outputs["regression_prediction"] = regression
        outputs["change_probability"] = outputs["change_logits"].sigmoid()
        use_last = last.has_history.unsqueeze(-1) & (outputs["change_probability"] <= gate_probability)
        outputs["prediction"] = torch.where(use_last, last.value, regression)
    else:
        raise ValueError(strategy)
    outputs["prediction"] = outputs["prediction"].masked_fill(batch["query_mask"].unsqueeze(-1), 0.)
    return outputs


def forecast_loss(outputs, batch, criterion):
    """Regression trains on ALL valid queries, independently of the hard gate."""
    preds = {"reg": outputs.get("regression_prediction", outputs["prediction"])}
    targets = {"target_reg": batch["target_reg"]}
    masks = {"mask_reg": batch["mask_reg"]}
    if "change_logits" in outputs:
        preds["logits_bin"] = outputs["change_logits"]
        targets["target_binary"] = batch["target_change"]
        masks["mask_binary"] = batch["mask_change"] & batch["mask_reg"] & outputs["has_last"]
    return criterion(preds, targets, masks)


class ForecastDiagnostics:
    """Query-weighted MSE/BCE and confusion counts, separate from legacy batch-mean loss."""
    def __init__(self):
        self.n = self.nc = 0
        self.sse = self.last_sse = self.bce = self.final_sse = 0.
        self.groups = {}
        self.tp = self.tn = self.fp = self.fn = 0

    def update(self, outputs, batch, losses):
        with torch.no_grad():
            mask = batch["mask_reg"].bool()
            n = int(mask.sum())
            self.n += n
            self.final_sse += float((outputs['prediction'][mask]-batch['target_reg'][mask]).square().sum())
            if 'target_change' in batch and 'has_last' in outputs:
                known = batch['mask_change'] & mask
                changed = batch['target_change'].squeeze(-1).bool()
                for name, m in [('changed', known & changed), ('unchanged', known & ~changed),
                                ('no_history', mask & ~outputs['has_last'])]:
                    g = self.groups.setdefault(name, dict(n=0, sse=0., last_sse=0.))
                    g['n'] += int(m.sum())
                    g['sse'] += float((outputs['prediction'][m]-batch['target_reg'][m]).square().sum())
                    g['last_sse'] += float((outputs['last_value'][m]-batch['target_reg'][m]).square().sum())
            self.sse += float(losses[3].detach()) * n
            if "last_value" in outputs:
                self.last_sse += float((outputs["last_value"][mask] - batch["target_reg"][mask]).square().sum())
            if "change_logits" in outputs:
                m = mask & batch["mask_change"] & outputs["has_last"]
                self.nc += int(m.sum())
                self.bce += float(losses[0].detach()) * int(m.sum())
                p = outputs["change_probability"].squeeze(-1)[m] > .5
                t = batch["target_change"].squeeze(-1)[m].bool()
                self.tp += int((p & t).sum()); self.tn += int((~p & ~t).sum())
                self.fp += int((p & ~t).sum()); self.fn += int((~p & t).sum())

    def result(self):
        out = {"regression_mse": self.sse / max(self.n, 1), "last_rmse": (self.last_sse / max(self.n, 1)) ** .5,
               "valid_queries": self.n, "final_prediction_rmse": (self.final_sse/max(self.n,1))**.5,
               "groups": {k:dict(n=v['n'], rmse=(v['sse']/max(v['n'],1))**.5,
                                  last_rmse=(v['last_sse']/max(v['n'],1))**.5) for k,v in self.groups.items()}}
        if self.nc:
            out.update(bce=self.bce/self.nc, classification_queries=self.nc,
                       change_accuracy=(self.tp+self.tn)/self.nc, change_precision=self.tp/max(self.tp+self.fp,1),
                       change_recall=self.tp/max(self.tp+self.fn,1), true_change_fraction=(self.tp+self.fn)/self.nc,
                       tp=self.tp,tn=self.tn,fp=self.fp,fn=self.fn)
        return out
