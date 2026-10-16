"""Independent classifier-only and changed-query regression objectives."""
import math
import torch
import torch.nn.functional as F
from .last_prediction import query_last


def objective(outputs, batch, task):
    known = batch['mask_reg'].bool() & batch['mask_change'].bool()
    if task == 'gate_only':
        mask = known
        if not mask.any():
            return None, mask
        # Do not build even a zero-weight MSE graph: unused regression parameters
        # must receive grad=None, avoiding Adam weight-decay or momentum updates.
        loss = F.binary_cross_entropy_with_logits(
            outputs['change_logits'].squeeze(-1)[mask],
            batch['target_change'].squeeze(-1)[mask])
    elif task == 'change_only':
        mask = known & batch['target_change'].squeeze(-1).bool()
        if not mask.any():
            return None, mask
        loss = F.mse_loss(outputs['prediction'].squeeze(-1)[mask],
                          batch['target_reg'].squeeze(-1)[mask])
    else:
        raise ValueError(task)
    return loss, mask


class Metrics:
    def __init__(self, task):
        self.task = task
        self.loss_sum = 0.; self.supervised = 0
        self.valid = self.known = self.changed = 0
        self.groups = {}
        self.tp = self.tn = self.fp = self.fn = 0

    @torch.no_grad()
    def update(self, outputs, batch, loss, supervised_mask, num_sensors):
        n = int(supervised_mask.sum())
        if loss is not None:
            self.loss_sum += float(loss.detach()) * n
        self.supervised += n
        valid = batch['mask_reg'].bool()
        known = valid & batch['mask_change'].bool()
        changed = batch['target_change'].squeeze(-1).bool()
        self.valid += int(valid.sum()); self.known += int(known.sum())
        self.changed += int((known & changed).sum())
        if self.task == 'gate_only':
            pred = outputs['change_logits'].squeeze(-1)[known] > 0.
            target = changed[known]
            self.tp += int((pred & target).sum()); self.tn += int((~pred & ~target).sum())
            self.fp += int((pred & ~target).sum()); self.fn += int((~pred & target).sum())
        else:
            last = query_last(batch, num_sensors)
            prediction = outputs['prediction'].squeeze(-1)
            target = batch['target_reg'].squeeze(-1)
            for name, mask in [('all',valid), ('changed',known & changed),
                               ('unchanged',known & ~changed), ('no_history',valid & ~known)]:
                g=self.groups.setdefault(name,dict(n=0,sse=0.,last_sse=0.))
                g['n']+=int(mask.sum())
                g['sse']+=float((prediction[mask]-target[mask]).square().sum())
                g['last_sse']+=float((last.value.squeeze(-1)[mask]-target[mask]).square().sum())

    def result(self):
        mean=self.loss_sum/self.supervised if self.supervised else None
        out=dict(loss=mean,supervised_queries=self.supervised,valid_queries=self.valid,
                 known_history_queries=self.known,changed_queries=self.changed,
                 change_fraction=self.changed/self.known if self.known else None)
        if self.task == 'gate_only':
            out.update(bce=mean,accuracy=(self.tp+self.tn)/self.known if self.known else None,
                       precision=self.tp/max(self.tp+self.fp,1),recall=self.tp/max(self.tp+self.fn,1),
                       f1=2*self.tp/max(2*self.tp+self.fp+self.fn,1),
                       true_negative_rate=self.tn/max(self.tn+self.fp,1),
                       always_unchanged_accuracy=(self.tn+self.fp)/self.known if self.known else None,
                       tp=self.tp,tn=self.tn,fp=self.fp,fn=self.fn,
                       selection_metric='bce',selection_value=mean)
        else:
            gs={k:dict(n=v['n'],nrmse=math.sqrt(v['sse']/v['n']) if v['n'] else None,
                       last_nrmse=math.sqrt(v['last_sse']/v['n']) if v['n'] else None)
                for k,v in self.groups.items()}
            out.update(groups=gs,selection_metric='changed_query_nrmse',
                       selection_value=gs['changed']['nrmse'])
        return out
