import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_posttraining as run


def test_frozen_real_critic_keeps_candidate_gradient_and_ignores_padding():
    torch.manual_seed(21)
    d = run.ConditionalSequenceDiscriminator(torch.randn(3, 8), hidden=8,
        nhead=2, num_layers=1, ff_dim=16, dropout=0.0)
    d.eval().requires_grad_(False)
    b = dict(anchor_time=torch.tensor([10., 20.],dtype=torch.float64),
        context_sensor=torch.tensor([[0,1,2],[0,1,2]]),
        context_value=torch.randn(2,3,1),context_time=torch.tensor([[7.,8.,9.],[17.,18.,19.]]),
        context_mask=torch.tensor([[True,False,False],[False,False,False]]),
        query_sensor=torch.tensor([[0,1],[1,2]]),query_time=torch.tensor([[11.,12.],[21.,22.]]),
        query_mask=torch.tensor([[False,True],[False,False]]),
        mask_reg=torch.tensor([[True,False],[True,True]]),target_reg=torch.randn(2,2,1))
    y=torch.randn(2,2,1,requires_grad=True)
    before=run.tensor_hash(d)
    logits=d(b,y).reshape(-1)
    F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits)).backward()
    assert torch.isfinite(y.grad).all() and y.grad.abs().sum()>0
    assert y.grad[0,1].abs().sum()==0
    assert all(p.grad is None for p in d.parameters())
    assert run.tensor_hash(d)==before


def test_accumulation_weights_variable_query_counts_like_one_full_batch():
    w=torch.tensor(0.7,requires_grad=True)
    xs=[torch.tensor([1.,2.]),torch.tensor([3.,4.,5.,6.,7.])]
    ys=[torch.tensor([0.,1.]),torch.tensor([1.,0.,2.,1.,3.])]
    total=sum(x.numel() for x in xs)
    for x,y in zip(xs,ys): ((w*x-y).square().sum()/total).backward()
    accumulated=w.grad.clone();w.grad=None
    (w*torch.cat(xs)-torch.cat(ys)).square().mean().backward()
    torch.testing.assert_close(accumulated,w.grad)


def test_nonimproving_finetuning_preserves_step_zero():
    best=1.0932;step=0
    for i,v in enumerate([1.11,float('nan'),1.0932,1.2],1):
        if run.choose_best(best,v): best,step=v,i
    assert step==0
    assert run.choose_best(best,1.08)
