from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from casas.last_prediction import query_last


def test_latest_time_ties_padding_and_device_fallback():
    b = dict(context_value=torch.tensor([[[2.],[20.],[3.],[4.],[99.]]]),
             context_sensor=torch.tensor([[0,1,0,0,-1]]),
             context_time=torch.tensor([[5.,9.,5.,4.,999.]]),
             context_mask=torch.tensor([[False,False,False,False,True]]),
             query_sensor=torch.tensor([[0,1,2,-1]]),
             query_mask=torch.tensor([[False,False,False,True]]))
    out = query_last(b,3)
    torch.testing.assert_close(out.value,torch.tensor([[[3.],[20.],[0.],[0.]]]))
    assert out.has_history.tolist() == [[True,True,False,False]]
    assert out.context_index.tolist() == [[2,1,-1,-1]]
    b['target_reg'] = torch.full((1,4,1),1e9)
    b['query_time'] = torch.full((1,4),1e9)
    changed = query_last(b,3)
    for a,c in zip(out,changed):torch.testing.assert_close(a,c)


def test_no_cross_sample_history_and_empty_context():
    b=dict(context_value=torch.tensor([[[2.],[8.]], [[20.],[80.]]]),
           context_sensor=torch.tensor([[0,0],[0,0]]),
           context_time=torch.tensor([[1.,2.],[1.,2.]]),
           context_mask=torch.tensor([[False,False],[True,True]]),
           query_sensor=torch.tensor([[0],[0]]))
    out=query_last(b,1)
    torch.testing.assert_close(out.value,torch.tensor([[[8.]],[[0.]]]))
    for k in ['context_value','context_sensor','context_time','context_mask']:
        b[k]=b[k][:,:0]
    out=query_last(b,1)
    assert not out.has_history.any() and not out.value.any()
