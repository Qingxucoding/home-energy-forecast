import sys
from pathlib import Path
import numpy as np
import pytest
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from topic7_energy.action6_neural import SmallLSTM,state_digest

def test_shape_and_same_seed_initialization():
    torch.manual_seed(17);a=SmallLSTM(32);torch.manual_seed(17);b=SmallLSTM(32)
    assert state_digest(a)==state_digest(b) and sum(p.numel() for p in a.parameters())==sum(p.numel() for p in b.parameters())
    assert a(torch.zeros(2,168,1)).shape==(2,24)

@pytest.mark.parametrize('shape',[(2,167,1),(2,168),(2,168,2)])
def test_shape_guard(shape):
    with pytest.raises(ValueError):SmallLSTM(32)(torch.zeros(*shape))

def test_safe_cpu_state_reload(tmp_path):
    torch.manual_seed(17);a=SmallLSTM(32).eval();x=torch.ones(2,168,1);p=a(x).detach();path=tmp_path/'state.pt';torch.save(a.state_dict(),path)
    b=SmallLSTM(32);b.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));b.eval()
    torch.testing.assert_close(p,b(x).detach(),rtol=0,atol=0)

def test_synthetic_cpu_gradient_update_is_finite():
    torch.manual_seed(17);a=SmallLSTM(32);before=state_digest(a);opt=torch.optim.Adam(a.parameters(),lr=0.001)
    loss=torch.nn.functional.l1_loss(a(torch.ones(2,168,1)),torch.zeros(2,24));loss.backward();norm=torch.nn.utils.clip_grad_norm_(a.parameters(),1.0);opt.step()
    assert torch.isfinite(loss) and torch.isfinite(norm) and before!=state_digest(a)
