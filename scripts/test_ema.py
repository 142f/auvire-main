import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from src.model_ema import ModelEMA
from src.config import load_default

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.register_buffer('float_buf', torch.tensor([1.5, -2.0]))
        self.register_buffer('int_buf', torch.tensor(3, dtype=torch.long))

def test_defaults():
    for ds in ('lavdf', 'avdeepfake1m'):
        c = load_default(ds)
        assert c.get('ema') is False and c.get('ema_decay') == 0.999, c.get('ema')
    print('T1 defaults OFF for both datasets (ema=False, decay=0.999) OK')

def test_init():
    torch.manual_seed(0)
    m = Toy(); ema = ModelEMA(m, 0.9)
    assert ema.module is not m and ema.module.training is False
    assert ema.module._auvire_ema is True
    assert all(p.requires_grad is False for p in ema.module.parameters())
    for k, v in m.state_dict().items():
        assert torch.equal(v, ema.state_dict()[k]), k
    print('T2 init deep copy / eval / no-grad / exact state OK')

def test_update():
    torch.manual_seed(1)
    m = Toy(); ema = ModelEMA(m, 0.9)
    old = {k: v.detach().clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        m.linear.weight.add_(1.0); m.linear.bias.add_(2.0)
        m.float_buf.add_(4.0); m.int_buf.add_(5)
    new = {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.train(); ema.update(m)
    assert ema.updates == 1
    for k, sh in ema.state_dict().items():
        if sh.is_floating_point():
            exp = 0.9 * old[k] + 0.1 * new[k]
            assert torch.allclose(sh, exp, atol=1e-6), (k, (sh-exp).abs().max())
        else:
            assert torch.equal(sh, new[k]), k
    print('T3 one update: float decay 0.9 / integer buffer exact copy OK')

def test_guards_and_aliasing():
    m = Toy(); ema = ModelEMA(m, 0.9)
    m.eval(); before = {k: v.clone() for k, v in ema.state_dict().items()}; ema.update(m)
    assert ema.updates == 0 and all(torch.equal(before[k], v) for k, v in ema.state_dict().items())
    m.train(); ema.update(m); assert ema.updates == 1
    with torch.no_grad(): ema.module.linear.weight.add_(100.0)
    assert not torch.allclose(ema.module.linear.weight, m.linear.weight)
    for bad in (0.0, 1.0, -0.1, 1.1):
        try: ModelEMA(Toy(), bad)
        except ValueError: pass
        else: raise AssertionError('expected ValueError for decay %r' % bad)
    print('T4 non-train update ignored / no aliasing / invalid decay rejected OK')

def test_multiple_steps_foreach():
    torch.manual_seed(2)
    m = Toy(); ema = ModelEMA(m, 0.999)
    old = {k: v.detach().clone() for k, v in ema.state_dict().items()}
    with torch.no_grad(): m.linear.weight.add_(0.5); m.float_buf.mul_(2.0)
    m.train(); ema.update(m)
    for k, sh in ema.state_dict().items():
        if sh.is_floating_point():
            live = m.state_dict()[k]; exp = 0.999 * old[k] + 0.001 * live
            assert torch.allclose(sh, exp, atol=1e-6), k
    assert all(k in ema.state_dict() for k in m.state_dict())
    assert ema.decay == 0.999
    print('T5 decay 0.999 / foreach state complete OK')

if __name__ == '__main__':
    test_defaults(); test_init(); test_update(); test_guards_and_aliasing(); test_multiple_steps_foreach()
    print('ALL EMA TESTS PASS')
