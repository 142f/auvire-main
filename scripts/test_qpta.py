import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from src.losses import CombinedLoss

def make_targets(segments, T=16):
    B=len(segments); tgt=torch.zeros(B,T,3)
    for b,segs in enumerate(segments):
        for s,e in segs:
            for i in range(s,e+1):
                tgt[b,i,0]=1.0; tgt[b,i,1]=i-s; tgt[b,i,2]=e-i
    return tgt

def base_crit(**kw):
    p=dict(alpha=0.98,gamma=2,composition=['focal','diou'],factor=[1],soft_classification=False)
    p.update(kw); return CombinedLoss(**p)

def iou_ref(inp,tgt):
    inter=torch.minimum(inp[:,:,1],tgt[:,:,1])+torch.minimum(inp[:,:,2],tgt[:,:,2])
    union=torch.maximum(inp[:,:,1],tgt[:,:,1])+torch.maximum(inp[:,:,2],tgt[:,:,2])
    return inter/union.clamp(min=1e-8)

def scenario(T=16):
    # single GT segment 2..9; frame 6 is wrong-scored but geometrically perfect
    tgt=make_targets([[(2,9)]],T)
    inp=torch.zeros(1,T,3); inp[:,:,1]=tgt[:,:,1]*0.8; inp[:,:,2]=tgt[:,:,2]*0.8
    inp[0,6,1]=tgt[0,6,1]*0.95+0.05; inp[0,6,2]=tgt[0,6,2]*0.95
    inp[0,:,0]=-8.0
    inp[0,2:6,0]=torch.tensor([1.0,1.5,2.0,2.5]); inp[0,7:10,0]=torch.tensor([0.5,1.2,2.2])
    inp[0,6,0]=-10.0
    return inp,tgt

def test_defaults():
    c=base_crit(); assert c.tal is False and c.tal_qpta is False
    c2=base_crit(qpta=True); assert c2.tal is True and c2.tal_qpta is True
    print('T1 default-off / qpta master flags OK')

def test_guards():
    for kw in [dict(qpta=True,tal=True),dict(qpta=True,soft_classification=True),dict(qpta=True,boundary_dist=True)]:
        try: base_crit(**kw)
        except ValueError: pass
        else: raise AssertionError('expected ValueError for %r'%(kw,))
    c=base_crit(tal=True); assert c.tal_qpta is False
    print('T2 guards OK')

def test_protection_and_targets():
    torch.manual_seed(0)
    inp,tgt=scenario(); k=3
    off=base_crit(qpta=False,tal=True,tal_topk=k)
    on=base_crit(qpta=True,tal_topk=k)
    out_off=off.task_aligned_targets(inp,tgt,1)
    out=on.task_aligned_targets(inp,tgt,1)
    q=iou_ref(inp,tgt); s=torch.sigmoid(inp[:,:,0]); t=s*(q.clamp(min=0)**2)
    pos=tgt[:,:,0]>0
    idx=[i for i in range(16) if bool(pos[0,i])]
    ranked=sorted(idx,key=lambda i:(-float(t[0,i]),i))
    top=set(ranked[:k]); protect=max(idx,key=lambda i:float(q[0,i]))
    assert protect==6 and protect not in top, (protect,top,float(q[0,6]),float(t[0,6]))
    sel=top|{protect}
    got=set(torch.nonzero(out[0,:,0]>0).flatten().tolist())
    assert got==sel,(sorted(got),sorted(sel))
    got_off=set(torch.nonzero(out_off[0,:,0]>0).flatten().tolist())
    assert got_off==top and float(out_off[0,6,0])==0.0
    assert torch.equal(out[:,:,1:],tgt[:,:,1:])
    max_t=max(float(t[0,i]) for i in sel); max_q=max(float(q[0,i]) for i in sel)
    for i in sel:
        exp=float(q[0,i]) if i==protect else float(t[0,i])/max_t*max_q
        assert abs(float(out[0,i,0])-exp)<1e-5,(i,float(out[0,i,0]),exp)
    assert abs(float(out[0,protect,0])-float(q[0,protect]))<1e-5
    print('T3 protection + target OK sel=%s target_protect=%.5f'%(sorted(sel),float(out[0,protect,0])))

def test_gradients():
    inp,tgt=scenario(); inp.requires_grad_(True)
    on=base_crit(qpta=True,tal_topk=3)
    out=on.task_aligned_targets(inp.detach(),tgt,1)
    loss=on.localization_loss([inp],tgt).sum(); loss.backward()
    assert torch.isfinite(loss)
    sel=set(torch.nonzero(out[0,:,0]>0).flatten().tolist())
    offgrad=inp.grad[:,:,1:3].abs().sum(-1)
    assert float(offgrad[0,6])>0.0, float(offgrad[0,6])
    for i in range(16):
        if i not in sel: assert float(offgrad[0,i])==0.0,(i,float(offgrad[0,i]))
    assert float(inp.grad[:,:,0].abs().sum())>0.0
    print('T4 gradient: protected offset receives grad, unselected do not OK')

def test_no_grad_fallback():
    torch.manual_seed(2); inp,tgt=scenario(); inp.requires_grad_(True)
    on=base_crit(qpta=True,tal_topk=3); off=base_crit(qpta=False)
    with torch.no_grad():
        a=on.localization_loss([inp],tgt); b=off.localization_loss([inp],tgt)
    assert torch.equal(a,b),(a,b)
    with torch.no_grad(): assert torch.equal(on.focal(inp,tgt),off.focal(inp,tgt))
    print('T5 no_grad fallback bit-identical OK')

def test_no_positive():
    tgt=torch.zeros(2,16,3); inp=torch.randn(2,16,3); inp[:,:,1:3]=inp[:,:,1:3].abs()
    on=base_crit(qpta=True,tal_topk=3)
    out=on.task_aligned_targets(inp,tgt,1)
    assert torch.equal(out,tgt)
    loss=on.localization_loss([inp],tgt); assert torch.isfinite(loss).all()
    print('T6 no-positive OK')

def test_multiscale_and_ties():
    # two segments, scale factor 2/4, q max ties should keep at least argmax anchors
    torch.manual_seed(3)
    tgt=make_targets([[(3,10)],[(0,5),(8,14)]],16)
    on=base_crit(qpta=True,tal_topk=2,factor=[1,2,4])
    for f in (1,2,4):
        t=tgt[:,::f,:]; inp=torch.zeros(2,t.shape[1],3); inp[:,:,1]=t[:,:,1]; inp[:,:,2]=t[:,:,2]; inp[:,:,0]=-2.0
        out=on.task_aligned_targets(inp,t,f)
        assert out.shape==t.shape and torch.equal(out[:,:,1:],t[:,:,1:])
        assert float(out[:,:,0].max())<=1.0+1e-6
        # every GT segment has positives and every q=1 anchor protected
        pos=t[:,:,0]>0
        for b in range(2):
            for key in set((int(t[b,i,1]*100),int(t[b,i,2]*100)) for i in range(t.shape[1]) if bool(pos[b,i])):
                ids=[i for i in range(t.shape[1]) if bool(pos[b,i]) and (int(t[b,i,1]*100),int(t[b,i,2]*100))==key]
                assert any(float(out[b,i,0])>0 for i in ids)
    print('T7 multi-scale/no-empty-segment OK')

if __name__=='__main__':
    test_defaults(); test_guards(); test_protection_and_targets(); test_gradients(); test_no_grad_fallback(); test_no_positive(); test_multiscale_and_ties()
    print('ALL QPTA TESTS PASS')
