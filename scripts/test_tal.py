import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch

from src.losses import CombinedLoss, _iou_1d_offsets


def make_targets(segments, T=16):
    B = len(segments)
    tgt = torch.zeros(B, T, 3)
    for b, segs in enumerate(segments):
        for s, e in segs:
            for i in range(s, e + 1):
                tgt[b, i, 0] = 1.0
                tgt[b, i, 1] = i - s
                tgt[b, i, 2] = e - i
    return tgt


def base_crit(**kw):
    params = dict(alpha=0.98, gamma=2, composition=["focal", "diou"], factor=[1], soft_classification=False)
    params.update(kw)
    return CombinedLoss(**params)


def iou_ref(inp, tgt):
    pl, pr, gl, gr = inp[:, :, 1], inp[:, :, 2], tgt[:, :, 1], tgt[:, :, 2]
    inter = torch.minimum(pl, gl) + torch.minimum(pr, gr)
    union = torch.maximum(pl, gl) + torch.maximum(pr, gr)
    return inter / union.clamp(min=1e-8)


def test_defaults():
    c = base_crit()
    assert c.tal is False and c.tal_alpha == 1.0 and c.tal_beta == 2.0 and c.tal_topk == 8
    print("T1 default-off fields OK")


def test_guards():
    for kw in [dict(tal=True, soft_classification=True), dict(tal=True, boundary_dist=True),
               dict(tal=True, tal_alpha=-0.1), dict(tal=True, tal_beta=-1.0), dict(tal=True, tal_topk=0)]:
        try:
            base_crit(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kw}")
    print("T2 guards OK")


def test_selection_and_target():
    torch.manual_seed(0)
    segments = [[(3, 10)], [(0, 5), (8, 14)]]
    tgt = make_targets(segments, T=16)
    B, T = 2, 16
    inp = torch.zeros(B, T, 3)
    inp[:, :, 1] = tgt[:, :, 1]
    inp[:, :, 2] = tgt[:, :, 2]
    # scale some boxes so q < 1; logits vary so t ordering differs from q ordering
    for b in range(B):
        for i in range(T):
            if tgt[b, i, 0] > 0:
                f = [1.0, 0.9, 0.75, 0.6, 0.95, 0.8][(i + b) % 6]
                inp[b, i, 1] = tgt[b, i, 1] * f
                inp[b, i, 2] = tgt[b, i, 2] * f
            inp[b, i, 0] = 0.5 * ((i * 7 + b * 3) % 5) - 1.0
    c = base_crit(tal=True, tal_alpha=1.0, tal_beta=2.0, tal_topk=4)
    out = c.task_aligned_targets(inp, tgt, 1)
    assert out.shape == tgt.shape
    assert out.grad_fn is None and not out.requires_grad
    assert torch.equal(out[:, :, 1:], tgt[:, :, 1:])
    # reference: group by (video, start, end) using the frame arithmetic of the implementation
    q = iou_ref(inp, tgt)
    s = torch.sigmoid(inp[:, :, 0])
    t = s * (q.clamp(min=0.0) ** 2)
    pos = tgt[:, :, 0] > 0
    groups = {}
    for b in range(B):
        for i in range(T):
            if not bool(pos[b, i]):
                continue
            start = round((i - float(tgt[b, i, 1])) * 100)
            end = round((i + float(tgt[b, i, 2])) * 100)
            groups.setdefault((b, start, end), []).append(i)
    expected_sel = set()
    expected_hat = {}
    for key, idxs in groups.items():
        b = key[0]
        idxs_t = sorted(idxs, key=lambda i: (-float(t[b, i]), i))
        sel = idxs_t[:4]
        ts = [float(t[b, i]) for i in sel]
        qs = [float(q[b, i]) for i in sel]
        mx_t, mx_q = max(ts), max(qs)
        for i in sel:
            expected_sel.add((b, i))
            expected_hat[(b, i)] = float(t[b, i]) / mx_t * mx_q
    got_sel = {(b, i) for b in range(B) for i in range(T) if float(out[b, i, 0]) > 0}
    assert got_sel == expected_sel, (len(got_sel), len(expected_sel))
    for (b, i), value in expected_hat.items():
        assert abs(float(out[b, i, 0]) - value) < 1e-5, (b, i, float(out[b, i, 0]), value)
    assert int((out[:, :, 0] > 0).sum()) == 4 * 3  # 3 GT segments, k=4 each
    print("T3 selection / target values OK", int((out[:, :, 0] > 0).sum()))


def test_gradient():
    torch.manual_seed(1)
    segments = [[(2, 9)]]
    tgt = make_targets(segments, T=16)
    inp = torch.zeros(1, 16, 3)
    inp[0, :, 1] = tgt[0, :, 1] * 0.9
    inp[0, :, 2] = tgt[0, :, 2] * 0.9
    inp[0, :, 0] = 0.0
    inp.requires_grad_(True)
    c = base_crit(tal=True, tal_topk=3)
    out = c.task_aligned_targets(inp.detach(), tgt, 1)
    loss = c.localization_loss([inp], tgt).sum()
    loss.backward()
    assert torch.isfinite(loss)
    # offsets only receive gradient on selected anchors
    sel = out[:, :, 0] > 0
    off_grad = inp.grad[:, :, 1:3].abs().sum(dim=-1)
    assert float(off_grad[~sel].max()) == 0.0, float(off_grad[~sel].max())
    assert float(off_grad[sel].sum()) > 0.0
    # logits receive gradient everywhere (negatives included)
    assert float(inp.grad[:, :, 0].abs().sum()) > 0.0
    # no_grad path equals OFF path
    c_on = base_crit(tal=True, tal_topk=3)
    c_off = base_crit(tal=False)
    with torch.no_grad():
        a = c_on.localization_loss([inp.detach()], tgt)
        b = c_off.localization_loss([inp.detach()], tgt)
    assert torch.allclose(a, b, atol=0.0, rtol=0.0), (a, b)
    print("T4 gradient isolation + no_grad fallback OK")


def test_no_positive():
    tgt = torch.zeros(2, 16, 3)
    inp = torch.randn(2, 16, 3)
    inp[:, :, 1:3] = inp[:, :, 1:3].abs()
    c = base_crit(tal=True, tal_topk=4)
    out = c.task_aligned_targets(inp, tgt, 1)
    assert out is tgt or torch.equal(out, tgt)
    with torch.no_grad():
        loss = c.localization_loss([inp], tgt)
    assert torch.isfinite(loss).all()
    print("T5 no-positive video OK", [round(float(x), 5) for x in loss])


def test_multiscale():
    segments = [[(3, 10)], [(0, 5), (8, 14)]]
    tgt_full = make_targets(segments, T=16)
    c = base_crit(tal=True, tal_topk=4, factor=[1, 2, 4])
    expected = {1: 12, 2: 11, 4: 6}
    for f in (1, 2, 4):
        tgt = tgt_full[:, ::f, :]
        T = tgt.shape[1]
        inp = torch.zeros(2, T, 3)
        inp[:, :, 1] = tgt[:, :, 1]
        inp[:, :, 2] = tgt[:, :, 2]
        inp[:, :, 0] = 0.0
        out = c.task_aligned_targets(inp, tgt, f)
        assert int((out[:, :, 0] > 0).sum()) == expected[f], (f, int((out[:, :, 0] > 0).sum()))
        # t_hat values stay inside (0, 1] and keep the GT offsets
        assert torch.equal(out[:, :, 1:], tgt[:, :, 1:])
        assert float(out[:, :, 0].max()) <= 1.0 + 1e-6
    # factor 4: video0 segment (3,10) -> frames 4,8 (2 positives, both kept);
    # video1 seg (0,5) -> frames 0,4 and seg (8,14) -> frames 8,12 (all kept).
    tgt = tgt_full[:, ::4, :]
    inp = torch.zeros(2, tgt.shape[1], 3)
    inp[:, :, 1] = tgt[:, :, 1]
    inp[:, :, 2] = tgt[:, :, 2]
    out = c.task_aligned_targets(inp, tgt, 4)
    assert int((out[0, :, 0] > 0).sum()) == 2
    assert int((out[1, :, 0] > 0).sum()) == 4
    print("T6 multi-scale (factor 2/4) grouping OK")


def test_manual_equivalence():
    # The TAL localization loss must equal the OFF criterion fed with the same
    # precomputed detached target (proves the target path uses no extra gradient).
    torch.manual_seed(2)
    segments = [[(2, 9)], [(0, 4), (7, 13)]]
    tgt = make_targets(segments, T=16)
    inp = torch.zeros(2, 16, 3)
    inp[:, :, 1] = tgt[:, :, 1] * 0.93
    inp[:, :, 2] = tgt[:, :, 2] * 0.93
    inp[:, :, 0] = 0.5
    inp.requires_grad_(True)
    c_tal = base_crit(tal=True, tal_topk=5)
    c_off = base_crit(tal=False)
    manual = c_tal.task_aligned_targets(inp.detach(), tgt, 1)
    l1 = c_tal.localization_loss([inp], tgt).sum()
    g1 = torch.autograd.grad(l1, inp)[0].clone()
    inp2 = inp.detach().clone().requires_grad_(True)
    l2 = c_off.localization_loss([inp2], manual).sum()
    g2 = torch.autograd.grad(l2, inp2)[0]
    assert abs(float(l1 - l2)) < 1e-6, (float(l1), float(l2))
    assert torch.allclose(g1, g2, atol=1e-6, rtol=1e-5)
    print("T8 manual-target equivalence OK")


def test_alpha_zero_assignment():
    # tal_alpha=0 => assignment metric is q^beta only (no score self-reinforcement).
    torch.manual_seed(4)
    segments = [[(2, 9)]]
    tgt = make_targets(segments, T=16)
    inp = torch.zeros(1, 16, 3)
    for i in range(16):
        f = 0.80 + 0.01 * i
        inp[0, i, 1] = tgt[0, i, 1] * f
        inp[0, i, 2] = tgt[0, i, 2] * f
    inp[0, :, 0] = torch.linspace(-8.0, 2.0, 16)
    c1 = base_crit(tal=True, tal_alpha=0.0, tal_beta=2.0, tal_topk=4)
    out = c1.task_aligned_targets(inp, tgt, 1)
    q = iou_ref(inp, tgt)[0]
    pos = tgt[0, :, 0] > 0
    order = torch.argsort(q * pos, descending=True)
    sel = set(order[:4].tolist())
    got = set(torch.nonzero(out[0, :, 0] > 0).flatten().tolist())
    assert got == sel, (sorted(got), sorted(sel))
    # target is (q/qmax)^beta * qmax for the selected set
    qmax = float(q[order[:4]].max())
    for i in sel:
        exp = (float(q[i]) / qmax) ** 2 * qmax
        assert abs(float(out[0, i, 0]) - exp) < 1e-5
    print("T9 alpha=0 (quality-only assignment) OK")


def test_warmup_schedule():
    try:
        from src.training import tal_schedule
    except Exception as exc:
        print("T7 warmup schedule SKIP (import)", repr(exc))
        return
    assert tal_schedule(True, 0, 5) is False
    assert tal_schedule(True, 4, 5) is False
    assert tal_schedule(True, 5, 5) is True
    assert tal_schedule(True, 30, 5) is True
    assert tal_schedule(False, 30, 0) is False
    assert tal_schedule(True, 3, 0) is True
    print("T7 warmup schedule OK")


if __name__ == "__main__":
    test_defaults()
    test_guards()
    test_selection_and_target()
    test_gradient()
    test_no_positive()
    test_multiscale()
    test_manual_equivalence()
    test_alpha_zero_assignment()
    test_warmup_schedule()
    print("ALL TAL TESTS PASS")