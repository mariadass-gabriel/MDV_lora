"""Tests unitaires de la famille uCBOpt et de D : 0 < theta < c, aucun NaN, protections actives, cas jouet."""
import math

import pytest
import torch

from src.optim import UCBOpt, UCBOptAdapt, UCBOptDiag, UCBOptSC, theta_ratio_stats


def quad_problem(seed=0, d=50):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(d, d, generator=g)
    H = A @ A.T / d + 0.1 * torch.eye(d)
    b = torch.randn(d, generator=g)
    w = torch.nn.Parameter(torch.randn(d, generator=g))
    def loss(noise=0.0):
        n = noise * torch.randn(d)
        return 0.5 * w @ H @ w - b @ w + (n * w).sum()
    return w, loss, H, b


def run(opt_cls, steps=300, **kw):
    w, loss, H, b = quad_problem()
    opt = opt_cls([w], **kw)
    for _ in range(steps):
        opt.zero_grad()
        l = loss(0.01)
        l.backward()
        opt.step()
    assert torch.isfinite(w).all()
    return w, opt, H, b


def test_d_theta_between_zero_and_c():
    w, opt, H, b = run(UCBOptSC, lr=0.1, kappa=1e-2, hess_init=1e-3)
    st = opt.state[w]
    c = st["h"] + 1e-3
    vt = st["vt"]
    assert (vt > 0).all() and (vt < c).all()
    r = (vt / c)
    assert 0 < float(r.min()) and float(r.max()) < 1


@pytest.mark.parametrize("kappa", [1e-6, 1e-4, 1e-2, 1.0, 1e2])
def test_d_no_nan_over_kappa_range(kappa):
    w, opt, H, b = run(UCBOptSC, steps=100, lr=0.05, kappa=kappa)
    st = opt.state[w]
    assert torch.isfinite(st["vt"]).all() and (st["vt"] > 0).all()


def test_d_closed_form_satisfies_equation():
    gam = torch.tensor([1e-3, 1e-2, 1.0, 10.0])
    c = torch.tensor([1e-3, 1e-3, 1e-2, 0.5])
    kap = 0.3
    thp = UCBOptSC._theta_plus(gam, c, kap, "closed")
    assert torch.allclose(kap * (thp - c) ** 2, gam ** 2 * thp, rtol=1e-4)
    thp_s = UCBOptSC._theta_plus(gam, c, kap, "secant")
    assert torch.allclose(thp, thp_s, rtol=2e-2)


def test_d_theta_below_c_by_construction():
    gam = torch.rand(1000) * 5 + 1e-8
    c = torch.rand(1000) * 1e-1 + 1e-6
    for kap in [1e-5, 1e-2, 10.0]:
        thp = UCBOptSC._theta_plus(gam, c, kap, "closed")
        vt = c * c / thp
        assert (vt > 0).all() and (vt < c).all() and (thp >= c).all()


def test_d_protections_active():
    w = torch.nn.Parameter(torch.ones(20))
    opt = UCBOptSC([w], lr=1e6, kappa=1.0, hess_init=1e-3)
    w.grad = torch.full((20,), 1e6)
    before = w.detach().clone()
    opt.step()
    assert torch.isfinite(w).all()
    assert opt.stats["frac_clip"] > 0 or opt.stats["frac_tensor_cap"] > 0
    assert opt.stats["frac_tensor_cap"] == 1.0 or opt.stats["global_cap"] == 1.0
    assert float((w - before).norm()) <= 1.0 + 1e-5  # norme globale 1


def test_d_ablations_run():
    for mode in ["shuffle", "const_layer"]:
        w, opt, H, b = run(UCBOptSC, steps=50, lr=0.05, kappa=1e-2, theta_mode=mode)
        assert torch.isfinite(opt.state[w]["vt"]).all()


def test_d_ivon_curvature_runs():
    w, loss, H, b = quad_problem()
    opt = UCBOptSC([w], lr=0.05, kappa=1e-2, curv="ivon", ess=100.0)
    for _ in range(50):
        opt.zero_grad()
        with opt.sampled_params(train=True):
            loss(0.01).backward()
        opt.step()
    assert torch.isfinite(w).all() and torch.isfinite(opt.state[w]["h"]).all()


def test_ucbopt_matches_algorithm1_by_hand():
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opt = UCBOpt([w], lr=0.1, delta=0.1, theta=0.05, hess_init=0.5, beta1=0.9, beta2=0.99, rescale_lr=False)
    g = torch.tensor([0.3, -0.4])
    w.grad = g.clone()
    w0 = w.detach().clone()
    opt.step()
    m = 0.1 * g
    h = 0.99 * 0.5 + 0.01 * g * g
    mbar = m / (1 - 0.9)
    exp = w0 - 0.1 * (mbar + 0.1 * w0) / (h + 0.1 - 0.05)
    assert torch.allclose(w.detach(), exp, atol=1e-6)


def test_ucbopt_adapt_matches_algorithm_by_hand():
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    opt = UCBOptAdapt([w], lr=0.1, delta=0.1, gamma=0.9, beta3=1.001, hess_init=0.5, beta1=0.9, beta2=0.99, rescale_lr=False)
    g = torch.tensor([0.3, -0.4])
    w.grad = g.clone()
    w0 = w.detach().clone()
    opt.step()
    h = 0.99 * 0.5 + 0.01 * g * g
    ht = h + 0.1
    c = torch.minimum(torch.full_like(ht, float("inf")), ht)  # c0 = +inf
    mbar = 0.1 * g / 0.1
    exp = w0 - 0.1 * (mbar + 0.1 * w0) / (ht - 0.9 * c)
    assert torch.allclose(w.detach(), exp, atol=1e-6)
    # c croît au plus de beta3 par pas et reste <= h~ : le dénominateur reste >= (1-gamma) h~ > 0
    for _ in range(20):
        w.grad = g.clone()
        opt.step()
    st = opt.state[w]
    assert (st["c"] <= st["h"] + 0.1 + 1e-9).all()
    assert ((st["h"] + 0.1 - st["vt"]) > 0).all()


def test_diag_cap_bounds():
    w, opt, H, b = run(UCBOptDiag, steps=100, lr=0.05)
    st = opt.state[w]
    hd = st["h"] + 1e-3
    assert (st["vt"] >= 0.1 * hd * (1 - 1e-5)).all() and (st["vt"] <= 0.9 * hd * (1 + 1e-5)).all()
    for mode, ratio in (("cap_hi", 0.9), ("cap_lo", 0.1)):  # ablation « cap seul » : theta fixé à la borne
        w2, opt2, _, _ = run(UCBOptDiag, steps=100, lr=0.05, mode=mode)
        assert torch.isfinite(w2).all()
        st2 = opt2.state[w2]
        assert torch.allclose(st2["vt"] / (st2["h"] + 1e-3), torch.full_like(w2, ratio), rtol=1e-5)


def test_quadratic_converges_roughly():
    for cls, kw in [(UCBOpt, dict(lr=0.5, theta=1e-4)), (UCBOptAdapt, dict(lr=0.5)), (UCBOptSC, dict(lr=0.05, kappa=1e-2)), (UCBOptDiag, dict(lr=0.5))]:
        w, opt, H, b = run(cls, steps=400, **kw)
        wstar = torch.linalg.solve(H, b)
        w0 = quad_problem()[0].detach()
        assert float((w.detach() - wstar).norm()) < float((w0 - wstar).norm()), cls.__name__


def test_theta_ratio_stats_keys():
    w, opt, H, b = run(UCBOptSC, steps=20, lr=0.05, kappa=1e-2)
    s = theta_ratio_stats(opt)
    assert 0 <= s["frac_outside"] <= 1 and s["p05"] <= s["p50"] <= s["p95"]


@pytest.mark.parametrize("mode", ["shuffle", "const_layer"])
def test_d_ablations_keep_theta_below_c(mode):
    # gradients d'échelles très différentes : sans borne, un theta permuté dépasserait c sur les petites coordonnées
    w = torch.nn.Parameter(torch.ones(200))
    opt = UCBOptSC([w], lr=1e-3, kappa=1.0, hess_init=1e-4, delta=1e-4, theta_mode=mode)
    scale = torch.cat([torch.full((100,), 1.0), torch.full((100,), 1e-4)])
    for _ in range(30):
        w.grad = scale.clone()
        opt.step()
        c = opt.state[w]["h"] + 1e-4
        assert (opt.state[w]["vt"] > 0).all() and (opt.state[w]["vt"] < c).all()
    assert (opt.prec_flat() > 1e-8).all()


def test_flat_vectors_follow_model_order():
    # D : un groupe pour les A, un pour les B ; les vecteurs exportés doivent suivre l'ordre A0, B0, A1, B1 des poids
    ps = [torch.nn.Parameter(torch.ones(n)) for n in (3, 5, 4, 2)]  # A0, B0, A1, B1
    opt = UCBOptSC([dict(params=[ps[0], ps[2]]), dict(params=[ps[1], ps[3]])], lr=1e-3, kappa=1.0)
    opt.flat_order = ps
    for i, p in enumerate(ps):
        p.grad = torch.full_like(p, 10.0 ** (-i))
    opt.step()
    for key, vec in (("vt", opt.vartheta_flat()), ("h", opt.curvature_flat() - 1e-3)):
        parts = torch.split(vec, [3, 5, 4, 2])
        for p, v in zip(ps, parts):
            assert torch.allclose(v, opt.state[p][key], atol=1e-7), key
