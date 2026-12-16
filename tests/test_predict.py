"""Jacobiennes par exemple, prédictif linéarisé, quantification, métriques."""
import numpy as np
import pytest
import torch

from src.data import train_subset, collate
from src.model import LoraLM, DEVICE, flat, assign_flat
from src import predict as P


@pytest.fixture(scope="module")
def setup():
    m = LoraLM(base_dtype=torch.float32, seed=900)
    # B non nul pour avoir des gradients sur A
    with torch.no_grad():
        for mod in m.lora_modules():
            mod.B.normal_(0, 0.02)
    ex = train_subset("obqa", 8, 900)
    return m, ex


def test_per_example_grads_match_autograd(setup):
    m, ex = setup
    idx = [0, 1, 2]
    for idx_b, z, G in P.jac_batches(m, ex.subset(idx), bs=3):
        k = 1
        j = 0
        sub = ex.subset(idx)
        ids, mask, lens, y, K = collate(sub, [idx_b[j]], DEVICE)
        z1 = m.logits(ids, mask, lens, K)
        d = z1[0, k] - z1[0, 0]
        grads = torch.autograd.grad(d, m.lora_params())
        ref = torch.cat([g.flatten() for g in grads])
        assert torch.allclose(G[j, k - 1].cpu(), ref.cpu(), rtol=2e-3, atol=2e-5)
        break


def test_linearization_matches_finite_difference(setup):
    m, ex = setup
    sub = ex.subset([0, 1, 2, 3])
    mu0, _, G = P.lin_collect(m, sub, None, keep_G=True)
    ps = m.lora_params()
    theta = flat(ps).clone()
    g = torch.Generator().manual_seed(0)
    v = torch.randn(theta.numel(), generator=g).to(theta.device) * 1e-4
    assign_flat(ps, theta + v)
    mu1, _, _ = P.lin_collect(m, sub, None)
    assign_flat(ps, theta)
    pred = mu0[:, 1:4] - mu0[:, :1] + torch.einsum("nkp,p->nk", G, v.cpu())
    true = mu1[:, 1:4] - mu1[:, :1]
    assert torch.allclose(pred, true, atol=2e-3, rtol=0.05)


def test_cov_psd_and_probs_normalised(setup):
    m, ex = setup
    sub = ex.subset(list(range(6)))
    n = sum(p.numel() for p in m.lora_params())
    mu, C, _ = P.lin_collect(m, sub, torch.full((n,), 1e-3, device=DEVICE))
    assert (torch.linalg.eigvalsh(C.double()) > -1e-9).all()
    p = P.sample_probs(mu, C, sub.K, 1.0, 1.0)
    assert torch.allclose(p.sum(1), torch.ones(6), atol=1e-5)
    p0 = P.sample_probs(mu, C, sub.K, 0.0, 1.0)
    assert torch.allclose(p0, torch.softmax(mu.masked_fill(torch.arange(4)[None] >= sub.K[:, None], -1e9), 1), atol=1e-6)


def test_variance_widens_predictive(setup):
    m, ex = setup
    sub = ex.subset(list(range(6)))
    n = sum(p.numel() for p in m.lora_params())
    mu, C, _ = P.lin_collect(m, sub, torch.full((n,), 1e-1, device=DEVICE))
    conf0 = P.sample_probs(mu, C, sub.K, 0.0, 1.0).max(1).values
    conf1 = P.sample_probs(mu, C, sub.K, 100.0, 1.0).max(1).values
    assert float(conf1.mean()) <= float(conf0.mean()) + 1e-6


def test_quantization_bounded_error():
    v = torch.randn(1000)
    q = P.quantize_4bit(v)
    assert q.shape == v.shape
    assert float((q - v).abs().max()) <= float(v.abs().max()) / 7 / 2 + 1e-6
    assert len(torch.unique(q[:64])) <= 16


def test_metrics_basic():
    p = torch.tensor([[0.9, 0.1, 0, 0], [0.2, 0.8, 0, 0], [0.5, 0.5, 0, 0]])
    y = torch.tensor([0, 1, 0])
    assert abs(P.nll(p, y) + (np.log(0.9) + np.log(0.8) + np.log(0.5)) / 3) < 1e-5
    assert P.ece(p, y) >= 0
    # un score parfait donne un AURC minimal
    err = np.array([0, 0, 1, 1.0])
    assert P.aurc(np.array([4, 3, 2, 1.0]), err) < P.aurc(np.array([1, 2, 3, 4.0]), err)
