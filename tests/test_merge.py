import torch

from src.merge import importance, weighted_merge, ties_merge


class FakeP:
    def __init__(self, n):
        self._n = n

    def numel(self):
        return self._n


def st(n=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    return dict(theta=torch.randn(n, generator=g), c=torch.rand(n, generator=g) + 0.1, vt=torch.rand(n, generator=g) * 0.05 + 0.01, fisher=torch.rand(n, generator=g))


def test_importance_normalised_and_positive():
    s = st()
    for k in ["none", "uniform", "c", "vartheta", "sqrt", "fisher", "shuffle"]:
        w = importance(k, s, [FakeP(50), FakeP(50)], 0)
        assert abs(float(w.mean()) - 1) < 1e-5 and (w >= 0).all()


def test_shuffle_preserves_multiset_per_tensor():
    s = st()
    w = importance("shuffle", s, [FakeP(50), FakeP(50)], 0)
    v = importance("vartheta", s, [FakeP(50), FakeP(50)], 0)
    assert torch.allclose(w[:50].sort().values, v[:50].sort().values, atol=1e-6)
    assert not torch.allclose(w, v)


def test_weighted_merge_uniform_is_mean():
    a, b = torch.randn(10), torch.randn(10)
    m = weighted_merge([a, b], [torch.ones(10), torch.ones(10)])
    assert torch.allclose(m, (a + b) / 2, atol=1e-6)


def test_weighted_merge_follows_weights():
    a, b = torch.zeros(4), torch.ones(4)
    m = weighted_merge([a, b], [torch.tensor([1., 1, 0, 0]), torch.tensor([1., 1, 1, 1])])
    assert torch.allclose(m, torch.tensor([0.5, 0.5, 1, 1]))


def test_ties_sign_election():
    th0 = torch.zeros(5)
    a = torch.tensor([1., -1, 0.1, 0.0, 2])
    b = torch.tensor([1., 1, -0.1, 0.0, -2])
    m = ties_merge([a, b], th0, trim=1.0)
    assert float(m[0]) == 1.0 and torch.isfinite(m).all()
