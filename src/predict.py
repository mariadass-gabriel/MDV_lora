"""Prédictif linéarisé (Jacobiennes par exemple en lot), Laplace diagonal, quantification 4 bits, métriques."""
from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .data import Examples, collate
from .model import LoraLM, DEVICE, flat, assign_flat

S_GRID = [0.0] + [10.0 ** k for k in range(-10, 4)]
T_GRID = np.geomspace(0.25, 8.0, 41)


def jac_batches(model: LoraLM, ex: Examples, bs: int = 16):
    """Génère (idx, z (n,4) masqué, G (n, Kmax-1, P)) avec G[:, k-1] = grad de (z_k - z_0) par exemple."""
    order = sorted(range(len(ex)), key=lambda i: len(ex.ids[i]))
    mods = model.lora_modules()
    Kmax = int(ex.K.max())
    model.set_record(True)
    try:
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            ids, mask, lens, y, K = collate(ex, idx, DEVICE)
            z = model.logits(ids, mask, lens, K)
            os_ = [m.rec[2] for m in mods]
            Gs = []
            for k in range(1, Kmax):
                d = (z[:, k] - z[:, 0]).sum()
                grads = torch.autograd.grad(d, os_, retain_graph=(k < Kmax - 1))
                parts = []
                for m, go in zip(mods, grads):
                    gA, gB = m.per_example_grads(go)
                    parts += [gA, gB]
                Gs.append(torch.cat(parts, dim=1))
            G = torch.stack(Gs, dim=1) if Gs else torch.zeros(len(idx), 0, 1, device=DEVICE)
            yield idx, z.detach(), G
            del z, os_, Gs, G
    finally:
        model.set_record(False)


def cov_from_G(G: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """C[n,k,l] = sum_p sigma_p G[n,k,p] G[n,l,p]."""
    Gs = G * sigma[None, None, :]
    return torch.einsum("nkp,nlp->nkl", Gs, G)


def lin_collect(model: LoraLM, ex: Examples, sigma: torch.Tensor | None, keep_G: bool = False, bs: int = 16):
    """mu (N,4) et, si sigma est donné, C (N,Kmax-1,Kmax-1) ; keep_G renvoie aussi G (CPU, float32)."""
    N = len(ex)
    Kmax = int(ex.K.max())
    mu = torch.zeros(N, 4)
    C = torch.zeros(N, max(Kmax - 1, 1), max(Kmax - 1, 1)) if sigma is not None else None
    Gall = None
    for idx, z, G in jac_batches(model, ex, bs):
        mu[idx] = z.cpu()
        if sigma is not None:
            C[idx] = cov_from_G(G, sigma).cpu()
        if keep_G:
            if Gall is None:
                Gall = torch.zeros(N, G.shape[1], G.shape[2])
            Gall[idx] = G.cpu()
    return mu, C, Gall


def fisher_diag(model: LoraLM, ex: Examples, bs: int = 16) -> torch.Tensor:
    """Diagonale du GGN exact somme sur les exemples : sum_n sum_kl G_k H_kl G_l (H = diag(p) - pp^T sur d_k = z_k - z_0)."""
    P = sum(p.numel() for p in model.lora_params())
    F = torch.zeros(P, device=DEVICE)
    for idx, z, G in jac_batches(model, ex, bs):
        Kmax = G.shape[1] + 1
        pr = torch.softmax(z[:, :Kmax], dim=1)  # (n,Kmax) (masqué à -1e9 donc ok)
        pk = pr[:, 1:]
        H = torch.diag_embed(pk) - pk[:, :, None] * pk[:, None, :]  # (n,K-1,K-1)
        F += torch.einsum("nkp,nkl,nlp->p", G, H, G)
    return F.cpu()


def sample_probs(mu: torch.Tensor, C: torch.Tensor | None, K: torch.Tensor, s2: float, T: float, S: int = 100, seed: int = 0) -> torch.Tensor:
    """Probabilités prédictives moyennes sur S tirages gaussiens des logits (d_k = z_k - z_0 ~ N(mu_d, s2 C))."""
    N = mu.shape[0]
    cls = torch.arange(4)[None, :]
    mask = cls >= K[:, None]
    if C is None or s2 == 0.0:
        z = mu / T
        z = z.masked_fill(mask, -1e9)
        return torch.softmax(z, dim=1)
    Kd = C.shape[1]
    d_mu = mu[:, 1:1 + Kd] - mu[:, :1]
    L = torch.linalg.cholesky(s2 * C.double() + 1e-9 * torch.eye(Kd, dtype=torch.double)[None])
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(S, N, Kd, generator=g, dtype=torch.double)
    d = d_mu.double()[None] + torch.einsum("nkl,snl->snk", L, eps)
    z = torch.zeros(S, N, 4, dtype=torch.double)
    z[:, :, 1:1 + Kd] = d
    z = (z / T).masked_fill(mask[None], -1e9)
    return torch.softmax(z, dim=2).mean(0).float()


def nll(p: torch.Tensor, y: torch.Tensor) -> float:
    return float(-torch.log(p[torch.arange(len(y)), y].clamp_min(1e-12)).mean())


def tune_s2_T(mu, C, K, y, S: int = 100):
    """T0 = température du MAP (s2 = 0) ; s2 sur grille à T0 ; puis T sur grille à s2 retenu (NLL de val-cal).
    Par construction la NLL de val-cal n'est jamais pire que celle du MAP + T. Sans C : T seul."""
    T0 = min((nll(sample_probs(mu, None, K, 0.0, float(T), S), y), float(T)) for T in T_GRID)[1]
    if C is None:
        return 0.0, T0
    best_s2 = min((nll(sample_probs(mu, C, K, s2, T0, S), y), s2) for s2 in S_GRID)[1]
    if best_s2 == 0.0:
        return 0.0, T0
    return best_s2, min((nll(sample_probs(mu, C, K, best_s2, float(T), S), y), float(T)) for T in T_GRID)[1]


def ece(p: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    conf, pred = p.max(1)
    acc = (pred == y).float()
    e = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += float(m.float().mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return e


def brier(p: torch.Tensor, y: torch.Tensor) -> float:
    oh = torch.nn.functional.one_hot(y, 4).float()
    return float(((p - oh) ** 2).sum(1).mean())


def aurc(score: np.ndarray, err: np.ndarray) -> float:
    order = np.argsort(-score, kind="stable")
    e = err[order]
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def margin_scores(mu, C, K, s2):
    """Marge (z_top - z_second) au logit moyen, et marge - écart type de la marge sous le linéarisé."""
    z = mu.masked_fill(torch.arange(4)[None, :] >= K[:, None], -1e9)
    top2 = z.topk(2, dim=1)
    marg = (top2.values[:, 0] - top2.values[:, 1])
    if C is None or s2 == 0.0:
        return marg.numpy(), marg.numpy()
    Kd = C.shape[1]
    a, b = top2.indices[:, 0], top2.indices[:, 1]
    ea = torch.zeros(len(mu), Kd + 1)
    ea[torch.arange(len(mu)), a] = 1
    ea[torch.arange(len(mu)), b] -= 1
    e = ea[:, 1:1 + Kd]  # d_0 = 0 : la composante de la classe 0 disparait
    var = torch.einsum("nk,nkl,nl->n", e, C, e).clamp_min(0) * s2
    return marg.numpy(), (marg - var.sqrt()).numpy()


def quantize_4bit(vec: torch.Tensor, block: int = 64) -> torch.Tensor:
    """Quantification absmax par blocs de 64, 16 niveaux uniformes (-8..7), puis déquantification."""
    n = vec.numel()
    pad = (-n) % block
    v = torch.cat([vec, vec.new_zeros(pad)]).view(-1, block)
    scale = v.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 7.0
    q = torch.clamp(torch.round(v / scale), -8, 7)
    return (q * scale).view(-1)[:n]


class quantized:
    """Contexte : remplace temporairement les poids LoRA par leur version 4 bits."""

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        ps = self.model.lora_params()
        self.saved = flat(ps).clone()
        assign_flat(ps, quantize_4bit(self.saved))
        return self

    def __exit__(self, *a):
        assign_flat(self.model.lora_params(), self.saved)


def eval_set(mu, C, K, y, s2, T, S: int = 100) -> dict:
    p = sample_probs(mu, C, K, s2, T, S)
    conf, pred = p.max(1)
    return dict(nll=nll(p, y), acc=float((pred == y).float().mean()), ece=ece(p, y), brier=brier(p, y), conf=conf.numpy())
