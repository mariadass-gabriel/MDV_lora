"""Poids d'importance (c, ϑ, √ϑ, Fisher, ϑ mélangé), fusion pondérée par coordonnée et TIES."""
from __future__ import annotations

import torch


def importance(kind: str, st: dict, params, seed: int = 0) -> torch.Tensor:
    """Vecteur plat d'importance, normalisé à moyenne 1. st : dict de checkpoint (theta, c, vt, fisher)."""
    n = st["theta"].numel()
    if kind in ("none", "uniform"):
        w = torch.ones(n)
    elif kind == "c":
        w = st["c"].clone()
    elif kind == "vartheta":
        w = st["vt"].clone()
    elif kind == "sqrt":
        w = st["vt"].sqrt()
    elif kind == "fisher":
        w = st["fisher"].clone()
    elif kind == "shuffle":  # ϑ permuté entre coordonnées d'un même tenseur
        g = torch.Generator().manual_seed(1000 + seed)
        parts, o = [], 0
        for p in params:
            k = p.numel()
            v = st["vt"][o:o + k]
            parts.append(v[torch.randperm(k, generator=g)])
            o += k
        w = torch.cat(parts)
    else:
        raise ValueError(kind)
    w = w.float().clamp_min(0)
    return w / w.mean().clamp_min(1e-30)


def weighted_merge(thetas, weights, eps=1e-30):
    num = sum(w * t for w, t in zip(weights, thetas))
    den = sum(weights)
    return num / (den + eps)


def ties_merge(thetas, theta0, trim=0.2):
    taus = []
    for t in thetas:
        tau = t - theta0
        k = max(1, int(trim * tau.numel()))
        thr = tau.abs().kthvalue(tau.numel() - k + 1).values
        taus.append(torch.where(tau.abs() >= thr, tau, torch.zeros_like(tau)))
    T = torch.stack(taus)
    sign = torch.sign(T.sum(0))
    agree = (torch.sign(T) == sign[None]) & (T != 0)
    cnt = agree.sum(0).clamp_min(1)
    return theta0 + (T * agree).sum(0) / cnt
