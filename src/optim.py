"""Optimiseurs de la famille uCBOpt (Alg. 1 et annexe de Singh et al., rapport CBOptDiag) et méthode D (uCBOpt-SC).

Chaque optimiseur expose, après entraînement :
  curvature_flat() : c = h + delta (vecteur plat)
  vartheta_flat()  : theta par coordonnée (vecteur plat)
  prec_flat()      : précision prédictive utilisée pour la variance (c - vartheta ; IVON : h + delta)
"""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
from torch.optim import Optimizer


def _flat(ts):
    return torch.cat([t.reshape(-1) for t in ts])


class _Base(Optimizer):
    """EMA du gradient (m, débiaisé) et de g^2 (h, init h0, sans débiaisage comme le papier)."""

    needs_sampling = False
    # Ordre des vecteurs plats exportés (c, theta, précision). Doit être celui des poids du modèle : sans lui, on suit
    # l'ordre des groupes de paramètres, qui diffère pour D (un groupe pour les A, un pour les B).
    flat_order = None

    def _ema(self, group):
        b1, b2, h0 = group["beta1"], group["beta2"], group["hess_init"]
        ps, mb, hs = [], [], []
        for p in group["params"]:
            if p.grad is None:
                continue
            st = self.state[p]
            if not st:
                st["t"] = 0
                st["m"] = torch.zeros_like(p)
                st["h"] = torch.full_like(p, float(h0))
            st["t"] += 1
            g = p.grad
            st["m"].mul_(b1).add_(g, alpha=1 - b1)
            if not self.needs_sampling:  # moyenne de g^2 ; le type IVON met à jour h lui-même
                st["h"].mul_(b2).addcmul_(g, g, value=1 - b2)
            ps.append(p)
            mb.append(st["m"] / (1 - b1 ** st["t"]))
            hs.append(st["h"])
        return ps, mb, hs

    def lr_eff(self, group):
        return group["lr"] * ((group["hess_init"] + group["delta"]) if group.get("rescale_lr", True) else 1.0)

    def _all(self, key):
        order = self.flat_order if self.flat_order is not None else [p for g in self.param_groups for p in g["params"]]
        out = []
        for p in order:
            st = self.state[p]
            out.append(st[key] if st and key in st else torch.zeros_like(p))
        return _flat(out)

    def curvature_flat(self):
        d = self.param_groups[0]["delta"]
        return self._all("h") + d

    def vartheta_flat(self):
        return self._all("vt")

    def prec_flat(self):
        return (self.curvature_flat() - self.vartheta_flat()).clamp_min(1e-12)


# ---------------------------------------------------------------- uCBOpt
class UCBOpt(_Base):
    """Algorithme 1 : eta <- eta - rho (gbar + delta eta) / (h + delta - theta), theta in (0, delta]."""

    def __init__(self, params, lr, delta=1e-3, theta=1e-4, hess_init=1e-3, beta1=0.9, beta2=0.99, eps=1e-8, rescale_lr=True):
        assert 0 < theta <= delta
        super().__init__(params, dict(lr=lr, delta=delta, theta=theta, hess_init=hess_init, beta1=beta1, beta2=beta2, eps=eps, rescale_lr=rescale_lr))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            ps, mb, hs = self._ema(group)
            lr = self.lr_eff(group)
            for p, m, h in zip(ps, mb, hs):
                denom = (h + group["delta"] - group["theta"]).clamp_min(group["eps"])
                p.add_((m + group["delta"] * p) / denom, alpha=-lr)
                self.state[p]["vt"] = torch.full_like(p, group["theta"])


# ---------------------------------------------------------------- uCBOpt-adapt
class UCBOptAdapt(_Base):
    """Annexe : c <- min(beta3 c, h~), eta <- eta - rho (mbar + delta eta)/(h~ - gamma c), c0 = +inf."""

    def __init__(self, params, lr, delta=1e-3, gamma=0.9, beta3=1.001, hess_init=1e-3, beta1=0.9, beta2=0.99, eps=1e-8, rescale_lr=True):
        assert 0 <= gamma < 1 and beta3 > 1
        super().__init__(params, dict(lr=lr, delta=delta, gamma=gamma, beta3=beta3, hess_init=hess_init, beta1=beta1, beta2=beta2, eps=eps, rescale_lr=rescale_lr))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            ps, mb, hs = self._ema(group)
            lr = self.lr_eff(group)
            for p, m, h in zip(ps, mb, hs):
                st = self.state[p]
                ht = h + group["delta"]
                if "c" not in st:
                    st["c"] = torch.full_like(p, float("inf"))
                st["c"] = torch.minimum(group["beta3"] * st["c"], ht)
                st["vt"] = group["gamma"] * st["c"]
                denom = (ht - st["vt"]).clamp_min(group["eps"])
                p.add_((m + group["delta"] * p) / denom, alpha=-lr)


# ---------------------------------------------------------------- uCBOpt-diag
class UCBOptDiag(_Base):
    """CBOptDiag (MDV_spread), s = +1 : point fixe de Picard coordonnée par coordonnée, cap bilatéral.
    mode='cap_hi' / 'cap_lo' (ablation « cap seul ») : theta posé sur la borne haute / basse du cap, sans Picard."""

    def __init__(self, params, lr, delta=1e-3, hess_init=1e-3, beta1=0.9, beta2=0.99, eps_rel=0.1, omega=0.5, picard_steps=5, mode="picard", eps=1e-12, rescale_lr=True):
        super().__init__(params, dict(lr=lr, delta=delta, hess_init=hess_init, beta1=beta1, beta2=beta2, eps_rel=eps_rel, omega=omega, picard_steps=picard_steps, mode=mode, eps=eps, rescale_lr=rescale_lr))
        self.stats = {}

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            ps, mb, hs = self._ema(group)
            lr = self.lr_eff(group)
            er, om, k, eps = group["eps_rel"], group["omega"], group["picard_steps"], group["eps"]
            fixed = {"cap_hi": 1 - er, "cap_lo": er}.get(group["mode"])
            if fixed is not None:
                k = 0
            elif group["mode"] != "picard":
                raise ValueError(group["mode"])
            at_cap = tot = 0
            for p, m, h in zip(ps, mb, hs):
                st = self.state[p]
                hd = h + group["delta"]
                num = m + group["delta"] * p
                vt = st.get("vt")
                if vt is None:
                    vt = hd * (1 - er)
                if fixed is not None:
                    vt = hd * fixed
                lo, hi = er * hd, hd * (1 - er)
                for _ in range(k):
                    u = num / (hd - vt)
                    vstar = torch.maximum(torch.minimum(1.0 / (u * u).clamp_min(eps), hi), lo)
                    vt = (1 - om) * vt + om * vstar
                vt = torch.maximum(torch.minimum(vt, hi), lo)  # écart au code de référence : cap rappliqué après le mélange (hd varie d'un pas à l'autre)
                st["vt"] = vt
                p.add_(num / (hd - vt), alpha=-lr)
                at_cap += int(((vt >= hi * (1 - 1e-6)) | (vt <= lo * (1 + 1e-6))).sum())
                tot += p.numel()
            self.stats = dict(frac_at_cap=at_cap / max(tot, 1))


# ---------------------------------------------------------------- D = uCBOpt-SC
class UCBOptSC(_Base):
    """Méthode D. g' = mhat + delta theta ; c = h + delta ; gamma = sqrt(q) + eps ;
    th+ = (gamma/(2 sqrt k) + sqrt(c + gamma^2/(4k)))^2 ; th = c^2 / th+ ; r = sqrt(k th+)/c ;
    theta <- theta - rho (g'/gamma) r, avec protections (eps, écrêtage ±clip, plafond par tenseur, norme globale).
    precision='closed' | 'secant' ; curv='gsq' | 'ivon' ; theta_mode='real' | 'shuffle' | 'const_layer'."""

    def __init__(self, params, lr, kappa=1e-2, delta=1e-3, hess_init=1e-3, beta1=0.9, beta2=0.99, beta3=0.98, eps=1e-8, clip=5.0,
                 tensor_cap=0.05, tensor_cap_rel=0.1, global_norm=1.0, precision="closed", curv="gsq", ess=300.0,
                 theta_mode="real", rescale_lr=True, seed=0):
        super().__init__(params, dict(lr=lr, kappa=kappa, delta=delta, hess_init=hess_init, beta1=beta1, beta2=beta2, beta3=beta3, eps=eps,
                                      clip=clip, tensor_cap=tensor_cap, tensor_cap_rel=tensor_cap_rel, global_norm=global_norm,
                                      precision=precision, curv=curv, ess=ess, theta_mode=theta_mode, rescale_lr=rescale_lr))
        self.needs_sampling = curv == "ivon"
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(seed)
        self.stats = {}
        self._noise = {}

    # --- échantillonnage de type IVON (curv='ivon') : poids perturbés pour le calcul du gradient
    @contextmanager
    def sampled_params(self, train=True):
        saved = {}
        for g in self.param_groups:
            for p in g["params"]:
                st = self.state[p]
                h = st["h"] if st else torch.full_like(p, float(g["hess_init"]))
                sig = 1.0 / torch.sqrt(g["ess"] * (h + g["delta"]))
                eps = torch.randn(p.shape, generator=self.gen).to(p.device)
                n = eps * sig
                saved[p] = p.data.clone()
                self._noise[p] = n
                p.data.add_(n)
        try:
            yield
        finally:
            for p, v in saved.items():
                p.data.copy_(v)

    @staticmethod
    def _theta_plus(gamma, c, kappa, precision):
        if precision == "closed":
            a = gamma / (2.0 * math.sqrt(kappa))
            return (a + torch.sqrt(c + a * a)) ** 2
        # sécante (fausse position) sur y = sqrt(th+) : f(y) = sqrt(k)(y^2 - c) - gamma y, racine encadrée dans [sqrt c, sqrt c + gamma/sqrt k]
        sk = math.sqrt(kappa)
        f = lambda y: sk * (y * y - c) - gamma * y
        lo = torch.sqrt(c)
        hi = lo + gamma / sk
        flo, fhi = f(lo), f(hi)
        y = hi
        for _ in range(12):
            den = fhi - flo
            den = torch.where(den.abs() < 1e-30, torch.full_like(den, 1e-30), den)
            y = (hi - fhi * (hi - lo) / den).clamp(min=lo, max=hi)
            fy = f(y)
            neg = fy < 0
            lo, flo = torch.where(neg, y, lo), torch.where(neg, fy, flo)
            hi, fhi = torch.where(neg, hi, y), torch.where(neg, fhi, fy)
        return y * y

    @torch.no_grad()
    def step(self, closure=None):
        deltas, info = [], []
        n_clip = n_tot = n_tcap = n_t = 0
        for group in self.param_groups:
            ps, mb, hs = self._ema(group)
            lr = self.lr_eff(group)
            d, kap, eps = group["delta"], group["kappa"], group["eps"]
            b2, b3 = group["beta2"], group["beta3"]
            for p, m, h in zip(ps, mb, hs):
                st = self.state[p]
                g = p.grad
                if "q" not in st:
                    st["q"] = torch.full_like(p, float(group["hess_init"]))
                st["q"].mul_(b3).addcmul_(g, g, value=1 - b3)
                if group["curv"] == "ivon":  # Price : f = ess (h+d) noise * g, puis mise à jour IVON de h
                    f = self._noise[p] * g * (st["h"] + d) * group["ess"]
                    hh = st["h"]
                    st["h"] = (b2 * hh + (1 - b2) * f + 0.5 * (1 - b2) ** 2 * (hh - f).square() / (hh + d)).clamp_min(1e-8)
                    h = st["h"]
                c = h + d
                gam = torch.sqrt(st["q"]) + eps
                thp = self._theta_plus(gam, c, kap, group["precision"])
                vt = c * c / thp
                mode = group["theta_mode"]
                rmax = (vt / c).max() if mode != "real" else None  # plus grand theta/c réel du tenseur
                if mode == "shuffle":
                    perm = torch.randperm(vt.numel(), generator=self.gen).to(vt.device)
                    vt = vt.reshape(-1)[perm].view_as(vt)
                elif mode == "const_layer":
                    vt = torch.full_like(vt, float(vt.median()))
                if mode != "real":  # un theta venu d'une autre coordonnée peut dépasser c : on garde 0 < theta < c
                    vt = torch.minimum(vt, c * rmax)
                    thp = c * c / vt
                r = torch.sqrt(kap * thp) / c
                gp = m + d * p
                z = gp / gam
                clipped = z.abs() > group["clip"]
                n_clip += int(clipped.sum())
                n_tot += z.numel()
                z = z.clamp(-group["clip"], group["clip"])
                u = lr * z * r
                cap = group["tensor_cap"] + group["tensor_cap_rel"] * float(p.norm())
                un = float(u.norm())
                n_t += 1
                if un > cap:
                    u = u * (cap / un)
                    n_tcap += 1
                st["vt"] = vt
                deltas.append((p, u))
        tot = math.sqrt(sum(float(u.norm()) ** 2 for _, u in deltas)) if deltas else 0.0
        scale = min(1.0, self.param_groups[0]["global_norm"] / (tot + 1e-12))
        for p, u in deltas:
            p.sub_(u * scale)
        self.stats = dict(frac_clip=n_clip / max(n_tot, 1), frac_tensor_cap=n_tcap / max(n_t, 1), global_cap=float(scale < 1.0), step_norm=tot)


def theta_ratio_stats(opt: _Base, params=None):
    """ϑ/c : global et par tenseur (médiane, 5 %, 95 %, fraction hors [0,1 ; 0,9], tolérance relative 1e-6)."""
    tol = 1e-6
    per, tot_out, tot_n = [], 0.0, 0
    qs = torch.tensor([0.05, 0.5, 0.95])
    allr = []
    delta = opt.param_groups[0]["delta"]
    plist = list(params) if params is not None else [p for g in opt.param_groups for p in g["params"]]
    for p in plist:
        if True:
            st = opt.state[p]
            if not st or "vt" not in st:
                continue
            c = st["h"] + delta
            r = (st["vt"] / c).detach().float().flatten().cpu()
            q = torch.quantile(r[:: max(1, r.numel() // 20000)], qs)
            out = ((r < 0.1 * (1 - tol)) | (r > 0.9 * (1 + tol))).float()
            per.append((q[0].item(), q[1].item(), q[2].item(), out.mean().item()))
            tot_out += out.sum().item()
            tot_n += r.numel()
            allr.append(r[:: max(1, r.numel() // 20000)])
    allr = torch.cat(allr) if allr else torch.zeros(1)
    qa = torch.quantile(allr, qs)
    return dict(p05=qa[0].item(), p50=qa[1].item(), p95=qa[2].item(), frac_outside=tot_out / max(tot_n, 1), per_tensor=per)
