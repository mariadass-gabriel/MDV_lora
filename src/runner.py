"""Entraînement d'un run (toutes méthodes), évaluation (MAP+T, linéarisé, quantification, métriques), JSON final."""
from __future__ import annotations

import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as Fnn

from . import optim as O
from . import predict as P
from .data import train_subset, val_halves, collate
from .model import LoraLM, DEVICE, flat, assign_flat, predict_logits

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "results" / "ckpt"
EVAL_SETS = ["obqa", "arc_easy", "arc_challenge", "mmlu"]  # val-éval ; ID = obqa
SHIFT_SETS = ["arc_easy", "arc_challenge", "mmlu"]


def mem_gb():
    return dict(rss=psutil.Process(os.getpid()).memory_info().rss / 1e9, mps=torch.mps.driver_allocated_memory() / 1e9 if DEVICE.type == "mps" else 0.0)


def lr_factor(step, total, warm, kind):
    if step < warm:
        return (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * prog)) if kind == "cosine" else max(0.0, 1.0 - prog)


def build_opt(cfg, model, n_train):
    m = cfg["method"]
    ps = model.lora_params()
    hp = cfg.get("hp", {})
    d = hp.get("delta", 1e-3)
    h0 = hp.get("h0", 1e-3)
    if m in ("adamw", "laplace"):
        return torch.optim.AdamW(ps, lr=hp["lr"], weight_decay=hp.get("wd", 0.01), betas=(0.9, 0.999))
    if m == "ivon":
        import ivon
        return ivon.IVON(ps, lr=hp["lr"], ess=float(n_train), hess_init=h0, beta1=0.9, beta2=hp.get("beta2", 0.99), weight_decay=d, mc_samples=1)
    if m == "ucbopt":
        return O.UCBOpt(ps, lr=hp["lr"], delta=d, theta=hp.get("theta", d * 0.1), hess_init=h0, beta2=hp.get("beta2", 0.99))
    if m == "adapt":
        return O.UCBOptAdapt(ps, lr=hp["lr"], delta=d, hess_init=h0, beta2=hp.get("beta2", 0.99))
    if m == "diag":
        return O.UCBOptDiag(ps, lr=hp["lr"], delta=d, hess_init=h0, beta2=hp.get("beta2", 0.99), mode=hp.get("mode", "picard"))
    if m == "d":
        mods = model.lora_modules()
        kA = hp.get("kappa_A", hp["kappa"])
        kB = hp.get("kappa_B", hp["kappa"])
        groups = [dict(params=[mm.A for mm in mods], kappa=kA), dict(params=[mm.B for mm in mods], kappa=kB)]
        return O.UCBOptSC(groups, lr=hp["lr"], kappa=hp["kappa"], delta=d, hess_init=h0, beta2=hp.get("beta2", 0.99), beta3=hp.get("beta3", 0.98),
                          precision=hp.get("precision", "closed"), curv=hp.get("curv", "gsq"), ess=float(hp.get("ess", 1e7)),
                          theta_mode=hp.get("theta_mode", "real"), seed=cfg["seed"])
    raise ValueError(m)


def train(cfg, log=print):
    """Entraîne et renvoie (model, opt, info). Écrit un point de reprise tous les 100 pas."""
    seed = cfg["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = LoraLM(base_dtype=torch.float32, seed=seed)
    ex = train_subset(cfg.get("task", "obqa"), cfg["n_train"], seed)
    n = len(ex)
    bs, epochs = cfg.get("bs", 8), cfg["epochs"]
    steps_per_epoch = math.ceil(n / bs)
    total = steps_per_epoch * epochs
    if cfg.get("max_steps"):
        total = min(total, int(cfg["max_steps"]))
    warm = max(1, int(0.1 * total))
    theta0 = flat(model.lora_params()).clone()
    model.theta0 = theta0.cpu()
    seq = cfg.get("seq")
    pen = None
    if seq:  # apprentissage séquentiel : départ au LoRA de la tâche A, pénalité lam * sum omega (theta - theta_A)^2
        from .merge import importance
        stA = torch.load(CKPT / f"{seq['from']}.pt", map_location="cpu")
        assign_flat(model.lora_params(), stA["theta"].to(DEVICE))
        w = importance(seq["omega"], stA, model.lora_params(), cfg["seed"])
        pen = (seq["lam"], [x.to(DEVICE) for x in split(model, w)], [x.to(DEVICE).clone() for x in split(model, stA["theta"])])
    opt = build_opt(cfg, model, n)
    if hasattr(opt, "flat_order"):
        opt.flat_order = model.lora_params()  # c, theta et précision exportés dans l'ordre des poids
    base_lrs = [g["lr"] for g in opt.param_groups]
    sched = cfg.get("schedule", "cosine")
    sampling = getattr(opt, "needs_sampling", False) or cfg["method"] == "ivon"
    ck = CKPT / f"{cfg['name']}.resume.pt"
    start = 0
    losses, times, mems, theta_stats, stats_log = [], [], [], [], []
    g = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(n, generator=g).tolist() for _ in range(max(epochs, math.ceil(total / steps_per_epoch)))]
    if ck.exists():
        try:
            st = torch.load(ck, map_location="cpu", weights_only=False)
            assign_flat(model.lora_params(), st["theta"].to(DEVICE))
            opt.load_state_dict(st["opt"])
            start, losses, times, theta_stats = st["step"], st["losses"], st["times"], st["theta_stats"]
            log(f"reprise au pas {start}")
        except Exception as e:  # point de reprise illisible : repartir de zéro
            log(f"reprise impossible ({e}), redémarrage")
            start = 0
    nan = False
    for step in range(start, total):
        ep, j = divmod(step, steps_per_epoch)
        idx = perms[ep][j * bs:(j + 1) * bs]
        f = lr_factor(step, total, warm, sched)
        for gr, b in zip(opt.param_groups, base_lrs):
            gr["lr"] = b * f
        ids, mask, lens, y, K = collate(ex, idx, DEVICE)
        t0 = time.time()
        opt.zero_grad()
        with (opt.sampled_params(train=True) if sampling else nullcontext()):
            z = model.logits(ids, mask, lens, K)
            loss = Fnn.cross_entropy(z, y)
            if pen is not None:
                lam, om, thA = pen
                loss = loss + lam * sum((o * (p - a) ** 2).sum() for o, p, a in zip(om, model.lora_params(), thA))
            loss.backward()
        opt.step()
        if DEVICE.type == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t0)
        lv = float(loss.detach())
        losses.append(lv)
        if not math.isfinite(lv):
            nan = True
            log(f"NaN au pas {step}")
            break
        if step % 10 == 0:
            mems.append(mem_gb())
            log(f"step {step}/{total} loss {lv:.4f} lr_f {f:.3f} {times[-1]:.2f}s")
        if cfg["method"] in ("d", "diag", "ucbopt", "adapt") and (step % max(1, total // 5) == 0 or step == total - 1):
            ts = O.theta_ratio_stats(opt, model.lora_params())  # per_tensor dans l'ordre de model.param_names()
            ts["per_tensor"] = [[round(float(x), 4) for x in t] for t in ts["per_tensor"]]
            ts["step"] = step
            ts.update({k: v for k, v in getattr(opt, "stats", {}).items()})
            theta_stats.append(ts)
        if (step + 1) % 100 == 0 and step + 1 < total:
            torch.save(dict(theta=flat(model.lora_params()).cpu(), opt=opt.state_dict(), step=step + 1, losses=losses, times=times, theta_stats=theta_stats), ck)
    if ck.exists():
        ck.unlink()
    layer_stats = None
    if cfg["method"] in ("d", "diag", "ucbopt", "adapt") and not nan:
        layer_stats = dict(zip(model.param_names(), O.theta_ratio_stats(opt, model.lora_params())["per_tensor"]))
    info = dict(layer_stats=layer_stats, total_steps=total, nan=nan, final_loss=float(np.mean(losses[-10:])) if losses else None, step_time_median=float(np.median(times[3:])) if len(times) > 4 else None,
                train_time=float(np.sum(times)), peak_mem=max(mems, key=lambda d: d["rss"]) if mems else None,
                n_grads=total * bs * (cfg.get("hp", {}).get("mc_samples", 1)), theta_stats=theta_stats, loss_curve=losses[::max(1, len(losses) // 60)])
    return model, opt, info


def split(model, vec):
    from .model import split_flat
    return split_flat(model.lora_params(), vec.to(DEVICE) if vec.device != DEVICE else vec)


def sigma_from_opt(cfg, opt, model):
    """Variance prédictive 1/precision (vecteur plat sur le device), selon la méthode."""
    m = cfg["method"]
    if m == "_sigma":
        return opt.sigma
    if m == "ivon":
        h = opt.param_groups[0]["hess"]
        prec = (h + opt.param_groups[0]["weight_decay"]).clamp_min(1e-12)
    elif m in ("ucbopt", "adapt", "diag", "d"):
        prec = opt.prec_flat()
    else:
        return None
    return (1.0 / prec).to(DEVICE)


def _sets(names):
    return {n: val_halves(n) for n in names}


def eval_tasks(model, tasks):
    """MAP + T (val-cal) puis NLL, exactitude, ECE, AURC (max-softmax) sur val-éval de chaque tâche."""
    out = {}
    for t in tasks:
        cal, ev = val_halves(t)
        mu_c = predict_logits(model, cal)
        _, T = P.tune_s2_T(mu_c, None, cal.K, cal.labels)
        cal_nll = P.nll(P.sample_probs(mu_c, None, cal.K, 0.0, T), cal.labels)
        mu = predict_logits(model, ev)
        p = P.sample_probs(mu, None, ev.K, 0.0, T)
        err = (p.argmax(1) != ev.labels).float().numpy()
        out[t] = dict(cal_nll=cal_nll, nll=P.nll(p, ev.labels), acc=1 - float(err.mean()), ece=P.ece(p, ev.labels), aurc=P.aurc(p.max(1).values.numpy(), err), T=T)
    return out


def evaluate(cfg, model, opt, log=print, extra_sets=()):
    """Métriques sur val-éval, réglages (s2, T) sur val-cal OBQA. Renvoie un dict sérialisable."""
    t_eval = time.time()
    if cfg.get("eval") == "tasks":
        return dict(tasks=eval_tasks(model, cfg["eval_tasks"]), eval_time=time.time() - t_eval)
    full = cfg.get("eval", "full") == "full"
    names = (EVAL_SETS + [s for s in extra_sets if s not in EVAL_SETS]) if full else ["obqa"]
    S = _sets(names)
    cal, ev_id = S["obqa"]
    res = {}
    if not full:  # grille d'hyperparamètres : NLL de val-cal après T (MAP) seulement
        mu_cal = predict_logits(model, cal)
        _, Tm = P.tune_s2_T(mu_cal, None, cal.K, cal.labels)
        p = P.sample_probs(mu_cal, None, cal.K, 0.0, Tm)
        mu_ev = predict_logits(model, ev_id)
        res.update(T_map=Tm, cal_nll_T=P.nll(p, cal.labels), cal_acc=float((p.argmax(1) == cal.labels).float().mean()), eval_time=time.time() - t_eval)
        return res
    sigma = sigma_from_opt(cfg, opt, model) if full else None
    methods = {}
    # --- MAP + T (toutes méthodes)
    mu_cal = predict_logits(model, cal)
    _, Tmap = P.tune_s2_T(mu_cal, None, cal.K, cal.labels)
    mu = {n: predict_logits(model, S[n][1]) for n in names}
    methods["map"] = (None, 0.0, Tmap, mu, None)
    # --- linéarisé
    if sigma is not None:
        t0 = time.time()
        mu_c, C_c, _ = P.lin_collect(model, cal, sigma)
        s2, T = P.tune_s2_T(mu_c, C_c, cal.K, cal.labels)
        Cs = {}
        for n in names:
            m_, C_, _ = P.lin_collect(model, S[n][1], sigma)
            Cs[n] = C_
        tl = time.time() - t0
        res["lin_time_total"] = tl
        res["lin_time_per_example"] = tl / sum(len(S[n][1]) + (len(cal) if n == "obqa" else 0) for n in names)
        methods["lin"] = (sigma, s2, T, mu, Cs)
        res["s2"], res["T_lin"] = s2, T
    res["T_map"] = Tmap
    for tag, (sg, s2, T, mus, Cs) in methods.items():
        r = {}
        for n in names:
            Cn = None if Cs is None else Cs[n]
            ev = S[n][1]
            e = P.eval_set(mus[n], Cn, ev.K, ev.labels, s2, T)
            conf = e.pop("conf")
            r[n] = e
            r[n]["_conf"] = conf
        # AUROC hors domaine : ID = obqa val-éval, OOD = mmlu val-éval
        ci, co = r["obqa"]["_conf"], r["mmlu"]["_conf"]
        auroc = float(P_auc(ci, co))
        # AURC : mélange obqa + arc_challenge, deux scores
        err, sc_max, sc_wc = [], [], []
        for n in ("obqa", "arc_challenge"):
            ev = S[n][1]
            Cn = None if Cs is None else Cs[n]
            p = P.sample_probs(mus[n], Cn, ev.K, s2, T)
            pred = p.argmax(1)
            err += (pred != ev.labels).float().tolist()
            sc_max += p.max(1).values.tolist()
            _, wc = P.margin_scores(mus[n], Cn, ev.K, s2)
            sc_wc += list(wc)
        err = np.array(err)
        out = dict(per_set={n: {k: v for k, v in r[n].items() if not k.startswith("_")} for n in names}, auroc_ood=auroc,
                   aurc_maxsoftmax=P.aurc(np.array(sc_max), err), aurc_worstcase=P.aurc(np.array(sc_wc), err),
                   nll_shift=float(np.mean([r[n]["nll"] for n in SHIFT_SETS])), acc_id=r["obqa"]["acc"], nll_id=r["obqa"]["nll"], ece_id=r["obqa"]["ece"])
        # quantification 4 bits : NLL ID avec les mêmes (s2, T, Sigma)
        with P.quantized(model):
            muq = predict_logits(model, ev_id)
            Cq = None
            if sg is not None:
                _, Cq, _ = P.lin_collect(model, ev_id, sg)
            pq = P.sample_probs(muq, Cq, ev_id.K, s2, T)
            out["nll_quant4"] = P.nll(pq, ev_id.labels)
            out["acc_quant4"] = float((pq.argmax(1) == ev_id.labels).float().mean())
        res[tag] = out
    res["eval_time"] = time.time() - t_eval
    return res


def P_auc(conf_id, conf_ood):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(conf_id)), np.zeros(len(conf_ood))]
    return roc_auc_score(y, np.r_[conf_id, conf_ood])


def laplace_eval(cfg, model, log=print):
    """Laplace diagonal post-hoc sur la solution AdamW : precision = F + nu * mean(F), nu réglé sur val-cal avec s2 et T."""
    S = _sets(EVAL_SETS)
    cal, ev_id = S["obqa"]
    ex = train_subset(cfg.get("task", "obqa"), cfg["n_train"], cfg["seed"])
    t0 = time.time()
    F = P.fisher_diag(model, ex).to(DEVICE)
    t_f = time.time() - t0
    mu_c, _, Gc = P.lin_collect(model, cal, None, keep_G=True)
    best = None
    for nu in (1e-3, 1e-1, 10.0):
        sigma = 1.0 / (F + nu * F.mean() + 1e-12)
        C = torch.cat([P.cov_from_G(Gc[i:i + 50].to(DEVICE), sigma).cpu() for i in range(0, len(cal), 50)])
        s2, T = P.tune_s2_T(mu_c, C, cal.K, cal.labels)
        v = P.nll(P.sample_probs(mu_c, C, cal.K, s2, T), cal.labels)
        if best is None or v < best[0]:
            best = (v, nu, sigma)
    del Gc
    nu, sigma = best[1], best[2]
    log(f"laplace nu={nu} fisher_time={t_f:.1f}s")

    import types
    res = evaluate(dict(cfg, method="_sigma"), model, types.SimpleNamespace(sigma=sigma), log)
    res["nu"] = nu
    res["fisher_time"] = t_f
    return res
