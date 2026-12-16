"""Theta dans la variance prédictive (PREREGISTRATION.md A5) : prédictif linéarisé sur des poids déjà entraînés, sans réentraînement.

  python scripts/kappa_pred.py --run <nom>      un point de reprise (un processus) ; --control pour un run D de la version 1
  python scripts/kappa_pred.py --all            les 45 runs d'A4, un processus chacun
Écrit results/kappa_pred/<nom>.json. N'écrit rien d'autre."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT = ROOT / "results" / "kappa_pred"
EXPECTED_S = 60
LIMIT_S = 3 * EXPECTED_S


def run_names():
    """Les 45 runs d'A4, ensemble principal (theta appris, lr 0,03) d'abord."""
    names = sorted(f.stem for f in (ROOT / "results/kappa").glob("k4_*.json"))
    return sorted(names, key=lambda n: (not ("_lr0.03_s" in n), n))


def permute_theta(vt, c, sizes, generator):
    """Permute theta à l'intérieur de chaque bloc de `sizes`, puis theta_i <= c_i * max_j(theta_j / c_j) du bloc (A3 point 2)."""
    out, capped, start = vt.clone(), 0, 0
    for n in sizes:
        v, cc = vt[start:start + n], c[start:start + n]
        rmax = (v / cc).max()
        w = v[torch.randperm(n, generator=generator)]
        new = torch.minimum(w, cc * rmax)
        capped += int((new < w).sum())
        out[start:start + n] = new
        start += n
    return out, capped / vt.numel()


def evaluate_one(name, control):
    from src import predict as P
    from src import runner
    from src.model import LoraLM, DEVICE, assign_flat, predict_logits

    src = ROOT / ("results/terrain1" if control else "results/kappa") / f"{name}.json"
    out = (OUT / "control" if control else OUT) / f"{name}.json"
    if out.exists():
        print("déjà fait :", out)
        return
    t0 = time.time()
    cfg = json.loads(src.read_text())["cfg"]
    model = LoraLM(base_dtype=torch.float32, seed=cfg["seed"])
    st = torch.load(ROOT / f"results/ckpt/{name}.pt", map_location="cpu")
    assign_flat(model.lora_params(), st["theta"].to(DEVICE))
    c, vt = st["c"], st["vt"]
    sizes = [p.numel() for p in model.lora_params()]
    trained_mode = cfg["hp"].get("theta_mode", "real")
    thetas, capped = {"appris" if trained_mode == "real" else "propre": vt}, {}
    if trained_mode == "real" and not control:
        thetas["melange_tenseur"], capped["melange_tenseur"] = permute_theta(vt, c, sizes, torch.Generator().manual_seed(5000 + cfg["seed"]))
        thetas["melange_entre"], capped["melange_entre"] = permute_theta(vt, c, [vt.numel()], torch.Generator().manual_seed(6000 + cfg["seed"]))
    assert all(bool((v < c).all() and (v > 0).all()) for v in thetas.values())
    sigma = {k: (1.0 / (c - v).clamp_min(1e-12)).to(DEVICE) for k, v in thetas.items()}

    def covariances(ex):
        """mu et une covariance par variante, avec une seule passe de Jacobiennes."""
        Kd = max(int(ex.K.max()) - 1, 1)
        mu = torch.zeros(len(ex), 4)
        C = {k: torch.zeros(len(ex), Kd, Kd) for k in sigma}
        for idx, z, G in P.jac_batches(model, ex, 16):
            mu[idx] = z.cpu()
            for k, s in sigma.items():
                C[k][idx] = P.cov_from_G(G, s).cpu()
        return mu, C

    S = runner._sets(runner.EVAL_SETS)
    cal, _ = S["obqa"]
    mu_cal = predict_logits(model, cal)
    _, T_map = P.tune_s2_T(mu_cal, None, cal.K, cal.labels)
    mu = {n: predict_logits(model, S[n][1]) for n in runner.EVAL_SETS}
    mu_c, C_cal = covariances(cal)
    C_ev = {n: covariances(S[n][1])[1] for n in runner.EVAL_SETS}

    def metrics(variant, s2, T):
        C = {n: (None if variant is None else C_ev[n][variant]) for n in runner.EVAL_SETS}
        r = {n: P.eval_set(mu[n], C[n], S[n][1].K, S[n][1].labels, s2, T) for n in runner.EVAL_SETS}
        err, sc_max, sc_wc = [], [], []
        for n in ("obqa", "arc_challenge"):
            ev = S[n][1]
            p = P.sample_probs(mu[n], C[n], ev.K, s2, T)
            err += (p.argmax(1) != ev.labels).float().tolist()
            sc_max += p.max(1).values.tolist()
            sc_wc += list(P.margin_scores(mu[n], C[n], ev.K, s2)[1])
        err = np.array(err)
        return dict(s2=s2, T=T, nll_id=r["obqa"]["nll"], ece_id=r["obqa"]["ece"], acc_id=r["obqa"]["acc"], nll_shift=float(np.mean([r[n]["nll"] for n in runner.SHIFT_SETS])),
                    auroc_ood=float(runner.P_auc(r["obqa"]["conf"], r["mmlu"]["conf"])), aurc_maxsoftmax=P.aurc(np.array(sc_max), err), aurc_worstcase=P.aurc(np.array(sc_wc), err))

    res = dict(name=name, cfg=cfg, trained_mode=trained_mode, variants={}, map=metrics(None, 0.0, T_map))
    for k in sigma:
        s2, T = P.tune_s2_T(mu_c, C_cal[k], cal.K, cal.labels)
        m = metrics(k, s2, T)
        m["theta_sur_c_mediane"] = float((thetas[k] / c)[::7].median())
        m["part_plafonnee"] = capped.get(k, 0.0)
        m["cal_nll"] = P.nll(P.sample_probs(mu_c, C_cal[k], cal.K, s2, T), cal.labels)
        res["variants"][k] = m
    res["peak_mem"] = runner.mem_gb()
    res["wall_time"] = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print("écrit", out, f"{res['wall_time']:.0f}s")


def run_all():
    t0, skipped, names = time.time(), [], run_names()
    for i, n in enumerate(names):
        if (OUT / f"{n}.json").exists():
            print(f"[pred {i + 1}/{len(names)}] {n} déjà fait", flush=True)
            continue
        t1 = time.time()
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run", n], cwd=ROOT, capture_output=True, text=True, timeout=LIMIT_S)
        except subprocess.TimeoutExpired:
            print(f"[pred {i + 1}/{len(names)}] {n} ARRETE : plus de {LIMIT_S}s, sauté", flush=True)
            skipped.append(n)
            continue
        print(f"[pred {i + 1}/{len(names)}] {n} {time.time() - t1:.0f}s rc={r.returncode}", flush=True)
        if r.returncode != 0:
            print(r.stderr[-1200:], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timeouts.json").write_text(json.dumps(skipped))
    print(f"PRED_TERMINE {time.time() - t0:.0f}s, {len(skipped)} run(s) sauté(s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        run_all()
    else:
        evaluate_one(a.run, a.control)
