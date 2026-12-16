"""Diagnostic A6 : de combien la variance prédictive et les probabilités changent quand theta est mélangé.

  python scripts/kappa_cov.py --run <nom>   un point (un processus)
  python scripts/kappa_cov.py --all         les 9 points principaux d'A5
Mêmes poids, mêmes permutations que scripts/kappa_pred.py ; écrit seulement results/kappa_pred/cov/<nom>.json."""
import argparse
import json
import subprocess
import sys
import time

import numpy as np
import torch

from kappa_pred import OUT, ROOT, permute_theta  # fixe aussi sys.path et l'environnement

COV = OUT / "cov"
LIMIT_S = 180
SHUFFLES = ["melange_tenseur", "melange_entre"]


def names():
    return [f"k4_k{k}_lr0.03_s{s}" for k in ("0.03", "0.01", "0.003") for s in (0, 1, 2)]


def evaluate_one(name):
    from src import predict as P
    from src import runner
    from src.model import LoraLM, DEVICE, assign_flat, predict_logits

    out = COV / f"{name}.json"
    if out.exists():
        print("déjà fait :", out)
        return
    t0 = time.time()
    cfg = json.loads((ROOT / f"results/kappa/{name}.json").read_text())["cfg"]
    a5 = json.loads((OUT / f"{name}.json").read_text())["variants"]
    model = LoraLM(base_dtype=torch.float32, seed=cfg["seed"])
    st = torch.load(ROOT / f"results/ckpt/{name}.pt", map_location="cpu")
    assign_flat(model.lora_params(), st["theta"].to(DEVICE))
    c, vt = st["c"], st["vt"]
    sizes = [p.numel() for p in model.lora_params()]
    thetas = dict(appris=vt)
    thetas["melange_tenseur"] = permute_theta(vt, c, sizes, torch.Generator().manual_seed(5000 + cfg["seed"]))[0]
    thetas["melange_entre"] = permute_theta(vt, c, [vt.numel()], torch.Generator().manual_seed(6000 + cfg["seed"]))[0]
    sigma = {k: (1.0 / (c - v).clamp_min(1e-12)).to(DEVICE) for k, v in thetas.items()}

    S = runner._sets(runner.EVAL_SETS)
    ev = {n: S[n][1] for n in runner.EVAL_SETS}
    mu = {n: predict_logits(model, ev[n]) for n in ev}
    C = {}
    for n, ex in ev.items():
        Kd = max(int(ex.K.max()) - 1, 1)
        C[n] = {k: torch.zeros(len(ex), Kd, Kd) for k in sigma}
        for idx, _, G in P.jac_batches(model, ex, 16):
            for k, s in sigma.items():
                C[n][k][idx] = P.cov_from_G(G, s).cpu()

    s2, T = a5["appris"]["s2"], a5["appris"]["T"]
    res = dict(name=name, kappa=cfg["hp"]["kappa"], seed=cfg["seed"], s2=s2, T=T)
    # contrôle : NLL OBQA de chaque variante à son propre couple d'A5
    res["controle_nll"] = {k: abs(P.nll(P.sample_probs(mu["obqa"], C["obqa"][k], ev["obqa"].K, a5[k]["s2"], a5[k]["T"]), ev["obqa"].labels) - a5[k]["nll_id"]) for k in sigma}

    # point 4 : variance des différences de logits (composantes des choix qui existent)
    res["variance"] = {}
    for sh in SHUFFLES:
        r = []
        for n, ex in ev.items():
            d0, d1 = (torch.diagonal(C[n][k], dim1=1, dim2=2) for k in ("appris", sh))
            valid = torch.arange(d0.shape[1])[None, :] < (ex.K[:, None] - 1)
            r.append((d1[valid].double() / d0[valid].double()).numpy())
        r = np.concatenate(r)
        med = float(np.median(r))
        res["variance"][sh] = dict(n=int(r.size), rapport_median=med, p05=float(np.quantile(r / med, 0.05)), p95=float(np.quantile(r / med, 0.95)), ecart_max_a_1=float(np.abs(r - 1).max()))

    def probs(variant, s2_, draws, seed=0):
        return {n: P.sample_probs(mu[n], C[n][variant], ev[n].K, s2_, T, S=draws, seed=seed) for n in ev}

    def metrics(p):
        err = np.concatenate([(p[n].argmax(1) != ev[n].labels).numpy() for n in ("obqa", "arc_challenge")]).astype(float)
        conf = np.concatenate([p[n].max(1).values.numpy() for n in ("obqa", "arc_challenge")])
        return dict(nll_id=P.nll(p["obqa"], ev["obqa"].labels), aurc_maxsoftmax=P.aurc(conf, err), auroc_ood=float(runner.P_auc(p["obqa"].max(1).values.numpy(), p["mmlu"].max(1).values.numpy())))

    for draws in (100, 2000):  # 100 : protocole d'A5 ; 2000 : A6 point 8
        base = probs("appris", s2, draws)
        others = {sh: probs(sh, s2, draws) for sh in SHUFFLES}
        others["sans_variance"] = probs("appris", 0.0, draws)
        others["autre_graine"] = probs("appris", s2, draws, seed=1)
        base_m = metrics(base)
        r = res[f"tirages_{draws}"] = dict(metriques_appris=base_m, tv={}, diff_metriques={})
        for k, p in others.items():
            tv = np.concatenate([(0.5 * (p[n] - base[n]).abs().sum(1)).numpy() for n in ev])
            r["tv"][k] = dict(moyenne=float(tv.mean()), max=float(tv.max()))
            m = metrics(p)
            r["diff_metriques"][k] = {key: base_m[key] - m[key] for key in m}
    res["wall_time"] = time.time() - t0
    res["peak_mem"] = runner.mem_gb()
    COV.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print("écrit", out, f"{res['wall_time']:.0f}s", "contrôle", max(res["controle_nll"].values()))


def run_all():
    t0, bad = time.time(), []
    for i, n in enumerate(names()):
        t1 = time.time()
        try:
            r = subprocess.run([sys.executable, str(ROOT / "scripts/kappa_cov.py"), "--run", n], cwd=ROOT, capture_output=True, text=True, timeout=LIMIT_S)
        except subprocess.TimeoutExpired:
            print(f"[cov {i + 1}/9] {n} ARRETE : plus de {LIMIT_S}s", flush=True)
            bad.append(n)
            continue
        print(f"[cov {i + 1}/9] {n} {time.time() - t1:.0f}s rc={r.returncode} {r.stdout.strip().splitlines()[-1:] }", flush=True)
        if r.returncode != 0:
            bad.append(n)
            print(r.stderr[-1200:], flush=True)
    print(f"COV_TERMINE {time.time() - t0:.0f}s, {len(bad)} échec(s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        run_all()
    else:
        evaluate_one(a.run)
