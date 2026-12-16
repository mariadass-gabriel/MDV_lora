"""Un run du balayage exploratoire de kappa (PREREGISTRATION.md A4) : entraînement de D, mesure de u, évaluation MAP + T.

python scripts/kappa_run.py --config configs/kappa/<nom>.json. N'écrit que de nouveaux fichiers : <out>/<nom>.json et
results/ckpt/<nom>.pt (le code de src/ n'est pas modifié ; les mesures sont ajoutées en enveloppant deux fonctions)."""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch  # noqa: E402

from src import optim as O  # noqa: E402
from src import runner  # noqa: E402
from src.model import flat  # noqa: E402


def u_stats(opt, params):
    """u = gamma / sqrt(kappa c) par coordonnée : part avec u > 1, médiane, et theta/c que donne la formule (avant ablation)."""
    group_of = {p: g for g in opt.param_groups for p in g["params"]}
    us = []
    for p in params:
        st, g = opt.state[p], group_of[p]
        gam = torch.sqrt(st["q"]) + g["eps"]
        us.append((gam / torch.sqrt(g["kappa"] * (st["h"] + g["delta"]))).detach().float().flatten().cpu())
    u = torch.cat(us)
    sub = u[:: max(1, u.numel() // 100000)]
    med = float(sub.median())
    return dict(frac_u_gt1=float((u > 1).float().mean()), u_p05=float(torch.quantile(sub, 0.05)), u_p50=med, u_p95=float(torch.quantile(sub, 0.95)),
                ratio_formule_p50=1.0 / (med / 2 + math.sqrt(1 + med * med / 4))**2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    out = ROOT / cfg["out"] / f"{cfg['name']}.json"
    if out.exists():
        print("déjà fait :", out)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    runner.CKPT.mkdir(parents=True, exist_ok=True)

    steps = []  # protections, à chaque pas
    orig_step, orig_stats = O.UCBOptSC.step, O.theta_ratio_stats

    def step(self, closure=None):
        orig_step(self, closure)
        steps.append(dict(self.stats))

    def stats(opt, params=None):
        d = orig_stats(opt, params)
        d.update(u_stats(opt, list(params)))
        return d

    O.UCBOptSC.step, O.theta_ratio_stats = step, stats
    t0 = time.time()
    model, opt, info = runner.train(cfg)
    prot = None
    if steps:
        n = len(steps)
        prot = dict(pas_mesures=n, pas_norme_globale=sum(s["global_cap"] > 0 for s in steps), pas_plafond_tenseur=sum(s["frac_tensor_cap"] > 0 for s in steps),
                    pas_ecretage=sum(s["frac_clip"] > 0 for s in steps), ecretage_max=max(s["frac_clip"] for s in steps), norme_pas_max=max(s["step_norm"] for s in steps))
    res = dict(cfg=cfg, train=info, protections=prot)
    if info["nan"]:
        res["status"] = "nan"
    else:
        params = model.lora_params()
        res["status"] = "ok"
        res["u_final"] = u_stats(opt, params)
        torch.save(dict(theta=flat(params).cpu(), theta0=model.theta0, c=opt.curvature_flat().cpu(), vt=opt.vartheta_flat().cpu()), runner.CKPT / f"{cfg['name']}.pt")
        # MAP + T seulement : method='adamw' fait que evaluate ne calcule aucune variance
        full = runner.evaluate(dict(cfg, method="adamw", eval="full"), model, opt)
        cal = runner.evaluate(dict(cfg, method="adamw", eval="map"), model, opt)
        res["eval"] = dict(map=full["map"], T_map=full["T_map"], cal_nll_T=cal["cal_nll_T"], eval_time=full["eval_time"] + cal["eval_time"])
        res["peak_mem_after_eval"] = runner.mem_gb()
    res["wall_time"] = time.time() - t0
    out.write_text(json.dumps(res, indent=1, default=float))
    print("écrit", out, res["status"], f"{res['wall_time']:.0f}s")


if __name__ == "__main__":
    main()
