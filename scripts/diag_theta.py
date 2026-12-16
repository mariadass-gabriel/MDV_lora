"""Part de ϑ/c de D fixée par les constantes : valeur qu'aurait une coordonnée à gradient nul, fraction des coordonnées à
1 % près de cette valeur, et part de c venant de h (le reste est δ). Lit results/ckpt/f1_d_s*.pt ; écrit results/diag/theta_constantes.json."""
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2]


def main():
    out = []
    for s in SEEDS:
        cfg = json.loads((ROOT / f"results/terrain1/f1_d_s{s}.json").read_text())
        hp, steps = cfg["cfg"]["hp"], cfg["train"]["total_steps"]
        delta, h0, kappa = hp.get("delta", 1e-3), hp["h0"], hp["kappa"]
        beta2, beta3, eps = hp.get("beta2", 0.99), hp.get("beta3", 0.98), 1e-8
        c0 = h0 * beta2 ** steps + delta
        gam = math.sqrt(h0 * beta3 ** steps) + eps
        a = gam / (2 * math.sqrt(kappa))
        ratio0 = c0 / (a + math.sqrt(c0 + a * a)) ** 2
        st = torch.load(ROOT / f"results/ckpt/f1_d_s{s}.pt", map_location="cpu")
        c, ratio = st["c"], st["vt"] / st["c"]
        h_part = (c - delta) / c
        out.append([ratio0, float((ratio / ratio0 - 1).abs().lt(0.01).float().mean()), float(ratio.median()), float(h_part.median()), float(h_part[::7].quantile(0.95))])
    m = np.mean(out, 0)
    res = dict(ratio_gradient_nul=float(m[0]), fraction_a_1pct=float(m[1]), ratio_median=float(m[2]), part_h_dans_c_mediane=float(m[3]), part_h_dans_c_p95=float(m[4]), seeds=SEEDS)
    d = ROOT / "results/diag"
    d.mkdir(parents=True, exist_ok=True)
    (d / "theta_constantes.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
