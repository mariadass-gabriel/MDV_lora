"""Grilles d'hyperparamètres (graines 0 à 2, NLL de val-cal après T au MAP) pour chaque méthode ; écrit results/grid/best.json."""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import ROOT, SIZES, SEEDS, run_batch, mean_std  # noqa: E402

base = dict(method=None, eval="map", **SIZES)
GRIDS = {}
for lr, wd in itertools.product([1e-4, 3e-4, 1e-3], [0.01, 0.1]):
    GRIDS[f"adamw_lr{lr:g}_wd{wd:g}"] = dict(method="adamw", hp=dict(lr=lr, wd=wd))
for lr, b2 in itertools.product([0.001, 0.003, 0.01, 0.03, 0.1], [0.99, 0.99999]):
    GRIDS[f"ivon_lr{lr:g}_b2{b2:g}"] = dict(method="ivon", hp=dict(lr=lr, h0=10.0, delta=1e-3, beta2=b2))
for lr, d in itertools.product([0.003, 0.01, 0.03, 0.1], [1e-3, 1e-2]):
    GRIDS[f"ucbopt_lr{lr:g}_d{d:g}"] = dict(method="ucbopt", hp=dict(lr=lr, delta=d, theta=0.1 * d))
for lr, d in itertools.product([0.001, 0.003, 0.006, 0.01], [1e-3, 1e-2]):
    GRIDS[f"adapt_lr{lr:g}_d{d:g}"] = dict(method="adapt", hp=dict(lr=lr, delta=d))
for lr, d in itertools.product([0.001, 0.003, 0.01, 0.02], [1e-3, 1e-2]):
    GRIDS[f"diag_lr{lr:g}_d{d:g}"] = dict(method="diag", hp=dict(lr=lr, delta=d))
for k, lr, h0 in itertools.product([0.1, 0.3, 1.0, 3.0], [0.003, 0.01, 0.03, 0.06], [3e-4, 1e-3]):
    GRIDS[f"d_k{k:g}_lr{lr:g}_h{h0:g}"] = dict(method="d", hp=dict(kappa=k, lr=lr, h0=h0))

if __name__ == "__main__":
    only = sys.argv[1:]  # filtre par méthode
    cfgs = []
    for name, g in GRIDS.items():
        if only and g["method"] not in only:
            continue
        for s in SEEDS:
            cfgs.append(dict(base, **g, name=f"g_{name}_s{s}", seed=s))
    res = run_batch(cfgs, "grid", "results/grid")
    best = {}
    for name, g in GRIDS.items():
        vals = [res[f"g_{name}_s{s}"]["eval"]["cal_nll_T"] for s in SEEDS if f"g_{name}_s{s}" in res and res[f"g_{name}_s{s}"]["status"] == "ok"]
        nans = sum(1 for s in SEEDS if f"g_{name}_s{s}" in res and res[f"g_{name}_s{s}"]["status"] != "ok")
        if len(vals) == len(SEEDS):
            m, sd = mean_std(vals)
            cur = best.get(g["method"])
            if cur is None or m < cur["mean"]:
                best[g["method"]] = dict(name=name, mean=m, std=sd, hp=g["hp"])
        print(name, "ok" if len(vals) == len(SEEDS) else f"incomplet ({len(vals)} ok, {nans} nan)", vals and mean_std(vals))
    out = ROOT / "results/grid/best.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(best)
    out.write_text(json.dumps(old, indent=1))
    print(json.dumps(best, indent=1))
