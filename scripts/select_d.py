"""Sélection des options de D, une à une depuis la configuration courante (PREREGISTRATION.md § 7). Règle : NLL val-cal après T
plus basse d'au moins 1 écart type (ddof=1, graines, de la configuration courante) ; sinon on garde la courante."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import ROOT, SIZES, SEEDS, run_batch, mean_std  # noqa: E402

best = json.loads((ROOT / "results/grid/best.json").read_text())["d"]
cur = dict(hp=dict(best["hp"]), schedule="cosine")
log = []


def evalcfg(label, hp, schedule):
    cfgs = [dict(name=f"sel_{label}_s{s}", method="d", seed=s, eval="map", hp=hp, schedule=schedule, **SIZES) for s in SEEDS]
    res = run_batch(cfgs, "select", "results/select")
    vals = [res[c["name"]]["eval"]["cal_nll_T"] for c in cfgs if c["name"] in res and res[c["name"]]["status"] == "ok"]
    return (mean_std(vals) if len(vals) == len(SEEDS) else (float("inf"), 0.0)), len(vals)


(cur_m, cur_sd), _ = evalcfg("base", cur["hp"], cur["schedule"])
log.append(dict(step="base", mean=cur_m, std=cur_sd, hp=cur["hp"], schedule=cur["schedule"]))
k = cur["hp"]["kappa"]
steps = [
    ("courbure", [("ivon", dict(curv="ivon"), None)]),
    ("precision", [("secant", dict(precision="secant"), None)]),
    ("kappa_facteur", [(f"kA{a:g}_kB{b:g}", dict(kappa_A=a, kappa_B=b), None) for a, b in [(3 * k, k), (k / 3, k), (k, 3 * k), (k, k / 3)]]),
    ("schedule", [("linear", {}, "linear")]),
]
for step, alts in steps:
    cands = []
    for lab, upd, sch in alts:
        hp = dict(cur["hp"], **upd)
        sched = sch or cur["schedule"]
        (m, sd), n = evalcfg(f"{step}_{lab}", hp, sched)
        cands.append((m, lab, hp, sched, sd))
        log.append(dict(step=step, alt=lab, mean=m, std=sd, n_ok=n, hp=hp, schedule=sched))
    m, lab, hp, sched, sd = min(cands, key=lambda c: c[0])
    adopt = m <= cur_m - cur_sd
    log.append(dict(step=step, decision="adopté" if adopt else "gardé", best_alt=lab, alt_mean=m, cur_mean=cur_m, cur_std=cur_sd))
    print(step, "->", "adopté" if adopt else "gardé", lab, m, "vs", cur_m, "+-", cur_sd, flush=True)
    if adopt:
        cur = dict(hp=hp, schedule=sched)
        cur_m, cur_sd = m, sd
        if step == "kappa_facteur":
            pass
(ROOT / "results/select/decision.json").write_text(json.dumps(dict(final=cur, log=log), indent=1))
print(json.dumps(cur, indent=1))
